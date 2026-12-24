import pytest
from unittest.mock import MagicMock
from fastapi import HTTPException, Request


@pytest.fixture
def rate_limit_module():
    import app.rate_limit as rl
    return rl


@pytest.fixture
def mock_request():
    request = MagicMock(spec=Request)
    request.headers = {"X-API-Key": "test-api-key"}
    request.client = MagicMock(host="127.0.0.1")
    request.url.path = "/ask"
    return request


def test_identifier_prefers_api_key(rate_limit_module, mock_request):
    assert rate_limit_module._identifier(mock_request) == "test-api-key"


def test_identifier_falls_back_to_ip(rate_limit_module, mock_request):
    mock_request.headers = {}
    assert rate_limit_module._identifier(mock_request) == "127.0.0.1"


@pytest.mark.asyncio
async def test_rate_limit_buckets_on_route_template(rate_limit_module, mocker):
    from types import SimpleNamespace

    request = SimpleNamespace(
        headers={"X-API-Key": "test-api-key"},
        client=SimpleNamespace(host="127.0.0.1"),
        url=SimpleNamespace(path="/documents/abc123"),
        scope={"route": SimpleNamespace(path="/documents/{document_id}")},
    )
    mock_redis_client = MagicMock()
    mock_redis_client.eval.return_value = 1
    mocker.patch.object(rate_limit_module, "redis_client", mock_redis_client)
    mocker.patch.object(rate_limit_module, "RATE_LIMIT_ENABLED", True)

    await rate_limit_module.rate_limit(60, 60)(request)

    key = mock_redis_client.eval.call_args.args[2]
    assert "/documents/{document_id}" in key
    # The concrete id must not mint a separate bucket.
    assert "abc123" not in key


@pytest.mark.parametrize("current,limit,should_raise", [
    (1, 30, False),
    (30, 30, False),
    (31, 30, True),
])
@pytest.mark.asyncio
async def test_rate_limit_counts(rate_limit_module, mocker, mock_request, current, limit, should_raise):
    mock_redis_client = MagicMock()
    mock_redis_client.eval.return_value = current
    mocker.patch.object(rate_limit_module, "redis_client", mock_redis_client)
    mocker.patch.object(rate_limit_module, "RATE_LIMIT_ENABLED", True)

    dependency = rate_limit_module.rate_limit(limit, 60)

    if should_raise:
        with pytest.raises(HTTPException) as exc_info:
            await dependency(mock_request)
        assert exc_info.value.status_code == 429
    else:
        await dependency(mock_request)

    mock_redis_client.eval.assert_called_once()
    # The counter is incremented and expired atomically via one Lua call.
    key = mock_redis_client.eval.call_args.args[2]
    assert "test-api-key" not in key
    assert mock_redis_client.eval.call_args.args[3] == 60


@pytest.mark.asyncio
async def test_rate_limit_disabled(rate_limit_module, mocker, mock_request):
    mock_redis_client = MagicMock()
    mocker.patch.object(rate_limit_module, "redis_client", mock_redis_client)
    mocker.patch.object(rate_limit_module, "RATE_LIMIT_ENABLED", False)

    dependency = rate_limit_module.rate_limit(30, 60)
    await dependency(mock_request)

    mock_redis_client.eval.assert_not_called()


@pytest.mark.asyncio
async def test_rate_limit_fails_open_when_redis_down(rate_limit_module, mocker, mock_request):
    mocker.patch.object(rate_limit_module, "redis_client", None)
    mocker.patch.object(rate_limit_module, "RATE_LIMIT_ENABLED", True)

    dependency = rate_limit_module.rate_limit(30, 60)
    await dependency(mock_request)


@pytest.mark.asyncio
async def test_rate_limit_redis_error_does_not_raise(rate_limit_module, mocker, mock_request):
    mock_redis_client = MagicMock()
    mock_redis_client.eval.side_effect = Exception("Redis down")
    mocker.patch.object(rate_limit_module, "redis_client", mock_redis_client)
    mocker.patch.object(rate_limit_module, "RATE_LIMIT_ENABLED", True)

    dependency = rate_limit_module.rate_limit(30, 60)
    await dependency(mock_request)


class CountingRedis:
    """Counts like Redis does, without expiring anything."""

    def __init__(self):
        self.counts = {}

    def eval(self, _script, _key_count, key, _window):
        self.counts[key] = self.counts.get(key, 0) + 1
        return self.counts[key]

    def decr(self, key):
        self.counts[key] -= 1


@pytest.fixture
def counting_redis(rate_limit_module, mocker):
    fake = CountingRedis()
    mocker.patch.object(rate_limit_module, "redis_client", fake)
    mocker.patch.object(rate_limit_module, "RATE_LIMIT_ENABLED", True)
    # 100 seconds into a day, and 40 into a minute
    mocker.patch.object(rate_limit_module.time, "time", return_value=86400 * 20000 + 100)
    return fake


def visitor_request(ip=None):
    request = MagicMock(spec=Request)
    request.headers = {"X-API-Key": "test-api-key", **({"X-Visitor-Ip": ip} if ip else {})}
    request.url.path = "/ask"
    return request


async def allowed(dependency, ip=None):
    try:
        await dependency(visitor_request(ip))
        return True
    except HTTPException as error:
        assert error.status_code == 429
        return False


async def test_one_visitor_cannot_use_up_the_shared_limit(rate_limit_module, counting_redis):
    dependency = rate_limit_module.rate_limit(5, 60, visitor=[(2, 60)])

    assert [await allowed(dependency, "203.0.113.1") for _ in range(20)] == [True, True] + [False] * 18
    assert [await allowed(dependency, "203.0.113.2") for _ in range(2)] == [True, True]
    assert await allowed(dependency, "203.0.113.3")
    assert not await allowed(dependency, "203.0.113.4")  # the shared limit of 5


async def test_daily_visitor_limit_says_when_to_come_back(rate_limit_module, counting_redis):
    dependency = rate_limit_module.rate_limit(100, 60, visitor=[(10, 60), (3, 86400)])
    for _ in range(3):
        await dependency(visitor_request("203.0.113.1"))

    with pytest.raises(HTTPException) as error:
        await dependency(visitor_request("203.0.113.1"))

    assert error.value.detail == "You have reached the daily limit. Please try again tomorrow."
    assert error.value.headers == {"Retry-After": str(86400 - 100)}


async def test_minute_limit_says_when_to_retry(rate_limit_module, counting_redis):
    dependency = rate_limit_module.rate_limit(100, 60, visitor=[(1, 60)])
    await dependency(visitor_request("203.0.113.1"))

    with pytest.raises(HTTPException) as error:
        await dependency(visitor_request("203.0.113.1"))

    assert error.value.headers == {"Retry-After": "20"}


async def test_a_request_refused_by_the_shared_limit_does_not_count_for_the_visitor(rate_limit_module, counting_redis):
    dependency = rate_limit_module.rate_limit(1, 60, visitor=[(10, 60), (10, 86400)])
    assert await allowed(dependency, "203.0.113.1")

    for _ in range(5):
        assert not await allowed(dependency, "203.0.113.2")

    assert sorted(counting_redis.counts.values()) == [0, 0, 1, 1, 6]


@pytest.mark.parametrize("ip", [None, "", "not an address"])
async def test_without_a_visitor_only_the_shared_limit_applies(rate_limit_module, counting_redis, ip):
    dependency = rate_limit_module.rate_limit(3, 60, visitor=[(1, 60)])

    assert [await allowed(dependency, ip) for _ in range(4)] == [True, True, True, False]


@pytest.mark.parametrize("first,second,same", [
    ("2001:db8:1:2::1", "2001:db8:1:2:ffff::9", True),  # one home network
    ("2001:db8:1:2::1", "2001:db8:1:3::1", False),
    ("::ffff:203.0.113.1", "203.0.113.1", True),
    ("203.0.113.1", "203.0.113.2", False),
])
def test_visitor_addresses(rate_limit_module, first, second, same):
    visitor = rate_limit_module._visitor
    assert (visitor(visitor_request(first)) == visitor(visitor_request(second))) is same


async def test_no_visitor_address_is_stored(rate_limit_module, counting_redis):
    await rate_limit_module.rate_limit(5, 60, visitor=[(5, 60)])(visitor_request("203.0.113.1"))

    assert len(counting_redis.counts) == 2
    assert not any("203.0.113" in key for key in counting_redis.counts)


async def test_a_scope_is_shared_between_routes(rate_limit_module, counting_redis):
    first = rate_limit_module.rate_limit(1, 60, scope="questions")
    second = rate_limit_module.rate_limit(1, 60, scope="questions")
    other = visitor_request()
    other.url.path = "/ask/stream"

    await first(visitor_request())
    with pytest.raises(HTTPException):
        await second(other)


@pytest.mark.parametrize("method,path,body,limit", [
    ("post", "/ask", {"json": {"message": "q", "document_id": "d"}}, 10),
    ("post", "/ask/stream", {"json": {"message": "q", "document_id": "d"}}, 10),
    ("post", "/upload", {"files": {"file": ("a.txt", b"x")}}, 5),
])
def test_routes_limit_each_visitor(client, counting_redis, method, path, body, limit):
    def status(ip):
        headers = {"X-API-Key": "test-api-key", "X-Visitor-Ip": ip}
        return getattr(client, method)(path, headers=headers, **body).status_code

    statuses = [status("203.0.113.1") for _ in range(limit + 1)]

    assert 429 not in statuses[:limit]
    assert statuses[limit] == 429
    assert status("203.0.113.2") != 429
