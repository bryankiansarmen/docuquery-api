import pytest
from unittest.mock import MagicMock, AsyncMock
from fastapi import HTTPException
from fastapi.testclient import TestClient
from app import dependencies as deps
from app.dependencies import verify_api_key, get_tenant_id
from app.main import app


def _make_request(headers=None):
    request = MagicMock()
    request.headers = {"X-API-Key": "test-api-key", **(headers or {})}
    return request


def test_verify_api_key_valid():
    verify_api_key("test-api-key")
    assert True


def test_verify_api_key_invalid():
    with pytest.raises(HTTPException) as exc_info:
        verify_api_key("wrong-key")

    assert exc_info.value.status_code == 403
    assert exc_info.value.detail == "Invalid API key"


def test_verify_api_key_missing():
    with pytest.raises(HTTPException) as exc_info:
        verify_api_key(None)

    assert exc_info.value.status_code == 401
    assert exc_info.value.detail == "Missing API key"


@pytest.mark.asyncio
async def test_get_tenant_id_default():
    assert await get_tenant_id(_make_request(), None) == "default"


@pytest.mark.asyncio
async def test_get_tenant_id_from_header():
    assert await get_tenant_id(_make_request(), "org-1") == "org-1"


@pytest.mark.asyncio
async def test_get_tenant_id_empty_falls_back_to_default():
    assert await get_tenant_id(_make_request(), "") == "default"


def _configure_tenant_keys(mocker, mapping, shared_key=None):
    mocker.patch.object(deps, "_tenant_api_keys", mapping)
    mocker.patch.object(deps, "_tenant_keys_configured", True)
    mocker.patch.object(deps, "APP_API_KEY", shared_key)


@pytest.mark.asyncio
async def test_tenant_key_derives_tenant_and_ignores_header(mocker):
    _configure_tenant_keys(mocker, {"org-a": "key-a"})
    request = _make_request({"X-API-Key": "key-a"})

    assert await get_tenant_id(request, "org-b") == "org-a"


@pytest.mark.asyncio
async def test_tenant_key_rejects_unknown_key(mocker):
    _configure_tenant_keys(mocker, {"org-a": "key-a"})
    request = _make_request({"X-API-Key": "not-a-key"})

    with pytest.raises(HTTPException) as exc_info:
        await get_tenant_id(request, "org-a")

    assert exc_info.value.status_code == 403


def test_tenant_key_passes_verification(mocker):
    _configure_tenant_keys(mocker, {"org-a": "key-a"})

    verify_api_key("key-a")

    with pytest.raises(HTTPException) as exc_info:
        verify_api_key("not-a-key")
    assert exc_info.value.status_code == 403


@pytest.mark.asyncio
async def test_shared_key_still_maps_to_default_when_tenant_keys_exist(mocker):
    _configure_tenant_keys(mocker, {"org-a": "key-a"}, shared_key="shared")
    request = _make_request({"X-API-Key": "shared"})

    assert await get_tenant_id(request, "org-b") == "default"


def test_tenant_header_reaches_storage_scoping(mock_mongo):
    """X-Tenant-Id must flow from the request into the document query."""
    client = TestClient(app)

    mock_find = MagicMock()
    mock_find.sort.return_value = mock_find
    mock_find.limit.return_value = mock_find
    mock_find.to_list = AsyncMock(return_value=[])
    mock_mongo["document"].find.return_value = mock_find

    resp = client.get(
        "/documents",
        headers={"X-API-Key": "test-api-key", "X-Tenant-Id": "org-42"},
    )

    assert resp.status_code == 200
    call_args, _ = mock_mongo["document"].find.call_args
    assert call_args[0]["user_id"] == "org-42"


def test_tenant_header_visible_in_openapi_spec():
    """The tenant header must be declared so tools like Swagger can send it."""
    client = TestClient(app)
    spec = client.get("/openapi.json").json()

    tenant_header_paths = 0
    for operation in spec["paths"].values():
        for method in operation.values():
            params = method.get("parameters", [])
            if any(
                p.get("in") == "header" and p.get("name") == "X-Tenant-Id"
                for p in params
            ):
                tenant_header_paths += 1

    assert tenant_header_paths > 0