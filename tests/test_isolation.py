import os, threading

def test_no_live_mongo_threads():
    assert [t.name for t in threading.enumerate() if t.name.startswith("pymongo")] == []

def test_no_real_redis_settings():
    from app.db import redis as redis_module

    # app loads the developer's .env, whose host would otherwise reach the test output.
    is_blank = os.environ.get("REDIS_HOST") == os.environ.get("REDIS_PASSWORD") == ""
    assert is_blank
    assert redis_module.REDIS_PORT == 6379

def test_logs_do_not_go_to_the_repo():
    assert os.path.abspath(os.environ["LOG_DIR"]) != os.path.abspath("logs")
