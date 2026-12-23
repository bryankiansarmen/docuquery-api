import os, threading

def test_no_live_mongo_threads():
    assert [t.name for t in threading.enumerate() if t.name.startswith("pymongo")] == []

def test_logs_do_not_go_to_the_repo():
    assert os.path.abspath(os.environ["LOG_DIR"]) != os.path.abspath("logs")
