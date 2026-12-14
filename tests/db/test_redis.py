import sys
import importlib
import os
from unittest.mock import patch, MagicMock

def test_redis_connection_success():
    import app.db.redis as redis_module
    
    redis_mock = sys.modules['redis'].Redis
    mock_client = MagicMock()
    redis_mock.return_value = mock_client
    
    with patch.dict(os.environ, {"REDIS_HOST": "localhost"}):
        importlib.reload(redis_module)
        mock_client.ping.assert_called_once()

def test_redis_connection_failure():
    import app.db.redis as redis_module
    
    redis_mock = sys.modules['redis'].Redis
    redis_mock.side_effect = Exception("Failed")
    
    with patch.dict(os.environ, {"REDIS_HOST": "localhost"}):
        importlib.reload(redis_module)
        # Initialization caught the exception
        assert redis_module.redis_client is None
    redis_mock.side_effect = None


def test_redis_ping_failure_clears_client():
    import app.db.redis as redis_module

    redis_mock = sys.modules['redis'].Redis
    mock_client = MagicMock()
    mock_client.ping.side_effect = Exception("unreachable")
    redis_mock.side_effect = None
    redis_mock.return_value = mock_client

    with patch.dict(os.environ, {"REDIS_HOST": "localhost"}):
        importlib.reload(redis_module)
        # A dead client must not be left behind, or the None-guards in callers
        # will try to use an unreachable server.
        assert redis_module.redis_client is None

    mock_client.ping.side_effect = None


def test_redis_no_host():
    import app.db.redis as redis_module
    
    redis_mock = sys.modules['redis'].Redis
    redis_mock.reset_mock()
    
    with patch.dict(os.environ, {"REDIS_HOST": ""}):
        importlib.reload(redis_module)
        redis_mock.assert_not_called()
