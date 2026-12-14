from unittest.mock import AsyncMock, MagicMock


def test_health_reports_ready_dependencies(client, mocker):
    redis = MagicMock()
    mongo = MagicMock()
    mongo.database.command = AsyncMock()
    mocker.patch("app.main.redis_client", redis)
    mocker.patch("app.main.document_metadata_collection", mongo)

    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {
        "status": "healthy",
        "checks": {"redis": "ok", "mongo": "ok"},
    }


def test_health_fails_when_dependencies_are_down(client, mocker):
    mocker.patch("app.main.redis_client", None)
    mocker.patch("app.main.document_metadata_collection", None)

    response = client.get("/health")

    assert response.status_code == 503
    assert response.json()["status"] == "degraded"
