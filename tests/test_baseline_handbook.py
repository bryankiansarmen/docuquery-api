import json
import sys

import httpx
import pytest

from baseline_handbook import capture_stage, write_report


@pytest.mark.parametrize("terminal", [True, False])
def test_console_summary_and_redirected_replay_data(terminal, capsys, monkeypatch):
    monkeypatch.setattr(sys.stdout, "isatty", lambda: terminal)
    report = {"first_results": [], "first_request": {"vector_search_ms": 12},
              "warm_latency": {"vector_search_ms": {"p95": 16}}, "query_vectors": {"dense": [1]}}
    write_report(report)
    streams = capsys.readouterr()
    summary = json.loads(streams.out if terminal else streams.err)
    assert summary == {key: value for key, value in report.items() if key != "query_vectors"}
    if not terminal:
        assert json.loads(streams.out) == report


def test_splade_failure_reports_stage_and_status_without_body_or_headers():
    request = httpx.Request("POST", "https://example.invalid", headers={"x-chroma-token": "private-token"})
    response = httpx.Response(403, request=request, text="private response body")
    with pytest.raises(SystemExit) as failure:
        with capture_stage("Chroma Cloud SPLADE query embedding"):
            try:
                response.raise_for_status()
            except httpx.HTTPStatusError:
                # The pinned SPLADE client wraps HTTP errors in a RuntimeError.
                raise RuntimeError(response.text)

    assert str(failure.value) == (
        "Baseline failed during Chroma Cloud SPLADE query embedding "
        "(RuntimeError -> HTTPStatusError HTTP 403)."
    )
