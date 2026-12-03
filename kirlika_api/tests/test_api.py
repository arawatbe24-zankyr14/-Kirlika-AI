"""FastAPI endpoint contract tests (run with pytest when FastAPI/httpx are installed)."""
from __future__ import annotations

from pathlib import Path
import sys

API_ROOT = Path(__file__).resolve().parent.parent
if str(API_ROOT) not in sys.path:
    sys.path.insert(0, str(API_ROOT))

import pytest

fastapi = pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from app.config import Settings  # noqa: E402
from app.core.pitch_extraction import PitchTrackerManager, TrackerLoadState  # noqa: E402
from app.main import create_app  # noqa: E402


class _UnavailableTrackerManager(PitchTrackerManager):
    def __init__(self) -> None:
        super().__init__(device="cpu")
        self._states["CREPE"] = TrackerLoadState("CREPE", False, False, "torchcrepe missing")
        self._states["RMVPE"] = TrackerLoadState("RMVPE", False, False, "rmvpe_infer missing")
        self._states["FCPE"] = TrackerLoadState("FCPE", False, False, "torchfcpe missing")


def test_health_reports_degraded_without_mock_fallback(tmp_path: Path) -> None:
    settings = Settings(output_dir=tmp_path / "jobs", preload_trackers=False)
    app = create_app(settings=settings, tracker_manager=_UnavailableTrackerManager())

    with TestClient(app) as client:
        resp = client.get("/health")
        assert resp.status_code == 200
        body = resp.json()
        assert body["status"] == "degraded"
        assert body["trackers_ready"] is False
        assert body["swara_models_required"] is False
        assert len(body["trackers"]) == 3


def test_accompaniment_returns_503_when_trackers_missing(tmp_path: Path) -> None:
    settings = Settings(output_dir=tmp_path / "jobs", preload_trackers=False)
    app = create_app(settings=settings, tracker_manager=_UnavailableTrackerManager())

    with TestClient(app) as client:
        resp = client.post(
            "/v1/accompaniment",
            files={"file": ("voice.wav", b"RIFF0000WAVEfmt ", "audio/wav")},
        )
        assert resp.status_code == 503
        assert "pitch trackers are unavailable" in resp.json()["detail"].lower()


def test_unknown_job_returns_404(tmp_path: Path) -> None:
    settings = Settings(output_dir=tmp_path / "jobs", preload_trackers=False)
    app = create_app(settings=settings, tracker_manager=_UnavailableTrackerManager())

    with TestClient(app) as client:
        assert client.get("/v1/jobs/does-not-exist").status_code == 404
        assert (
            client.get("/v1/artifacts/does-not-exist/Kirlika_V3_Accompaniment.mid").status_code
            == 404
        )
