"""Thread-safe job state and artifact path management."""
from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import threading
from typing import Dict, List, Optional
import uuid

from app.schemas import ArtifactLinks, ChordSection, JobResponse, JobStatus

ALLOWED_ARTIFACT_NAMES = {
    "Kirlika_V3_Vocal_With_Accompaniment.wav",
    "Kirlika_V3_Accompaniment.mid",
    "kirlika_v3_chord_progression.csv",
    "Kirlika_V3_Experiment_Summary.json",
    "kirlika_original_vocal.wav",
    "kirlika_processed_vocal.wav",
}


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class JobStore:
    """Stores per-job status, summaries, and artifact directories."""

    def __init__(self, base_dir: Path) -> None:
        self.base_dir = Path(base_dir)
        self.base_dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._jobs: Dict[str, JobResponse] = {}

    def new_job(self, filename: str) -> tuple[str, Path]:
        job_id = uuid.uuid4().hex
        job_dir = self.base_dir / job_id
        job_dir.mkdir(parents=True, exist_ok=True)
        now = _utc_now_iso()

        record = JobResponse(
            job_id=job_id,
            status=JobStatus.QUEUED,
            stage_message="Job queued for processing.",
            progress=0,
            filename=filename,
            created_at=now,
            updated_at=now,
        )
        with self._lock:
            self._jobs[job_id] = record
            self._persist_job(job_dir, record)
        return job_id, job_dir

    def update_status(
        self,
        job_id: str,
        status: JobStatus,
        stage_message: str,
        progress: int,
    ) -> None:
        with self._lock:
            existing = self._jobs[job_id]
            updated = existing.model_copy(
                update={
                    "status": status,
                    "stage_message": stage_message,
                    "progress": progress,
                    "updated_at": _utc_now_iso(),
                }
            )
            self._jobs[job_id] = updated
            self._persist_job(self.base_dir / job_id, updated)

    def mark_completed(
        self,
        job_id: str,
        summary: Dict,
        chord_sections: List[Dict],
        has_original_wav: bool,
        has_processed_wav: bool,
    ) -> JobResponse:
        artifacts = ArtifactLinks(
            mixed_wav=f"/v1/artifacts/{job_id}/Kirlika_V3_Vocal_With_Accompaniment.wav",
            midi=f"/v1/artifacts/{job_id}/Kirlika_V3_Accompaniment.mid",
            chords_csv=f"/v1/artifacts/{job_id}/kirlika_v3_chord_progression.csv",
            summary_json=f"/v1/artifacts/{job_id}/Kirlika_V3_Experiment_Summary.json",
            original_wav=(
                f"/v1/artifacts/{job_id}/kirlika_original_vocal.wav"
                if has_original_wav
                else None
            ),
            processed_wav=(
                f"/v1/artifacts/{job_id}/kirlika_processed_vocal.wav"
                if has_processed_wav
                else None
            ),
        )
        sections = [ChordSection(**row) for row in chord_sections]

        with self._lock:
            existing = self._jobs[job_id]
            updated = existing.model_copy(
                update={
                    "status": JobStatus.COMPLETED,
                    "stage_message": "Accompaniment generation complete.",
                    "progress": 100,
                    "updated_at": _utc_now_iso(),
                    "error": None,
                    "summary": summary,
                    "chord_progression": sections,
                    "artifacts": artifacts,
                }
            )
            self._jobs[job_id] = updated
            self._persist_job(self.base_dir / job_id, updated)
            return updated

    def mark_failed(self, job_id: str, error_message: str) -> JobResponse:
        with self._lock:
            existing = self._jobs[job_id]
            updated = existing.model_copy(
                update={
                    "status": JobStatus.FAILED,
                    "stage_message": "Processing failed.",
                    "updated_at": _utc_now_iso(),
                    "error": error_message,
                }
            )
            self._jobs[job_id] = updated
            self._persist_job(self.base_dir / job_id, updated)
            return updated

    def get_job(self, job_id: str) -> Optional[JobResponse]:
        with self._lock:
            if job_id in self._jobs:
                return self._jobs[job_id]
        status_file = self.base_dir / job_id / "job_status.json"
        if status_file.is_file():
            data = json.loads(status_file.read_text(encoding="utf-8"))
            record = JobResponse(**data)
            with self._lock:
                self._jobs[job_id] = record
            return record
        return None

    def get_artifact_path(self, job_id: str, filename: str) -> Optional[Path]:
        if filename not in ALLOWED_ARTIFACT_NAMES:
            raise ValueError(f"Unsupported artifact filename: {filename}")
        job_dir = (self.base_dir / job_id).resolve()
        candidate = (job_dir / filename).resolve()
        if job_dir not in candidate.parents or not candidate.is_file():
            return None
        return candidate

    @staticmethod
    def _persist_job(job_dir: Path, record: JobResponse) -> None:
        status_path = job_dir / "job_status.json"
        status_path.write_text(
            record.model_dump_json(indent=2),
            encoding="utf-8",
        )
