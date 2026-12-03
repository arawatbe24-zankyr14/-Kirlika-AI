"""Pydantic request and response schemas for Kirlika V3.2 API."""
from __future__ import annotations

from enum import Enum
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


class JobStatus(str, Enum):
    QUEUED = "queued"
    PREPROCESSING = "preprocessing"
    EXTRACTING_PITCH = "extracting_pitch"
    ANALYZING_HARMONY = "analyzing_harmony"
    SYNTHESIZING_AUDIO = "synthesizing_audio"
    COMPLETED = "completed"
    FAILED = "failed"


class TrackerStatus(BaseModel):
    name: str
    available: bool
    loaded: bool
    error: Optional[str] = None


class HealthResponse(BaseModel):
    status: str
    app_name: str
    app_version: str
    device: str
    trackers_ready: bool
    trackers: List[TrackerStatus]
    soundfont_path: Optional[str] = None
    synthesis_mode: str
    swara_models_required: bool = False
    model_comparison_loaded: bool = False


class ChordSection(BaseModel):
    segment: int
    start_s: float
    end_s: float
    duration_s: float
    degree: int
    chord: str
    melody_compatibility: float


class ArtifactLinks(BaseModel):
    mixed_wav: str
    midi: str
    chords_csv: str
    summary_json: str
    original_wav: Optional[str] = None
    processed_wav: Optional[str] = None


class JobResponse(BaseModel):
    job_id: str
    status: JobStatus
    stage_message: str
    progress: int = Field(ge=0, le=100)
    filename: str
    created_at: str
    updated_at: str
    error: Optional[str] = None
    summary: Optional[Dict[str, Any]] = None
    chord_progression: Optional[List[ChordSection]] = None
    artifacts: Optional[ArtifactLinks] = None
