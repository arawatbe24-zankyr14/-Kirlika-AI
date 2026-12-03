"""FastAPI application entrypoint for the Kirlika V3.2 accompaniment backend."""
from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile, status
from fastapi.responses import FileResponse, JSONResponse

from app.config import Settings, get_settings
from app.core.audio_io import AudioValidationError, validate_audio_extension
from app.core.harmony_engine import parse_manual_key
from app.core.midi_synthesizer import locate_soundfont
from app.core.pipeline import AccompanimentOptions, run_accompaniment_pipeline
from app.core.pitch_extraction import PitchTrackerManager, PitchTrackerUnavailableError
from app.schemas import HealthResponse, JobResponse, JobStatus, TrackerStatus
from app.storage.job_store import JobStore

ARTIFACT_MEDIA_TYPES = {
    ".wav": "audio/wav",
    ".mid": "audio/midi",
    ".csv": "text/csv",
    ".json": "application/json",
}


def create_app(
    settings: Optional[Settings] = None,
    tracker_manager: Optional[PitchTrackerManager] = None,
) -> FastAPI:
    """Create and configure the FastAPI application."""
    cfg = settings or get_settings()

    @asynccontextmanager
    async def lifespan(application: FastAPI):
        manager = tracker_manager or PitchTrackerManager(device=cfg.device)
        if tracker_manager is None and cfg.preload_trackers:
            manager.startup()

        store = JobStore(cfg.output_dir)
        executor = ThreadPoolExecutor(max_workers=max(1, cfg.max_workers))

        application.state.settings = cfg
        application.state.tracker_manager = manager
        application.state.job_store = store
        application.state.executor = executor

        try:
            yield
        finally:
            executor.shutdown(wait=False, cancel_futures=True)
            if tracker_manager is None:
                manager.shutdown()

    application = FastAPI(
        title=cfg.app_name,
        version=cfg.app_version,
        description=(
            "Kirlika V3.2 vocal melody extraction (CREPE + RMVPE + FCPE consensus), "
            "theory-guided Viterbi chord selection, and MIDI/WAV accompaniment API."
        ),
        lifespan=lifespan,
    )

    @application.get("/health", response_model=HealthResponse)
    def health(request: Request) -> HealthResponse:
        manager: PitchTrackerManager = request.app.state.tracker_manager
        app_cfg: Settings = request.app.state.settings
        statuses = [
            TrackerStatus(
                name=s.name,
                available=s.available,
                loaded=s.loaded,
                error=s.error,
            )
            for s in manager.get_statuses()
        ]
        sf2 = locate_soundfont(app_cfg.soundfont_path)
        comparison_present = bool(
            app_cfg.model_comparison_csv and Path(app_cfg.model_comparison_csv).is_file()
        )
        return HealthResponse(
            status="ok" if manager.is_ready() else "degraded",
            app_name=app_cfg.app_name,
            app_version=app_cfg.app_version,
            device=manager.device,
            trackers_ready=manager.is_ready(),
            trackers=statuses,
            soundfont_path=str(sf2) if sf2 else None,
            synthesis_mode="fluidsynth" if sf2 else "pretty_midi_synthesize",
            swara_models_required=False,
            model_comparison_loaded=comparison_present,
        )

    @application.post(
        "/v1/accompaniment",
        response_model=JobResponse,
        status_code=status.HTTP_202_ACCEPTED,
    )
    async def create_accompaniment(
        request: Request,
        file: UploadFile = File(...),
        manual_key: Optional[str] = Form(default=None),
        manual_bpm: Optional[float] = Form(default=None),
        beats_per_bar: int = Form(default=4, ge=1, le=16),
        bars_per_chord: int = Form(default=1, ge=1, le=8),
        use_noise_reduction: bool = Form(default=False),
        noise_reduction_strength: float = Form(default=0.65, ge=0.0, le=1.0),
        voice_gain: float = Form(default=0.92, ge=0.0, le=2.0),
        accompaniment_gain: float = Form(default=0.22, ge=0.0, le=2.0),
        wait: bool = Form(default=False),
    ):
        manager: PitchTrackerManager = request.app.state.tracker_manager
        store: JobStore = request.app.state.job_store
        executor: ThreadPoolExecutor = request.app.state.executor
        app_cfg: Settings = request.app.state.settings

        try:
            manager.require_ready()
        except PitchTrackerUnavailableError as exc:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail=str(exc),
            ) from exc

        filename = file.filename or "upload.wav"
        try:
            ext = validate_audio_extension(filename)
            parse_manual_key(manual_key)
        except (AudioValidationError, ValueError) as exc:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=str(exc),
            ) from exc

        if manual_bpm is not None and (manual_bpm < 35.0 or manual_bpm > 240.0):
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="manual_bpm must be between 35 and 240.",
            )

        payload = await file.read()
        if not payload:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Uploaded audio file is empty.",
            )
        max_bytes = app_cfg.max_upload_mb * 1024 * 1024
        if len(payload) > max_bytes:
            raise HTTPException(
                status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                detail=f"Uploaded file exceeds {app_cfg.max_upload_mb} MB limit.",
            )

        job_id, job_dir = store.new_job(filename=filename)
        input_path = job_dir / f"input{ext}"
        input_path.write_bytes(payload)

        options = AccompanimentOptions(
            manual_key=manual_key,
            manual_bpm=manual_bpm,
            beats_per_bar=beats_per_bar,
            bars_per_chord=bars_per_chord,
            use_noise_reduction=use_noise_reduction,
            noise_reduction_strength=noise_reduction_strength,
            voice_gain=voice_gain,
            accompaniment_gain=accompaniment_gain,
            soundfont_path=app_cfg.soundfont_path,
            model_comparison_csv=app_cfg.model_comparison_csv,
        )

        def worker() -> JobResponse:
            try:
                result = run_accompaniment_pipeline(
                    input_audio_path=input_path,
                    output_dir=job_dir,
                    tracker_manager=manager,
                    options=options,
                    original_filename=filename,
                    progress_callback=lambda st, msg, pct: store.update_status(
                        job_id, st, msg, pct
                    ),
                )
                return store.mark_completed(
                    job_id=job_id,
                    summary=result.summary,
                    chord_sections=result.chord_sections,
                    has_original_wav=result.original_wav_path is not None,
                    has_processed_wav=result.processed_wav_path is not None,
                )
            except Exception as exc:
                store.mark_failed(job_id, str(exc))
                raise

        future = executor.submit(worker)
        if not wait:
            queued = store.get_job(job_id)
            return JSONResponse(
                status_code=status.HTTP_202_ACCEPTED,
                content=queued.model_dump(mode="json"),
            )

        try:
            completed = await asyncio.wrap_future(future)
            return JSONResponse(
                status_code=status.HTTP_200_OK,
                content=completed.model_dump(mode="json"),
            )
        except AudioValidationError as exc:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=str(exc),
            ) from exc
        except PitchTrackerUnavailableError as exc:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail=str(exc),
            ) from exc
        except Exception as exc:
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail=f"Accompaniment processing failed: {exc}",
            ) from exc

    @application.get("/v1/jobs/{job_id}", response_model=JobResponse)
    def get_job_status(job_id: str, request: Request) -> JobResponse:
        store: JobStore = request.app.state.job_store
        record = store.get_job(job_id)
        if record is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Job '{job_id}' not found.",
            )
        return record

    @application.get("/v1/artifacts/{job_id}/{file}")
    def download_artifact(job_id: str, file: str, request: Request) -> FileResponse:
        store: JobStore = request.app.state.job_store
        record = store.get_job(job_id)
        if record is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Job '{job_id}' not found.",
            )
        try:
            artifact_path = store.get_artifact_path(job_id, file)
        except ValueError as exc:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=str(exc),
            ) from exc

        if artifact_path is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Artifact '{file}' not available for job '{job_id}'.",
            )

        media_type = ARTIFACT_MEDIA_TYPES.get(
            artifact_path.suffix.lower(),
            "application/octet-stream",
        )
        return FileResponse(
            path=artifact_path,
            media_type=media_type,
            filename=artifact_path.name,
        )

    return application


app = create_app()
