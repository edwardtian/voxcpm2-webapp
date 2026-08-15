"""Background generation job queue.

VoxCPM2 synthesis on CPU can take many minutes, and the model is stateful, so
generations must run one at a time. Instead of blocking HTTP workers on the
model lock (which saturates the thread pool and makes the whole server appear
dead), every request is submitted as a *job* to a single-worker queue:

- the web UI submits a job and redirects to a status page that polls progress
- the synchronous /v1/audio/speech endpoint waits on its job (OpenAI contract),
  with a bounded queue and a timeout so overload fails fast instead of piling up
"""

from __future__ import annotations

import logging
import queue
import threading
import time
import uuid
from typing import Any, Callable

logger = logging.getLogger(__name__)


class QueueFullError(RuntimeError):
    pass


class GenerationJob:
    """One queued/running/finished generation request."""

    def __init__(self, job_id: str, slot: int):
        self.id = job_id
        self.slot = slot
        self.state = "queued"
        self.created_at = time.time()
        self.started_at: float | None = None
        self.finished_at: float | None = None
        self.error: str | None = None
        self.result: Any = None
        self._done = threading.Event()

    def wait(self, timeout: float | None = None) -> bool:
        return self._done.wait(timeout)

    def snapshot(self, processing_slot: int | None) -> dict[str, Any]:
        position = None
        if self.state == "queued" and processing_slot is not None:
            position = max(0, self.slot - processing_slot)
        snapshot: dict[str, Any] = {
            "id": self.id,
            "state": self.state,
            "elapsed_seconds": int(time.time() - self.created_at),
            "position": position,
            "error": self.error,
            "generation_id": None,
            "duration_ms": None,
        }
        if isinstance(self.result, dict):
            snapshot["generation_id"] = self.result.get("generation_id")
            snapshot["duration_ms"] = self.result.get("duration_ms")
        return snapshot


class GenerationJobManager:
    """Single-worker FIFO queue for TTS generation jobs."""

    def __init__(self, max_queue: int = 8):
        self._queue: queue.Queue = queue.Queue(maxsize=max_queue)
        self._jobs: dict[str, GenerationJob] = {}
        self._jobs_lock = threading.Lock()
        self._worker: threading.Thread | None = None
        self._worker_lock = threading.Lock()
        self._slot_counter = 0
        self._processing_slot: int | None = None
        self._last_prune = 0.0

    # -- submission --------------------------------------------------- #

    def submit(self, fn: Callable[..., Any], *args: Any, **kwargs: Any) -> GenerationJob:
        job = GenerationJob(uuid.uuid4().hex[:12], self._slot_counter)
        self._slot_counter += 1
        with self._jobs_lock:
            self._jobs[job.id] = job
        try:
            self._queue.put_nowait((job, fn, args, kwargs))
        except queue.Full:
            with self._jobs_lock:
                self._jobs.pop(job.id, None)
            raise QueueFullError("The generation queue is full; please wait for running jobs to finish.") from None
        self._ensure_worker()
        self._prune()
        return job

    # -- worker ------------------------------------------------------- #

    def _ensure_worker(self) -> None:
        with self._worker_lock:
            if self._worker is None or not self._worker.is_alive():
                self._worker = threading.Thread(target=self._run, name="tts-worker", daemon=True)
                self._worker.start()

    def _run(self) -> None:
        while True:
            job, fn, args, kwargs = self._queue.get()
            self._processing_slot = job.slot
            try:
                job.state = "running"
                job.started_at = time.time()
                job.result = fn(*args, **kwargs)
                job.state = "done"
                logger.info("Job %s finished in %.0fs", job.id, time.time() - job.created_at)
            except Exception as exc:
                job.state = "failed"
                job.error = str(exc) or (type(exc).__name__ + " (no message)")
                logger.exception("Job %s failed", job.id)
            finally:
                job.finished_at = time.time()
                job._done.set()
                self._processing_slot = None
                self._queue.task_done()

    # -- inspection --------------------------------------------------- #

    def get(self, job_id: str) -> GenerationJob | None:
        with self._jobs_lock:
            return self._jobs.get(job_id)

    def snapshot(self, job_id: str) -> dict[str, Any] | None:
        job = self.get(job_id)
        if job is None:
            return None
        return job.snapshot(self._processing_slot)

    def _prune(self) -> None:
        """Drop finished jobs older than one hour so memory stays bounded."""
        now = time.time()
        if now - self._last_prune < 300:
            return
        self._last_prune = now
        with self._jobs_lock:
            stale = [
                job_id
                for job_id, job in self._jobs.items()
                if job.finished_at is not None and now - job.finished_at > 3600
            ]
            for job_id in stale:
                self._jobs.pop(job_id, None)


_manager: GenerationJobManager | None = None
_manager_lock = threading.Lock()


def get_job_manager() -> GenerationJobManager:
    global _manager
    with _manager_lock:
        if _manager is None:
            from voxcpm_tts_server.config import get_settings

            _manager = GenerationJobManager(max_queue=get_settings().tts_queue_maxsize)
        return _manager
