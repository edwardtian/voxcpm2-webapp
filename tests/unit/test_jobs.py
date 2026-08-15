"""Unit tests for the generation job queue."""

import threading
import time

import pytest

from voxcpm_tts_server.services.jobs import GenerationJobManager, QueueFullError


def test_job_manager_basic():
    manager = GenerationJobManager(max_queue=4)
    job = manager.submit(lambda x: x * 2, 21)
    assert job.wait(timeout=5)
    assert job.result == 42
    snapshot = manager.snapshot(job.id)
    assert snapshot["state"] == "done"
    assert snapshot["elapsed_seconds"] >= 0


def test_job_manager_records_failure():
    manager = GenerationJobManager(max_queue=4)

    def boom():
        raise ValueError("nope")

    job = manager.submit(boom)
    assert job.wait(timeout=5)
    assert job.state == "failed"
    assert "nope" in job.error
    snapshot = manager.snapshot(job.id)
    assert snapshot["state"] == "failed"
    assert "nope" in snapshot["error"]


def test_job_manager_queue_order_and_position():
    manager = GenerationJobManager(max_queue=4)
    order = []
    release = threading.Event()

    def make_worker(name):
        def worker():
            release.wait(timeout=10)
            order.append(name)
            return name

        return worker

    first = manager.submit(make_worker("a"))
    # give the worker a moment to pick up the first job
    time.sleep(0.1)
    second = manager.submit(make_worker("b"))
    snapshot = manager.snapshot(second.id)
    assert snapshot["state"] == "queued"
    assert snapshot["position"] == 1

    release.set()
    assert first.wait(timeout=5)
    assert second.wait(timeout=5)
    assert order == ["a", "b"]
    assert manager.snapshot(second.id)["state"] == "done"


def test_job_manager_queue_full():
    manager = GenerationJobManager(max_queue=1)
    started = threading.Event()
    release = threading.Event()

    def blocker():
        started.set()
        release.wait(timeout=10)
        return 1

    first = manager.submit(blocker)
    assert started.wait(timeout=5)
    second = manager.submit(lambda: 2)
    with pytest.raises(QueueFullError):
        manager.submit(lambda: 3)
    release.set()
    assert first.wait(timeout=5)
    assert second.wait(timeout=5)


def test_job_manager_unknown_job():
    manager = GenerationJobManager(max_queue=4)
    assert manager.snapshot("does-not-exist") is None
