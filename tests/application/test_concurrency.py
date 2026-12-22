import asyncio
import contextvars
import threading
import time

import pytest

from app.application.concurrency import InferenceExecutor


def test_worker_limit_and_context_propagation():
    executor = InferenceExecutor(2)
    context = contextvars.ContextVar("request", default=None)
    lock = threading.Lock()
    active = peak = 0

    def job(number):
        nonlocal active, peak
        with lock:
            active += 1
            peak = max(peak, active)
        time.sleep(0.02)
        with lock:
            active -= 1
        return number, context.get(), threading.current_thread().name

    async def run():
        async def request(index):
            token = context.set(f"req-{index}")
            try:
                return await executor.run(job, index)
            finally:
                context.reset(token)

        return await asyncio.gather(*(request(i) for i in range(8)))

    try:
        results = asyncio.run(run())
    finally:
        executor.shutdown()
    assert peak == 2
    assert all(value == f"req-{index}" for index, value, _ in results)
    assert all(name.startswith("inference") for _, _, name in results)
    assert context.get() is None


def test_cancelled_request_waits_for_worker_cleanup():
    executor = InferenceExecutor(1)
    started = threading.Event()
    release = threading.Event()
    done = threading.Event()

    def job():
        started.set()
        release.wait(timeout=2)
        done.set()

    async def run():
        task = asyncio.create_task(executor.run(job))
        await asyncio.to_thread(started.wait, 2)
        task.cancel()
        await asyncio.sleep(0.01)
        assert not task.done()
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert done.is_set()

    try:
        asyncio.run(run())
    finally:
        release.set()
        executor.shutdown()


def test_cancelled_request_reraises_cancellation_even_if_worker_fails():
    executor = InferenceExecutor(1)
    started = threading.Event()
    release = threading.Event()

    def job():
        started.set()
        release.wait(timeout=2)
        raise ValueError("worker failure")

    async def run():
        task = asyncio.create_task(executor.run(job))
        await asyncio.to_thread(started.wait, 2)
        task.cancel()
        await asyncio.sleep(0.01)
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert task.cancelled()

    try:
        asyncio.run(run())
    finally:
        release.set()
        executor.shutdown()


def test_cancelled_request_does_not_run_a_job_that_never_started():
    executor = InferenceExecutor(1)
    started = threading.Event()
    release = threading.Event()
    queued_ran = threading.Event()

    def blocker():
        started.set()
        release.wait(timeout=2)

    def queued():
        queued_ran.set()

    async def run():
        first = asyncio.create_task(executor.run(blocker))
        await asyncio.to_thread(started.wait, 2)
        second = asyncio.create_task(executor.run(queued))
        await asyncio.sleep(0.01)  # queued behind the only worker, not started
        second.cancel()
        with pytest.raises(asyncio.CancelledError):
            await second  # returns at once: nothing to wait for
        release.set()
        await first

    try:
        asyncio.run(run())
    finally:
        release.set()
        executor.shutdown()
    assert not queued_ran.is_set()


def test_executor_propagates_failure_and_kwargs():
    executor = InferenceExecutor(1)

    def fail(*, value):
        raise ValueError(value)

    async def run():
        with pytest.raises(ValueError, match="test failure"):
            await executor.run(fail, value="test failure")

    try:
        asyncio.run(run())
    finally:
        executor.shutdown()
