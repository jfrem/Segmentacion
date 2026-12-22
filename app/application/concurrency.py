"""Bounded inference workers with the caller's logging context."""

import asyncio
import contextlib
import contextvars
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from functools import partial


class InferenceExecutor:
    def __init__(self, max_workers: int = 2) -> None:
        self._pool = ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="inference")

    async def run[T](self, fn: Callable[..., T], *args, **kwargs) -> T:
        context = contextvars.copy_context()
        job = self._pool.submit(context.run, partial(fn, *args, **kwargs))
        future = asyncio.wrap_future(job)
        # A cancelled request must not remove its PDF while a worker still reads it.
        try:
            return await asyncio.shield(future)
        except asyncio.CancelledError as cancelled:
            # A job still queued never touched the file: drop it instead of running it
            # for a client that is gone. A running one cannot be interrupted: wait for it,
            # even if it fails, then re-raise the cancellation itself.
            if not job.cancel():
                with contextlib.suppress(Exception):
                    await asyncio.shield(future)
            raise cancelled

    def shutdown(self) -> None:
        self._pool.shutdown(wait=True, cancel_futures=True)
