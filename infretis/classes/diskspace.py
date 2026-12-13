"""What a run does when its storage is full (quota exceeded, no space left).

1. Discard the run's own unused data (``free``: e.g. paths that delete_old
   retired but still holds in its delete queue, store chunks no path uses).
2. Retry once.
3. Still full: no immediate second retry. Wait ``wait`` seconds (doubling,
   at most ``max_wait``), discard again, retry; after ``max_total`` seconds
   of waiting the run stops with :class:`DiskFullError` (a clear message,
   instead of a crash in whatever write came first).

Writes of the main process go through :py:meth:`SpaceGuard.run`. A worker
whose engine could not write (a LAMMPS dump on a full disk) only rejects its
move; the main process reports it with :py:meth:`SpaceGuard.worker_failed`:
the first time it discards and lets the next move be the retry, when it
stays full it waits before the run goes on.
"""

from __future__ import annotations

import errno
import logging
import re
import time
from typing import Any, Callable, Optional

logger = logging.getLogger("main")
logger.addHandler(logging.NullHandler())

DISK_FULL_ERRNOS = {errno.ENOSPC, errno.EDQUOT}
# texts of engine failures on a full disk: LAMMPS dumps on a full (network) file system report
# "Error writing dump ...: Cannot allocate memory" or the quota / space message; Python file
# writes there can give "[Errno 12] Cannot allocate memory: '<file>'"
_DISK_FULL_TEXT = re.compile(
    r"Disk quota exceeded|No space left on device|\[Errno (28|122)\]"
    r"|Error writing dump|\[Errno 12\] Cannot allocate memory: '",
)


class DiskFullError(RuntimeError):
    """The storage stayed full: the run stops (restart it once there is space)."""


def is_disk_full(err: Any) -> bool:
    """Whether an exception (or an error text) means the storage is full."""
    if isinstance(err, OSError) and err.errno in DISK_FULL_ERRNOS:
        return True
    return bool(err) and bool(_DISK_FULL_TEXT.search(str(err)))


class SpaceGuard:
    """Discard, retry once, then wait before the next try (see the module)."""

    def __init__(
        self,
        free: Callable[[], Optional[str]],
        wait: float = 600.0,
        max_wait: float = 3600.0,
        max_total: float = 7200.0,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.monotonic,
    ):
        self.free = free
        self.wait = float(wait)
        self.max_wait = float(max_wait)
        self.max_total = float(max_total)
        self.sleep = sleep
        self.clock = clock
        self._freed_at: Optional[float] = None  # last discard after a worker's disk-full move
        self._next_wait = self.wait
        self._waited = 0.0

    def _discard(self, what: str) -> None:
        try:
            note = self.free()
        except Exception as err:  # pylint: disable=broad-except
            note = f"discarding failed: {err}"
        logger.warning("Storage full (%s): discarded unused data of the run: %s", what, note or "nothing to discard")

    def _pause(self, what: str) -> None:
        """Wait before the next try; DiskFullError once the waiting adds up to max_total."""
        if self._waited + self._next_wait > self.max_total:
            raise DiskFullError(
                f"Storage still full after waiting {self._waited / 60:.0f} min ({what}): the run stops. "
                "Free space (or raise the quota), then restart it; it resumes from restart.toml."
            )
        logger.error(
            "Storage still full (%s) after discarding: waiting %.0f min before the next try", what, self._next_wait / 60
        )
        self.sleep(self._next_wait)
        self._waited += self._next_wait
        self._next_wait = min(2 * self._next_wait, self.max_wait)
        self._discard(what)

    def ok(self) -> None:
        """A write / move went through: the storage is usable again."""
        self._freed_at = None
        self._next_wait = self.wait
        self._waited = 0.0

    def run(self, fn: Callable[[], Any], what: str) -> Any:
        """``fn()``; on a full disk: discard, retry once, then wait between further tries."""
        try:
            return fn()
        except OSError as err:
            if not is_disk_full(err):
                raise
        self._discard(what)
        while True:
            try:
                out = fn()
            except OSError as err:
                if not is_disk_full(err):
                    raise
                self._pause(what)
                continue
            self.ok()
            return out

    def worker_failed(self, message: str) -> None:
        """A worker's move failed on a full disk. First time: discard (the next move is the retry);
        again before a move went through: it stays full, wait before the run goes on."""
        if self._freed_at is None:
            self._discard(f"worker: {message[:120]}")
            self._freed_at = self.clock()
            return
        self._pause(f"worker: {message[:120]}")
        self._freed_at = self.clock()
