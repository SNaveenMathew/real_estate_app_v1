"""Progress output for long-running data loads - one logger, not a second print stream.

A loader used to write with ``print``.  That looks harmless until the same loader runs from two
places: ``setup_data.py`` (a person watching a terminal) and the Data page's refresh job (a
response the browser polls).  The job had to wrap the loader in ``redirect_stdout`` and parse the
text, while every other service wrote to ``logging``.  A failure and a progress line were the
same kind of output, so severity could not be filtered, captured or forwarded.

Every loader line now goes through :func:`report`:

* ``setup_data.py`` configures the root logger with ``format="%(message)s"``, so the terminal
  output reads exactly as before;
* ``services.data_sources._capture`` attaches a per-thread handler and gets the same text without
  touching process-global stdout (two refreshes cannot read each other's lines);
* a deployment can send the ``services.loaders`` logger to a file or collector and keep the
  user-facing response clean.

The line's own prefix chooses the level.  Loaders already mark warnings with ``⚠`` / ``✗`` and
errors with ``Error`` / ``Could not``; that convention is kept so call sites need no extra flag.
"""

from __future__ import annotations

import io
import logging
import threading
from contextlib import contextmanager
from typing import Iterator

#: The one logger every loader writes to.  Kept at INFO so a handler can capture progress even
#: when the root logger (correctly) stays at WARNING in production.
logger = logging.getLogger("services.loaders")
logger.setLevel(logging.INFO)

#: Prefixes that mean "this line is a warning", matching the wording the loaders already use.
_WARNING_PREFIXES = (
    "⚠",
    "✗",
    "Error",
    "Could not",
    "Warning",
    "No ",
    "Skipping",
    "failed",
    "Dropped",
)


def report(message: object) -> None:
    """Write one loader progress line, at the level its own prefix already signals."""
    text = str(message)
    level = logging.WARNING if text.lstrip().startswith(_WARNING_PREFIXES) else logging.INFO
    logger.log(level, "%s", text)


class _CurrentThreadFilter(logging.Filter):
    """Accept only records from the thread that installed the capture handler.

    Loaders run in a worker thread (``services.jobs``), and two refreshes can overlap.  Without
    this filter one job's handler would also receive the other job's lines.
    """

    def __init__(self, thread_id: int) -> None:
        super().__init__()
        self._thread_id = thread_id

    def filter(self, record: logging.LogRecord) -> bool:
        return record.thread == self._thread_id


@contextmanager
def capture(stream: io.StringIO) -> Iterator[io.StringIO]:
    """Send this thread's loader lines to ``stream`` for the duration of the block."""
    handler = logging.StreamHandler(stream)
    handler.setFormatter(logging.Formatter("%(message)s"))
    handler.addFilter(_CurrentThreadFilter(threading.get_ident()))
    logger.addHandler(handler)
    try:
        yield stream
    finally:
        logger.removeHandler(handler)
        handler.close()
