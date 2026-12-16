"""Loader progress goes to one logger, and a refresh capture reads it without stdout tricks."""

from __future__ import annotations

import io
import logging
import threading

from services import progress


def test_report_uses_the_loader_logger_at_info(caplog):
    with caplog.at_level(logging.INFO, logger="services.loaders"):
        progress.report("  Loaded 3 rows")

    record = next(r for r in caplog.records if r.name == "services.loaders")
    assert record.levelno == logging.INFO
    assert record.getMessage() == "  Loaded 3 rows"


def test_report_raises_the_level_for_a_warning_line(caplog):
    with caplog.at_level(logging.INFO, logger="services.loaders"):
        progress.report("  ⚠ Skipping bad.csv")

    record = next(r for r in caplog.records if r.name == "services.loaders")
    assert record.levelno == logging.WARNING


def test_capture_returns_the_lines_written_in_the_block():
    buf = io.StringIO()
    with progress.capture(buf):
        progress.report("first")
        progress.report("  ⚠ second")

    assert buf.getvalue().splitlines() == ["first", "  ⚠ second"]


def test_capture_ignores_another_thread():
    buf = io.StringIO()
    with progress.capture(buf):
        worker = threading.Thread(target=progress.report, args=("from another refresh",))
        worker.start()
        worker.join()
        progress.report("mine")

    captured = buf.getvalue()
    assert "mine" in captured
    assert "from another refresh" not in captured


def test_data_sources_capture_keeps_loader_lines_and_stdout_order():
    from services import data_sources

    def load() -> int:
        progress.report("  ✓ loader line")
        print("plain stdout line")
        return 7

    result, text = data_sources._capture(load)

    assert result == 7
    assert text.splitlines() == ["  ✓ loader line", "plain stdout line"]
