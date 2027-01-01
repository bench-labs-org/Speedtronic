"""Shared pytest hygiene fixtures."""

from __future__ import annotations

import threading
import time

import pytest


@pytest.fixture(autouse=True)
def _no_leaked_diloco_threads_or_unhandled_errors():
    errors: list[BaseException] = []
    previous_hook = threading.excepthook

    def hook(args):  # type: ignore[no-untyped-def]
        thread_name = getattr(args.thread, "name", "")
        if thread_name.startswith("speedtronic-diloco"):
            errors.append(args.exc_value)
        previous_hook(args)

    threading.excepthook = hook
    try:
        yield
    finally:
        deadline = time.time() + 2.0
        while time.time() < deadline:
            alive = [
                thread
                for thread in threading.enumerate()
                if thread.is_alive() and thread.name.startswith("speedtronic-diloco")
            ]
            if not alive:
                break
            time.sleep(0.01)
        threading.excepthook = previous_hook
    alive = [
        thread.name
        for thread in threading.enumerate()
        if thread.is_alive() and thread.name.startswith("speedtronic-diloco")
    ]
    assert not alive, f"leaked Speedtronic worker threads: {alive}"
    assert not errors, f"unhandled DumbDiLoCo thread errors: {errors!r}"
