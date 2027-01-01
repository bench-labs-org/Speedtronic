"""Optional hook and callback helpers."""

from __future__ import annotations

from typing import Any, Callable


def dispatch_event(hook: Any, event: str, payload: dict[str, Any]) -> None:
    """Call an object hook via ``on_event`` or a plain two-argument callable."""

    method = getattr(hook, "on_event", None)
    if callable(method):
        method(event, payload)
    elif callable(hook):
        hook(event, payload)


def close_hook(hook: Any) -> None:
    """Call a hook's ``finish()`` or ``close()`` lifecycle method if present."""

    closer = getattr(hook, "finish", None) or getattr(hook, "close", None)
    if callable(closer):
        closer()


def on_event(callback: Callable[[str, dict[str, Any]], None]):
    """Return a callback wrapper suitable for ``MetricLogger(hooks=...)``."""

    def wrapped(event: str, payload: dict[str, Any]) -> None:
        callback(event, payload)

    return wrapped


__all__ = ["close_hook", "dispatch_event", "on_event"]
