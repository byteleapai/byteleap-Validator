"""Small compatibility helpers for Bittensor SDK 11.x."""
from __future__ import annotations

import logging
from typing import Any


class BittensorLogger:
    def __init__(self) -> None:
        self._logger = logging.getLogger("bittensor")

    def __getattr__(self, name: str) -> Any:
        if name in {"enable_debug", "enable_info", "enable_warning", "enable_default", "set_debug"}:
            return lambda *args, **kwargs: None
        return getattr(self._logger, name)


def install_logging_compat() -> None:
    try:
        import bittensor as bt
    except ImportError:
        return
    if not hasattr(bt, "logging"):
        bt.logging = BittensorLogger()


def supports_legacy_metagraph() -> bool:
    """Return whether the installed SDK exposes the SDK 10 Metagraph constructor."""
    try:
        import inspect
        import bittensor as bt
        return "subtensor" in inspect.signature(bt.Metagraph).parameters
    except (ImportError, AttributeError, TypeError, ValueError):
        return False
