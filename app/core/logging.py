import logging
from typing import Optional


def configure_logging(level: Optional[str] = None) -> None:
    """Configure application-wide logging once.

    - Sets a concise formatter
    - Applies to root and uvicorn loggers
    - Idempotent: does nothing if handlers already exist
    """
    log_level = getattr(logging, (level or "INFO").upper(), logging.INFO)

    root = logging.getLogger()
    if root.handlers:
        # Respect existing setup but align level
        root.setLevel(log_level)
        return

    fmt = "%(asctime)s | %(levelname)s | %(name)s | %(message)s"
    datefmt = "%H:%M:%S"
    handler = logging.StreamHandler()
    handler.setFormatter(logging.Formatter(fmt=fmt, datefmt=datefmt))

    root.setLevel(log_level)
    root.addHandler(handler)

    # Align uvicorn loggers if present
    for name in ("uvicorn", "uvicorn.error", "uvicorn.access"):
        lg = logging.getLogger(name)
        lg.setLevel(log_level)
        if not lg.handlers:
            lg.addHandler(handler)

