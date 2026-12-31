from __future__ import annotations

import contextvars

recall_suppressed: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "recall_suppressed", default=False
)
