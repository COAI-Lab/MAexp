"""Decisions cross the policy boundary without leaking its representation."""

from dataclasses import dataclass, field

import numpy as np


@dataclass(frozen=True)
class PolicyDecision:
    kind: str
    values: np.ndarray
    valid: np.ndarray
    revision: int = 0
    diagnostics: dict = field(default_factory=dict)

    def __post_init__(self):
        if self.kind not in ("controls", "goals"):
            raise ValueError("Decision kind must be controls or goals")
        values = np.asarray(self.values, dtype=np.float32).copy()
        valid = np.asarray(self.valid, dtype=bool).copy()
        if values.ndim != 2 or values.shape[1] != 2 or valid.shape != (len(values),) or not np.isfinite(values).all():
            raise ValueError("Decision values must be finite (N,2) with an (N,) validity mask")
        values.setflags(write=False)
        valid.setflags(write=False)
        object.__setattr__(self, "values", values)
        object.__setattr__(self, "valid", valid)
