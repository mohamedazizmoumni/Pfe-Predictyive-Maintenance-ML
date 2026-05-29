"""
Per-machine rolling telemetry memory.

This layer is stateful by design and keeps only the last N cycles so the
feature pipeline and trajectory models can operate without recomputing history.
"""

from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass
from time import time
from typing import Deque, Dict, List, Optional


@dataclass(frozen=True)
class TelemetryCycle:
    machine_id: str
    cycle: int
    values: List[float]
    image_base64: Optional[str] = None
    received_at: float = 0.0


class SequenceStateStore:
    """In-memory rolling sequence store keyed by machine id."""

    def __init__(self, history_window: int = 20):
        self.history_window = history_window
        self._history: Dict[str, Deque[TelemetryCycle]] = defaultdict(
            lambda: deque(maxlen=history_window)
        )
        self._latest_cycle: Dict[str, int] = {}

    def update(
        self,
        machine_id: str,
        cycle: int,
        values: List[float],
        image_base64: Optional[str] = None,
    ) -> TelemetryCycle:
        """Insert or replace the latest cycle for a machine."""

        key = str(machine_id)
        latest_cycle = self._latest_cycle.get(key)

        cycle_point = TelemetryCycle(
            machine_id=key,
            cycle=cycle,
            values=list(values),
            image_base64=image_base64,
            received_at=time(),
        )

        if latest_cycle is not None and cycle < latest_cycle:
            return self._history[key][-1]

        if latest_cycle is not None and cycle == latest_cycle and self._history[key]:
            self._history[key][-1] = cycle_point
        else:
            self._history[key].append(cycle_point)

        self._latest_cycle[key] = cycle
        return cycle_point

    def get_history(self, machine_id: str) -> List[TelemetryCycle]:
        return list(self._history.get(str(machine_id), []))

    def get_latest(self, machine_id: str) -> Optional[TelemetryCycle]:
        history = self._history.get(str(machine_id))
        if not history:
            return None
        return history[-1]

    def history_size(self, machine_id: str) -> int:
        return len(self._history.get(str(machine_id), []))

    def latest_cycle(self, machine_id: str) -> int:
        return self._latest_cycle.get(str(machine_id), -1)
