"""Session-local Realtime observation history. No HA global or disk state."""

from __future__ import annotations

import json
from typing import Any
from uuid import uuid4

from .live import TurnSnapshot

_REFRESH_INTERVAL = 5


class ObservationHistory:
    """Use a delta only after the server echoes the preceding item's ID."""

    def __init__(self) -> None:
        self._revision = 0
        self.reset()

    def reset(self) -> None:
        """Require a fresh baseline, even if a late acknowledgment arrives."""
        self._pending: str | None = None
        self._previous: dict[str, Any] = {}
        self._age = 0

    def observe(self, event: dict[str, Any]) -> None:
        """Process server events using the socket's existing single reader."""
        kind = event.get("type")
        if kind in (
            "conversation.item.added",
            "conversation.item.done",
            "conversation.item.created",
        ):
            item = event.get("item") or {}
            if self._pending and item.get("id") == self._pending:
                self._pending = None
        elif kind in (
            "error",
            "conversation.item.deleted",
            "conversation.item.truncated",
            "conversation.truncated",
        ) or (
            kind == "response.done"
            and (event.get("response") or {}).get("status") != "completed"
        ):
            self.reset()

    def prepare(self, snapshot: TurnSnapshot) -> dict[str, Any]:
        """Stage an unconfirmed version. A lost send cannot authorize a delta."""
        current = snapshot.fields
        previous = self._previous
        self._revision += 1
        payload: dict[str, Any] = {"revision": self._revision}
        if (
            self._pending
            or not previous
            or not current
            or (snapshot.mode == "hybrid" and self._age >= _REFRESH_INTERVAL)
        ):
            payload["snapshot"] = current
            self._age = 0
        else:
            payload["base"] = self._revision - 1
            payload["delta"] = {
                key: value
                for key, value in current.items()
                if key == "time"
                or key not in previous
                or type(previous[key]) is not type(value)
                or previous[key] != value
            }
            payload["remove"] = sorted(previous.keys() - current.keys())
        self._age += 1
        self._previous = current.copy()
        self._pending = "ctx_" + uuid4().hex[:24]
        text = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
        return {
            "id": self._pending,
            "type": "message",
            "role": "system",
            "content": [
                {
                    "type": "input_text",
                    "text": f"Home Assistant observations for this turn\n{text}",
                }
            ],
        }
