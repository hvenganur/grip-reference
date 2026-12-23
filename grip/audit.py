"""Append-only, hash-chained audit log: each entry carries the SHA-256 of the previous one."""
from __future__ import annotations

import hashlib
import json


class AuditLog:
    def __init__(self) -> None:
        self.entries: list[dict] = []

    def append(self, event: str, **fields) -> dict:
        prev = self.entries[-1]["hash"] if self.entries else "0" * 64
        body = {"seq": len(self.entries), "event": event, "prev": prev, **fields}
        body["hash"] = hashlib.sha256(json.dumps(body, sort_keys=True, default=str).encode()).hexdigest()
        self.entries.append(body)
        return body

    def verify(self) -> bool:
        prev = "0" * 64
        for e in self.entries:
            body = {k: v for k, v in e.items() if k != "hash"}
            if body["prev"] != prev:
                return False
            h = hashlib.sha256(json.dumps(body, sort_keys=True, default=str).encode()).hexdigest()
            if h != e["hash"]:
                return False
            prev = e["hash"]
        return True
