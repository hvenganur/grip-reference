"""ERP stand-in, an unreliable network between the cloud and the ERP, and action catalogue."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# alert code -> (action, cost in USD, governance tier)
ACTIONS = {
    "TEMP_HIGH": ("Inspect cooling system", 350, 1),
    "VIB_HIGH": ("Replace bearing", 2400, 2),
    "VIB_CRITICAL": ("Replace motor and stop line", 18500, 3),
}
INSPECT = ("Inspect asset", 350, 1)        # used when an approver rejects a costly action
REQUIRED_APPROVALS = {1: 0, 2: 1, 3: 2}


@dataclass
class WorkOrder:
    wo_id: int
    asset: str
    family: str
    code: str
    action: str
    cost: int
    tier: int
    approvals: int
    created_t: float
    key: str | None
    updated_t: list | None = None      # times the order was escalated


class ERPStandIn:
    """Creates maintenance work orders. Honors an idempotency key when one is sent,
    as ERPs do with an external reference that must be unique."""

    def __init__(self) -> None:
        self.work_orders: list[WorkOrder] = []
        self._by_key: dict[str, WorkOrder] = {}
        self.unapproved_costly = 0      # costly actions applied without the approvals their tier needs
        self.cost_applied = 0

    def _check(self, req: dict) -> None:
        if req["approvals"] < REQUIRED_APPROVALS[req["tier"]]:
            self.unapproved_costly += 1

    def create(self, req: dict, key: str | None, t: float) -> WorkOrder:
        if key is not None and key in self._by_key:
            return self._by_key[key]
        target = req.get("update_key")
        if target is not None and target in self._by_key:      # escalation updates the open order
            wo = self._by_key[target]
            self._check(req)
            wo.code, wo.action, wo.cost, wo.tier, wo.approvals = (
                req["code"], req["action"], req["cost"], req["tier"], req["approvals"])
            wo.updated_t = (wo.updated_t or []) + [t]
            if key is not None:
                self._by_key[key] = wo
            return wo
        self._check(req)
        wo = WorkOrder(len(self.work_orders), req["asset"], req["family"], req["code"],
                       req["action"], req["cost"], req["tier"], req["approvals"], t, key)
        self.work_orders.append(wo)
        if key is not None:
            self._by_key[key] = wo
        if target is not None:              # escalation arrived first: it stands for the original too
            self._by_key[target] = wo
        return wo


class Network:
    """Each call fails with probability p_fail: half the failures lose the request
    (ERP never sees it), half lose the response (ERP acted, caller times out)."""

    OK_LATENCY_S = 1.0
    TIMEOUT_S = 30.0

    def __init__(self, rng: np.random.Generator, p_fail: float) -> None:
        self.rng = rng
        self.p_fail = p_fail
        self.calls = 0

    def call(self, erp: ERPStandIn, req: dict, key: str | None, t: float):
        self.calls += 1
        u = self.rng.random()
        if u < self.p_fail / 2:
            return "drop", None, t + self.TIMEOUT_S
        wo = erp.create(req, key, t + self.OK_LATENCY_S)
        if u < self.p_fail:
            return "ackloss", wo, t + self.TIMEOUT_S
        return "ok", wo, t + self.OK_LATENCY_S
