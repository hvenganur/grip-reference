"""Integration pipeline between IoT alerts and the ERP, as a discrete-event simulation.

One configurable pipeline covers the baselines, the full framework and each ablation:
  correlate   merge alerts for the same asset and sensor family into one open incident
  decide_k    open an incident only after k alerts inside decide_window_s (debounce)
  govern      costly actions wait for the approvals their cost tier requires
  reliable    idempotency key on every ERP call, consumer de-duplication of
              redelivered messages, and an outbox that keeps retrying failed calls
  retries     extra attempts per ERP call after a timeout
"""
from __future__ import annotations

import heapq
from collections import defaultdict, deque
from dataclasses import dataclass, replace

import numpy as np

from .audit import AuditLog
from .erp import ACTIONS, INSPECT, REQUIRED_APPROVALS, ERPStandIn, Network
from .plant import PlantRun

SEVERITY = {"TEMP_HIGH": 0, "VIB_HIGH": 1, "VIB_CRITICAL": 2}


@dataclass(frozen=True)
class Config:
    name: str
    correlate: bool
    decide_k: int
    govern: bool
    reliable: bool
    retries: int
    decide_window_s: float = 600.0
    quiet_s: float = 3600.0
    outbox_every_s: float = 300.0
    outbox_max_s: float = 86400.0


B0 = Config("B0 Threshold", correlate=False, decide_k=1, govern=False, reliable=False, retries=0)
B1 = Config("B1 Threshold + retry", correlate=False, decide_k=1, govern=False, reliable=False, retries=2)
B2 = Config("B2 Threshold + cooldown", correlate=True, decide_k=1, govern=False, reliable=False, retries=2)
FULL = Config("Full framework", correlate=True, decide_k=10,   # k chosen on tuning seeds, see evaluation/tune_k.py
               govern=True, reliable=True, retries=2)
ABLATIONS = [
    replace(FULL, name="- Correlation", correlate=False),
    replace(FULL, name="- Decision filter", decide_k=1),
    replace(FULL, name="- Governance", govern=False),
    replace(FULL, name="- Reliable delivery", reliable=False),
]
ALL_SYSTEMS = [B0, B1, B2, FULL, *ABLATIONS]


@dataclass(frozen=True)
class ApproverModel:
    """Human approvers. They look at the evidence, so they usually approve real faults
    and often (not always) reject false alarms. Values are assumptions."""
    median_delay_s: float = 1200.0     # 20 minutes per approver
    sigma: float = 0.6                 # lognormal spread
    p_approve_real: float = 0.98
    p_reject_false: float = 0.70


class Pipeline:
    def __init__(self, cfg: Config, run: PlantRun, rng: np.random.Generator, p_fail: float,
                 approver: ApproverModel = ApproverModel()) -> None:
        self.cfg, self.run, self.rng = cfg, run, rng
        self.erp = ERPStandIn()
        self.net = Network(rng, p_fail)
        self.audit = AuditLog()
        self.approver = approver
        self.lost_requests = 0
        self.decisions = 0
        self._events: list = []
        self._seq = 0
        self._seen_msgs: set[int] = set()
        self._window: dict = defaultdict(deque)
        self._incident: dict = {}
        self._faults_by_af = defaultdict(list)
        for f in run.faults:
            self._faults_by_af[(f.asset, f.family)].append(f)

    # ---- helpers -------------------------------------------------------
    def _push(self, t: float, kind: str, payload) -> None:
        heapq.heappush(self._events, (t, self._seq, kind, payload))
        self._seq += 1

    def _is_real(self, asset: str, family: str, t: float) -> bool:
        """Ground truth, used ONLY by the simulated human approver who inspects the asset."""
        return any(f.onset <= t <= f.end + 1800 for f in self._faults_by_af[(asset, family)])

    # ---- main loop -----------------------------------------------------
    def simulate(self) -> ERPStandIn:
        for al in self.run.alerts:
            self._push(al.t, "alert", al)
        while self._events:
            t, _, kind, p = heapq.heappop(self._events)
            if kind == "alert":
                self._on_alert(t, p)
            elif kind == "approved":
                self._on_approval(t, p)
            elif kind == "send":
                self._send(t, p)
        return self.erp

    def _on_alert(self, t: float, al) -> None:
        c = self.cfg
        if c.reliable:
            if al.aid in self._seen_msgs:          # redelivered message: drop
                return
            self._seen_msgs.add(al.aid)
        af = (al.asset, al.family)
        win = self._window[af]
        win.append((t, al.code))
        while win and t - win[0][0] > c.decide_window_s:
            win.popleft()
        if c.correlate:
            inc = self._incident.get(af)
            if inc is not None and t - inc["last"] <= c.quiet_s:
                inc["last"] = t
                inc["alerts"] += 1
                if SEVERITY[al.code] > SEVERITY[inc["code"]]:      # fault got worse: escalate same incident
                    inc["code"] = al.code
                    self.audit.append("incident_escalated", t=t, key=inc["key"], code=al.code)
                    self._decide(t, al.asset, al.family, al.code, inc["key"], escalate=True)
                return
            self._incident.pop(af, None)
            if len(win) < c.decide_k:
                return
            code = max((cd for _, cd in win), key=SEVERITY.get)
            key = f"INC-{al.asset}-{al.family}-{int(t)}"
            self._incident[af] = {"last": t, "alerts": len(win), "key": key, "code": code}
            self.audit.append("incident_opened", t=t, asset=al.asset, family=al.family, code=code, key=key)
            self._decide(t, al.asset, al.family, code, key)
        else:
            if len(win) < c.decide_k:
                return
            self._decide(t, al.asset, al.family, al.code, f"ALR-{al.aid}")

    def _decide(self, t: float, asset: str, family: str, code: str, key: str,
                escalate: bool = False) -> None:
        self.decisions += 1
        action, cost, tier = ACTIONS[code]
        req = {"asset": asset, "family": family, "code": code, "action": action,
               "cost": cost, "tier": tier, "approvals": 0,
               "update_key": key if escalate else None}
        if escalate:
            key = key + "-ESC"
        need = REQUIRED_APPROVALS[tier]
        if self.cfg.govern and need > 0:
            delay = sum(self.rng.lognormal(np.log(self.approver.median_delay_s), self.approver.sigma)
                        for _ in range(need))
            real = self._is_real(asset, family, t)
            ok = self.rng.random() < (self.approver.p_approve_real if real else 1 - self.approver.p_reject_false)
            self.audit.append("approval_requested", t=t, key=key, tier=tier, need=need)
            self._push(t + delay, "approved", (req, key, ok, need))
        else:
            self._push(t, "send", {"req": req, "key": key, "first_t": t})

    def _on_approval(self, t: float, p) -> None:
        req, key, ok, need = p
        if ok:
            req = {**req, "approvals": need}
            self.audit.append("approved", t=t, key=key, approvals=need)
        elif req.get("update_key"):
            self.audit.append("escalation_rejected", t=t, key=key)   # keep the existing order
            return
        else:
            a, cost, tier = INSPECT
            req = {**req, "action": a, "cost": cost, "tier": tier, "approvals": 0}
            self.audit.append("rejected_downgraded", t=t, key=key)
        self._push(t, "send", {"req": req, "key": key, "first_t": t})

    def _send(self, t: float, job: dict) -> None:
        c = self.cfg
        key = job["key"] if c.reliable else None
        for attempt in range(1 + c.retries):
            outcome, wo, t = self.net.call(self.erp, job["req"], key, t)
            if outcome == "ok":
                self.audit.append("work_order", t=t, key=job["key"], wo=wo.wo_id)
                return
            t += 30.0 * (2 ** attempt)                  # back-off before the next attempt
        if c.reliable and t - job["first_t"] < c.outbox_max_s:
            self._push(t + c.outbox_every_s, "send", job)   # outbox keeps trying
        else:
            self.lost_requests += 1
            self.audit.append("request_lost", t=t, key=job["key"])
