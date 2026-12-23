import numpy as np
import pytest

from grip.audit import AuditLog
from grip.erp import ERPStandIn, Network
from grip.metrics import score
from grip.pipeline import B0, B1, B2, FULL, Pipeline
from grip.plant import Alert, Fault, PlantRun, simulate


def storm(asset="A000", n=60, start=0.0, code="VIB_HIGH", fam="vib"):
    return [Alert(i, start + 60 * i, asset, fam, code, 6.0) for i in range(n)]


def run_of(alerts, faults=()):
    return PlantRun(faults=list(faults), alerts=alerts, duration_s=86400, n_assets=1)


def test_correlation_turns_a_storm_into_one_order():
    run = run_of(storm(), [Fault(0, "A000", "bearing_wear", "vib", 0, 3600)])
    p = Pipeline(FULL, run, np.random.default_rng(0), 0.0)
    assert len(p.simulate().work_orders) == 1
    p0 = Pipeline(B0, run, np.random.default_rng(0), 0.0)
    assert len(p0.simulate().work_orders) == 60


def test_decision_filter_ignores_a_single_spike():
    run = run_of([Alert(0, 100.0, "A000", "vib", "VIB_CRITICAL", 11.0)])
    p = Pipeline(FULL, run, np.random.default_rng(0), 0.0)
    assert p.simulate().work_orders == []
    p2 = Pipeline(B2, run, np.random.default_rng(0), 0.0)
    assert len(p2.simulate().work_orders) == 1


def test_idempotency_key_prevents_duplicate_on_lost_response():
    erp = ERPStandIn()
    req = {"asset": "A", "family": "vib", "code": "TEMP_HIGH", "action": "x", "cost": 1, "tier": 1, "approvals": 0}
    erp.create(req, "K1", 0.0)
    erp.create(req, "K1", 30.0)            # retry after a lost response
    assert len(erp.work_orders) == 1
    erp.create(req, None, 60.0)
    erp.create(req, None, 90.0)
    assert len(erp.work_orders) == 3


def test_retry_without_key_duplicates_under_lost_responses():
    run = run_of(storm(n=1, code="TEMP_HIGH", fam="temp"))

    class AlwaysAckLoss(Network):
        def call(self, erp, req, key, t):
            self.calls += 1
            wo = erp.create(req, key, t)
            return "ackloss", wo, t + 30

    p = Pipeline(B1, run, np.random.default_rng(0), 0.0)
    p.net = AlwaysAckLoss(np.random.default_rng(0), 1.0)
    assert len(p.simulate().work_orders) == 3     # 1 try + 2 retries, each created an order


def test_outbox_recovers_after_outage():
    run = run_of(storm(n=12, code="TEMP_HIGH", fam="temp"))

    class OutageThenOk(Network):
        def call(self, erp, req, key, t):
            self.calls += 1
            if t < 2000:
                return "drop", None, t + 30
            return "ok", erp.create(req, key, t), t + 1

    p = Pipeline(FULL, run, np.random.default_rng(0), 0.0)
    p.net = OutageThenOk(np.random.default_rng(0), 0.0)
    assert len(p.simulate().work_orders) == 1 and p.lost_requests == 0
    pb = Pipeline(B0, run_of(storm(n=1, code="TEMP_HIGH", fam="temp")), np.random.default_rng(0), 0.0)
    pb.net = OutageThenOk(np.random.default_rng(0), 0.0)
    assert pb.simulate().work_orders == [] and pb.lost_requests == 1


def test_costly_action_waits_for_approvals():
    run = run_of(storm(n=30, code="VIB_CRITICAL"), [Fault(0, "A000", "motor_failure", "vib", 0, 3600)])
    p = Pipeline(FULL, run, np.random.default_rng(0), 0.0)
    erp = p.simulate()
    assert erp.unapproved_costly == 0
    assert all(w.approvals >= 2 or w.tier == 1 for w in erp.work_orders)
    pb = Pipeline(B2, run, np.random.default_rng(0), 0.0)
    assert pb.simulate().unapproved_costly == 1


def test_escalation_updates_the_same_order():
    alerts = storm(n=15) + [Alert(100 + i, 900 + 60 * i, "A000", "vib", "VIB_CRITICAL", 12.0) for i in range(5)]
    alerts.sort(key=lambda a: a.t)
    run = run_of(alerts, [Fault(0, "A000", "motor_failure", "vib", 0, 7200)])
    p = Pipeline(FULL, run, np.random.default_rng(3), 0.0)
    wos = p.simulate().work_orders
    assert len(wos) == 1


def test_audit_chain_detects_tampering():
    log = AuditLog()
    log.append("a", x=1)
    log.append("b", x=2)
    assert log.verify()
    log.entries[0]["x"] = 99
    assert not log.verify()


def test_simulation_is_deterministic():
    a, b = simulate(7), simulate(7)
    assert [x.t for x in a.alerts[:200]] == [x.t for x in b.alerts[:200]]
    assert len(a.faults) == len(b.faults)


def test_full_framework_beats_cooldown_baseline_on_one_plant():
    run = simulate(1)
    res = {}
    for cfg in (B2, FULL):
        p = Pipeline(cfg, run, np.random.default_rng(1), 0.01)
        res[cfg.name] = score(run, p.simulate(), p.net, p)
    full, b2 = res[FULL.name], res[B2.name]
    assert full["false_wos"] + full["duplicate_wos"] < b2["false_wos"] + b2["duplicate_wos"]
    assert full["unapproved_costly"] == 0 < b2["unapproved_costly"]
