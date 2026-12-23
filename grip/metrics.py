"""Score a run against ground truth."""
from __future__ import annotations

from collections import defaultdict

import numpy as np

LINK_GRACE_S = 7200.0      # a work order up to 2 h after a fault ends still belongs to it


def score(run, erp, net, pipeline) -> dict:
    faults_by_af = defaultdict(list)
    for f in run.faults:
        faults_by_af[(f.asset, f.family)].append(f)
    linked = defaultdict(list)
    first_touch = {}                 # fault id -> first time a work order was created or escalated for it
    false_wos = []
    for wo in erp.work_orders:
        fam_faults = faults_by_af[(wo.asset, wo.family)]
        cands = [f for f in fam_faults if f.onset <= wo.created_t <= f.end + LINK_GRACE_S]
        if cands:
            f0 = min(cands, key=lambda f: f.onset)
            linked[f0.fid].append(wo)
            first_touch[f0.fid] = min(first_touch.get(f0.fid, wo.created_t), wo.created_t)
        else:
            false_wos.append(wo)
        # an escalation of an open order during a later fault also serves that fault
        for tu in wo.updated_t or []:
            for f in fam_faults:
                if f.onset <= tu <= f.end + LINK_GRACE_S:
                    first_touch[f.fid] = min(first_touch.get(f.fid, tu), tu)
    n_faults = len(run.faults)
    detected = list(first_touch)
    dup_wos = [w for wos in linked.values() for w in sorted(wos, key=lambda w: w.created_t)[1:]]
    fault_by_id = {f.fid: f for f in run.faults}
    lat = [tt - fault_by_id[fid].onset for fid, tt in first_touch.items()]
    return {
        "faults": n_faults,
        "alerts": len(run.alerts),
        "work_orders": len(erp.work_orders),
        "missed_faults": n_faults - len(detected),
        "duplicate_wos": len(dup_wos),
        "false_wos": len(false_wos),
        "unapproved_costly": erp.unapproved_costly,
        "wasted_cost_usd": int(sum(w.cost for w in dup_wos) + sum(w.cost for w in false_wos)),
        "lat_median_min": float(np.median(lat) / 60) if lat else float("nan"),
        "lat_p95_min": float(np.percentile(lat, 95) / 60) if lat else float("nan"),
        "erp_calls_per_fault": net.calls / max(n_faults, 1),
        "audit_ok": pipeline.audit.verify(),
    }
