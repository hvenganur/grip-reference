"""One-at-a-time sensitivity analysis of the main simulation assumptions.

Each factor is varied over a range while the others stay at their defaults, and the full
framework is compared with the strongest baseline (B2) on the same plants. Seeds 200-209
are used, separate from the tuning seeds (100-104) and the main test seeds (0-29).

Factors
  glitches   sensor glitches per asset per week          (default 1.0)
  faults     real faults per asset per month             (default 2.0)
  dup        broker duplicate-delivery probability       (default 0.01)
  loss       ERP call failure probability                (default 0.01)
  reject     approver probability of rejecting a false alarm (default 0.70)
  delay      approver median response time, minutes      (default 20)

Usage: python -m evaluation.sensitivity
Writes evaluation/results/sensitivity.json
"""
from __future__ import annotations

import json
import math
from dataclasses import replace
from pathlib import Path

import numpy as np
from scipy import stats

from grip.metrics import score
from grip.pipeline import B2, FULL, ApproverModel, Pipeline
from grip.plant import simulate

RES = Path(__file__).parent / "results"
SEEDS = range(200, 210)
DEFAULTS = {"glitches": 1.0, "faults": 2.0, "dup": 0.01, "loss": 0.01, "reject": 0.70, "delay": 20.0}
GRID = {
    "glitches": [0.25, 1.0, 4.0, 8.0],
    "faults": [0.5, 2.0, 4.0, 8.0],
    "dup": [0.0, 0.01, 0.05, 0.10],
    "loss": [0.0, 0.01, 0.05, 0.10],
    "reject": [0.3, 0.5, 0.7, 0.9],
    "delay": [5.0, 20.0, 60.0, 240.0],
}
METRICS = ["missed_faults", "duplicate_wos", "false_wos", "unapproved_costly",
           "wasted_cost_usd", "lat_median_min"]


def ci(x):
    x = np.asarray([v for v in x if not math.isnan(v)], dtype=float)
    m = float(x.mean())
    h = float(stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / math.sqrt(len(x))) if len(x) > 1 else 0.0
    return {"mean": m, "lo": m - h, "hi": m + h}


def run_point(p: dict) -> dict:
    res = {"Full framework": {m: [] for m in METRICS}, B2.name: {m: [] for m in METRICS}}
    appr = ApproverModel(median_delay_s=p["delay"] * 60, p_reject_false=p["reject"])
    for seed in SEEDS:
        run = simulate(seed, faults_per_asset_month=p["faults"],
                       glitches_per_asset_week=p["glitches"], broker_dup_p=p["dup"])
        for cfg in (FULL, B2):
            pipe = Pipeline(cfg, run, np.random.default_rng([seed, 7]), p["loss"], approver=appr)
            r = score(run, pipe.simulate(), pipe.net, pipe)
            for m in METRICS:
                res[cfg.name][m].append(float(r[m]))
    return {s: {m: ci(v) for m, v in d.items()} for s, d in res.items()}


def main() -> None:
    out = {"defaults": DEFAULTS, "seeds": list(SEEDS), "factors": {}}
    for factor, values in GRID.items():
        out["factors"][factor] = []
        for v in values:
            p = {**DEFAULTS, factor: v}
            r = run_point(p)
            out["factors"][factor].append({"value": v, **r})
            f, b = r["Full framework"], r[B2.name]
            print(f"{factor:9s}={v:<6} Full: dup {f['duplicate_wos']['mean']:6.1f} false {f['false_wos']['mean']:6.1f} "
                  f"missed {f['missed_faults']['mean']:4.1f} unappr {f['unapproved_costly']['mean']:5.1f} "
                  f"lat {f['lat_median_min']['mean']:6.1f} | B2: dup {b['duplicate_wos']['mean']:7.1f} "
                  f"false {b['false_wos']['mean']:7.1f} missed {b['missed_faults']['mean']:4.1f}", flush=True)
    (RES / "sensitivity.json").write_text(json.dumps(out, indent=2))
    print("wrote", RES / "sensitivity.json")


if __name__ == "__main__":
    main()
