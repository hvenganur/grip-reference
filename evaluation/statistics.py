"""Confidence intervals and paired comparisons for the evaluation results.

Every system runs on the same simulated plants and network randomness (paired design),
so systems are compared seed by seed.

  * 95% confidence interval of the mean for each metric (Student t, n seeds).
  * Full framework versus the strongest baseline (B2) and each ablation: mean paired
    difference with its 95% CI, and an exact two-sided Wilcoxon signed-rank test.

Usage: python -m evaluation.statistics
Writes evaluation/results/statistics.json
"""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import numpy as np
from scipy import stats

RES = Path(__file__).parent / "results"
METRICS = ["missed_faults", "duplicate_wos", "false_wos", "unapproved_costly",
           "wasted_cost_usd", "lat_median_min", "lat_p95_min", "erp_calls_per_fault", "work_orders"]


def ci(x: np.ndarray) -> dict:
    x = x[~np.isnan(x)]
    n = len(x)
    m = float(np.mean(x))
    if n < 2:
        return {"mean": m, "lo": m, "hi": m, "n": n}
    h = float(stats.t.ppf(0.975, n - 1) * np.std(x, ddof=1) / math.sqrt(n))
    return {"mean": m, "lo": m - h, "hi": m + h, "n": n}


def paired(a: np.ndarray, b: np.ndarray) -> dict:
    """Difference b - a (positive means b is larger)."""
    ok = ~(np.isnan(a) | np.isnan(b))
    d = b[ok] - a[ok]
    out = {"diff": ci(d)}
    if np.allclose(d, 0):
        out["p_wilcoxon"] = 1.0
    else:
        out["p_wilcoxon"] = float(stats.wilcoxon(d, zero_method="zsplit").pvalue)
    return out


def main() -> None:
    rows = list(csv.DictReader(open(RES / "raw_results.csv")))
    losses = sorted({r["loss"] for r in rows}, key=float)
    systems = list(dict.fromkeys(r["system"] for r in rows))
    out = {"n_seeds": len({r["seed"] for r in rows}), "per_system": {}, "full_vs": {}}

    def vec(loss, system, m):
        sel = sorted((r for r in rows if r["loss"] == loss and r["system"] == system),
                     key=lambda r: int(r["seed"]))
        return np.array([float(r[m]) if r[m] not in ("", "nan") else np.nan for r in sel])

    for loss in losses:
        out["per_system"][loss] = {s: {m: ci(vec(loss, s, m)) for m in METRICS} for s in systems}
        full = "Full framework"
        out["full_vs"][loss] = {
            s: {m: paired(vec(loss, full, m), vec(loss, s, m)) for m in METRICS}
            for s in systems if s != full
        }
    (RES / "statistics.json").write_text(json.dumps(out, indent=2))
    # short console report
    for loss in losses:
        print(f"\n== message loss {float(loss):.0%} ==")
        for s in systems:
            c = out["per_system"][loss][s]
            print(f"{s:28s} dup {c['duplicate_wos']['mean']:9.1f} [{c['duplicate_wos']['lo']:.1f},{c['duplicate_wos']['hi']:.1f}]"
                  f"  false {c['false_wos']['mean']:7.1f} [{c['false_wos']['lo']:.1f},{c['false_wos']['hi']:.1f}]"
                  f"  missed {c['missed_faults']['mean']:5.2f} [{c['missed_faults']['lo']:.2f},{c['missed_faults']['hi']:.2f}]"
                  f"  unappr {c['unapproved_costly']['mean']:8.1f}"
                  f"  lat50 {c['lat_median_min']['mean']:6.1f} [{c['lat_median_min']['lo']:.1f},{c['lat_median_min']['hi']:.1f}]")


if __name__ == "__main__":
    main()
