"""Run every system on the same simulated plants and network conditions.

Usage: python -m evaluation.run_evaluation [--seeds 30]
Writes evaluation/results/raw_results.csv and summary.json.
"""
from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np

from grip.metrics import score
from grip.pipeline import ALL_SYSTEMS, Pipeline
from grip.plant import simulate

OUT = Path(__file__).parent / "results"
LOSS_LEVELS = [0.0, 0.01, 0.05]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=30)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    t0 = time.time()
    for seed in range(args.seeds):
        run = simulate(seed)
        for loss in LOSS_LEVELS:
            for cfg in ALL_SYSTEMS:
                # same network and approver randomness for every system in a cell
                rng = np.random.default_rng([seed, int(loss * 1000)])
                p = Pipeline(cfg, run, rng, loss)
                erp = p.simulate()
                r = score(run, erp, p.net, p)
                rows.append({"seed": seed, "loss": loss, "system": cfg.name, **r})
        print(f"seed {seed} done ({time.time() - t0:.0f}s)", flush=True)
    with open(OUT / "raw_results.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    summary = {}
    metrics = [k for k in rows[0] if k not in ("seed", "loss", "system", "audit_ok")]
    for loss in LOSS_LEVELS:
        for cfg in ALL_SYSTEMS:
            sel = [r for r in rows if r["loss"] == loss and r["system"] == cfg.name]
            summary.setdefault(str(loss), {})[cfg.name] = {
                m: {"mean": float(np.nanmean([r[m] for r in sel])),
                    "sd": float(np.nanstd([r[m] for r in sel], ddof=1)) if len(sel) > 1 else 0.0}
                for m in metrics
            } | {"audit_ok_all": all(r["audit_ok"] for r in sel), "runs": len(sel)}
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2))
    print("wrote", OUT)


if __name__ == "__main__":
    main()
