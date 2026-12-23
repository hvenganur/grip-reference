"""Choose the decision-filter threshold k on separate tuning seeds (100-104), never on test seeds.

Rule: the smallest wasted cost among settings that miss no more faults than baseline B2.
"""
from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import numpy as np

from grip.metrics import score
from grip.pipeline import B2, FULL, Pipeline
from grip.plant import simulate

TUNE_SEEDS = range(100, 105)
OUT = Path(__file__).parent / "results"


def main() -> None:
    rows = []
    for k in range(1, 11):
        agg = {"k": k, "missed": 0, "false": 0, "dups": 0, "wasted": 0, "lat": []}
        base_missed = 0
        for seed in TUNE_SEEDS:
            run = simulate(seed)
            for cfg in (replace(FULL, decide_k=k), B2):
                p = Pipeline(cfg, run, np.random.default_rng([seed, 10]), 0.01)
                r = score(run, p.simulate(), p.net, p)
                if cfg is B2:
                    base_missed += r["missed_faults"]
                else:
                    agg["missed"] += r["missed_faults"]; agg["false"] += r["false_wos"]
                    agg["dups"] += r["duplicate_wos"]; agg["wasted"] += r["wasted_cost_usd"]
                    agg["lat"].append(r["lat_median_min"])
        agg["lat"] = float(np.mean(agg["lat"]))
        agg["b2_missed"] = base_missed
        rows.append(agg)
        print(agg, flush=True)
    ok = [r for r in rows if r["missed"] <= r["b2_missed"]]
    best = min(ok, key=lambda r: r["wasted"])
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "tuning_k.json").write_text(json.dumps({"rows": rows, "chosen_k": best["k"]}, indent=2))
    print("chosen k =", best["k"])


if __name__ == "__main__":
    main()
