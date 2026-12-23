"""Draw the two result figures at IEEE single-column width (3.5 in), 8 pt text."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

R = Path(__file__).resolve().parents[2] / "evaluation" / "results"
OUT = Path(__file__).parent
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "axes.spines.top": False,
                     "axes.spines.right": False})

s = json.load(open(R / "summary.json"))["0.01"]
order = ["B0 Threshold", "B1 Threshold + retry", "B2 Threshold + cooldown", "- Correlation",
         "- Decision filter", "- Reliable delivery", "- Governance", "Full framework"]
vals = [s[n]["duplicate_wos"]["mean"] + s[n]["false_wos"]["mean"] for n in order]
unap = [s[n]["unapproved_costly"]["mean"] for n in order]
fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.4), sharey=True)
y = range(len(order))
for ax, data, title in ((axes[0], vals, "Unnecessary work orders\n(duplicate + false), per run"),
                        (axes[1], unap, "Costly actions run without\nrequired approval, per run")):
    colors = ["#1f5fa8" if n == "Full framework" else "#9aa5b1" for n in order]
    ax.barh(list(y), [max(v, 0.1) for v in data], color=colors)
    ax.set_xscale("log")
    ax.set_title(title, fontsize=8)
    for i, v in enumerate(data):
        ax.text(max(v, 0.1) * 1.15, i, f"{v:,.1f}" if v < 10 else f"{v:,.0f}", va="center", fontsize=7)
    ax.set_xlim(0.1, 3e5)
axes[0].set_yticks(list(y), ["GRIP (full)" if n == "Full framework" else n for n in order])
axes[0].invert_yaxis()
fig.tight_layout()
for ext in ("png", "pdf", "eps"):
    fig.savefig(OUT / f"Fig_results.{ext}", dpi=300)

t = json.load(open(R / "tuning_k.json"))["rows"]
fig, ax = plt.subplots(figsize=(3.5, 2.4))
ax.plot([r["lat"] for r in t], [r["false"] for r in t], "o-", color="#1f5fa8", ms=4)
for r in t:
    ax.annotate(f"k={r['k']}", (r["lat"], r["false"]), textcoords="offset points", xytext=(4, 3), fontsize=7)
ax.set_yscale("log")
ax.set_xlabel("Median time from fault onset to work order (min)")
ax.set_ylabel("False work orders (5 tuning plants)")
fig.tight_layout()
for ext in ("png", "pdf", "eps"):
    fig.savefig(OUT / f"Fig_tradeoff_k.{ext}", dpi=300)
print("ok")

# ---- sensitivity figure (one-at-a-time, seeds 200-209) ----
sens = json.load(open(R / "sensitivity.json"))["factors"]
FULL, B2 = "Full framework", "B2 Threshold + cooldown"
panels = [("glitches", "false_wos", "Sensor glitches per asset-week", "False work orders / run", True),
          ("loss", "duplicate_wos", "ERP call failure probability", "Duplicate work orders / run", False),
          ("delay", "lat_median_min", "Approver median response (min)", "Median time to order (min)", False),
          ("faults", "missed_faults", "Real faults per asset-month", "Missed faults / run", False)]
fig, axes = plt.subplots(1, 4, figsize=(7.16, 1.95))
for ax, (fac, met, xl, yl, logy) in zip(axes, panels):
    pts = sens[fac]
    xs = [p["value"] for p in pts]
    for name, col, lab in ((B2, "#9aa5b1", "B2 cooldown"), (FULL, "#1f5fa8", "GRIP")):
        m = [max(p[name][met]["mean"], 0.05) for p in pts]
        lo = [max(p[name][met]["lo"], 0.05) for p in pts]
        hi = [max(p[name][met]["hi"], 0.05) for p in pts]
        ax.plot(xs, m, "o-", color=col, ms=3, lw=1.2, label=lab)
        ax.fill_between(xs, lo, hi, color=col, alpha=0.18, lw=0)
    if logy:
        ax.set_yscale("log")
    ax.set_xlabel(xl, fontsize=7)
    ax.set_ylabel(yl, fontsize=7)
    ax.tick_params(labelsize=7)
axes[0].legend(fontsize=7, frameon=False, loc="center right")
fig.tight_layout(w_pad=0.6)
for ext in ("png", "pdf", "eps"):
    fig.savefig(OUT / f"Fig_sensitivity.{ext}", dpi=300)
print("sensitivity ok")

# ---- single-column (3.5 in) versions for the journal layout ----
fig, axes = plt.subplots(2, 1, figsize=(3.5, 3.9), sharex=True)
labels = ["GRIP (full)" if n == "Full framework" else n for n in order]
for ax, data, title in ((axes[0], vals, "Unnecessary orders per run"),
                        (axes[1], unap, "Unapproved costly actions per run")):
    colors = ["#1f5fa8" if n == "Full framework" else "#9aa5b1" for n in order]
    ax.barh(list(y), [max(v, 0.1) for v in data], color=colors, height=0.7)
    ax.set_xscale("log"); ax.set_xlim(0.1, 4e5)
    ax.set_title(title, fontsize=7.5)
    for i, v in enumerate(data):
        ax.text(max(v, 0.1) * 1.2, i, f"{v:,.1f}" if v < 10 else f"{v:,.0f}", va="center", fontsize=6.5)
    ax.set_yticks(list(y), labels, fontsize=7)
    ax.invert_yaxis()
fig.tight_layout(h_pad=0.8)
for ext in ("png", "pdf", "eps"):
    fig.savefig(OUT / f"Fig_results_col.{ext}", dpi=300)

fig, axes = plt.subplots(2, 2, figsize=(3.5, 3.3))
for ax, (fac, met, xl, yl, logy) in zip(axes.flat, panels):
    pts = sens[fac]; xs = [p["value"] for p in pts]
    for name, col, lab in ((B2, "#9aa5b1", "B2 cooldown"), (FULL, "#1f5fa8", "GRIP")):
        m = [max(p[name][met]["mean"], 0.05) for p in pts]
        lo = [max(p[name][met]["lo"], 0.05 if logy else 0) for p in pts]
        hi = [max(p[name][met]["hi"], 0.05) for p in pts]
        ax.plot(xs, m, "o-", color=col, ms=2.5, lw=1.1, label=lab)
        ax.fill_between(xs, lo, hi, color=col, alpha=0.18, lw=0)
    if logy: ax.set_yscale("log")
    ax.set_xlabel(xl, fontsize=6.5); ax.set_ylabel(yl, fontsize=6.5); ax.tick_params(labelsize=6.5)
axes[0, 0].legend(fontsize=6.5, frameon=False, loc="center right")
fig.tight_layout(w_pad=0.5, h_pad=0.6)
for ext in ("png", "pdf", "eps"):
    fig.savefig(OUT / f"Fig_sensitivity_col.{ext}", dpi=300)
print("col ok")
