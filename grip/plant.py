"""Simulated plant: assets, sensor readings, injected faults, noise and alerts.

Every number here is a simulation assumption, stated so a reader can change it.
Readings are sampled once a minute.  The detector raises an alert for every
reading above a threshold, which is how simple threshold monitoring behaves and
what produces alert storms.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

SAMPLE_S = 60                     # one reading per minute
VIB_BASE, VIB_SD = 2.0, 0.25      # vibration velocity, mm/s RMS
VIB_HIGH, VIB_CRIT = 4.5, 9.0     # alert thresholds, mm/s RMS
TEMP_BASE, TEMP_SD = 55.0, 1.5    # bearing housing temperature, deg C
TEMP_HIGH = 75.0

FAULT_TYPES = {
    #   name             sensor   peak level      ramp (h)    extra noise sd
    "bearing_wear":   ("vib",  (6.0, 8.0),   (2.0, 6.0),  0.4),
    "misalignment":   ("vib",  (4.8, 5.6),   (1.0, 3.0),  0.8),   # intermittent
    "motor_failure":  ("vib",  (11.0, 14.0), (0.5, 1.0),  0.6),
    "overheating":    ("temp", (80.0, 90.0), (1.0, 4.0),  1.5),
}


@dataclass
class Fault:
    fid: int
    asset: str
    kind: str
    family: str
    onset: float      # seconds from start
    end: float


@dataclass
class Alert:
    aid: int
    t: float
    asset: str
    family: str       # "vib" or "temp"
    code: str         # VIB_HIGH, VIB_CRITICAL, TEMP_HIGH
    value: float


@dataclass
class PlantRun:
    faults: list[Fault]
    alerts: list[Alert] = field(default_factory=list)
    duration_s: float = 0.0
    n_assets: int = 0


def _code(family: str, v: float) -> str | None:
    if family == "vib":
        if v >= VIB_CRIT:
            return "VIB_CRITICAL"
        if v >= VIB_HIGH:
            return "VIB_HIGH"
        return None
    return "TEMP_HIGH" if v >= TEMP_HIGH else None


def simulate(seed: int, n_assets: int = 40, days: float = 14.0,
             faults_per_asset_month: float = 2.0,
             spike_p: float = 4e-4, glitches_per_asset_week: float = 1.0,
             broker_dup_p: float = 0.01) -> PlantRun:
    """Generate readings for every asset and return the alert stream.

    broker_dup_p: chance an alert is delivered twice (MQTT QoS 1 is at-least-once).
    """
    rng = np.random.default_rng(seed)
    n = int(days * 86400 / SAMPLE_S)
    t = np.arange(n) * SAMPLE_S
    faults: list[Fault] = []
    alerts: list[Alert] = []
    fid = 0
    for a in range(n_assets):
        asset = f"A{a:03d}"
        sig = {
            "vib": rng.normal(VIB_BASE, VIB_SD, n),
            "temp": rng.normal(TEMP_BASE, TEMP_SD, n),
        }
        # --- injected faults (ground truth) ---
        k = rng.poisson(faults_per_asset_month * days / 30.0)
        for _ in range(k):
            kind = rng.choice(list(FAULT_TYPES))
            fam, peak_rng, ramp_rng, extra_sd = FAULT_TYPES[kind]
            onset_i = int(rng.integers(0, n - 60))
            ramp = int(rng.uniform(*ramp_rng) * 60)
            dur = int(rng.uniform(6, 24) * 60)          # active window, minutes
            end_i = min(n, onset_i + dur)
            peak = rng.uniform(*peak_rng)
            base = VIB_BASE if fam == "vib" else TEMP_BASE
            idx = np.arange(onset_i, end_i)
            level = base + (peak - base) * np.clip((idx - onset_i) / max(ramp, 1), 0, 1)
            sig[fam][idx] = level + rng.normal(0, extra_sd, idx.size)
            faults.append(Fault(fid, asset, kind, fam, float(t[onset_i]), float(t[end_i - 1])))
            fid += 1
        # --- transient spikes: single readings far above normal (false alarms) ---
        for fam, lo, hi, p in (("vib", 5.0, 12.0, spike_p), ("temp", 76.0, 85.0, spike_p / 2)):
            hit = rng.random(n) < p
            sig[fam][hit] = rng.uniform(lo, hi, hit.sum())
        # --- sensor glitch episodes: loose cable, 10-40 min of intermittent bad readings ---
        g = rng.poisson(glitches_per_asset_week * days / 7.0)
        for _ in range(g):
            s = int(rng.integers(0, n - 40))
            ln = int(rng.integers(10, 41))
            idx = np.arange(s, min(n, s + ln))
            bad = idx[rng.random(idx.size) < 0.4]
            sig["vib"][bad] = rng.uniform(5.0, 10.0, bad.size)
        # --- detector: one alert per reading over threshold ---
        for fam in ("vib", "temp"):
            thr = VIB_HIGH if fam == "vib" else TEMP_HIGH
            for i in np.nonzero(sig[fam] >= thr)[0]:
                v = float(sig[fam][i])
                alerts.append(Alert(-1, float(t[i]), asset, fam, _code(fam, v), v))
    alerts.sort(key=lambda x: (x.t, x.asset, x.family))
    for i, al in enumerate(alerts):
        al.aid = i
    # broker redelivery (at-least-once): same message id delivered again 1 s later
    dups = [Alert(al.aid, al.t + 1.0, al.asset, al.family, al.code, al.value)
            for al in alerts if rng.random() < broker_dup_p]
    alerts.extend(dups)
    alerts.sort(key=lambda x: (x.t, x.asset, x.family))
    return PlantRun(faults=faults, alerts=alerts, duration_s=float(n * SAMPLE_S), n_assets=n_assets)
