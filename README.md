# GRIP: Governed, Reliable Integration of IIoT Predictive-Maintenance Alerts into ERP

Reference implementation and evaluation for the article "Reliable and Governed Integration of
Industrial IoT Predictive Maintenance Alerts into Cloud ERP Systems" (H. Venganur).

GRIP places four safeguards between IIoT alert streams and a cloud ERP: incident correlation
with escalation, a persistence-based decision filter, cost-tiered human approval, and idempotent
delivery with a transactional outbox and a hash-chained audit log.

Everything runs in simulation: a 40-asset plant over 14 days with injected faults, sensor noise,
broker redelivery, an unreliable network to an ERP stand-in, and simulated human approvers.
All parameters are stated in `grip/plant.py`, `grip/erp.py` and `grip/pipeline.py`.

## Reproduce

Requires Python 3.10+.

    pip install -r requirements.txt
    python -m pytest -q tests              # unit tests
    python -m evaluation.tune_k            # choose decision-filter k on tuning plants (seeds 100-104)
    python -m evaluation.run_evaluation    # 30 test plants x 3 network-failure levels x 8 systems
    python -m evaluation.statistics        # 95% confidence intervals and paired Wilcoxon tests
    python -m evaluation.sensitivity       # one-at-a-time sensitivity analysis (seeds 200-209)
    python docs/figures/make_figures.py    # figures

The main evaluation takes about 6 minutes and the sensitivity analysis about 10 minutes on a laptop.
All seeds are fixed, so results are reproducible. Raw results are in `evaluation/results/`.

## Systems compared

B0 threshold, B1 threshold + retry, B2 threshold + cooldown (common industry practice),
the full framework, and four ablations (each safeguard removed).

## License

MIT (see LICENSE).
