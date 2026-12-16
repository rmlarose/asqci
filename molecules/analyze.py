"""Crossover depths and error ratios from the sampling trials.

usage: python analyze.py
input:  output/trials/*.npz
output: results/crossover.json, results/ratio.json

For each molecule, F and subspace rule, with d(p) the mean over trials of (ASQCI error - QSCI error) at depth p:
  p* = 1 + max{p : d(p) >= 0}, so ASQCI has the lower mean error at every depth >= p*.
  If d(p_max) >= 0, p* is a lower bound (p* > p_max) and is reported as p_max + 1 with lower_bound = true.
  The 95% interval is the percentile bootstrap over trials (2000 resamples).
  R(p) = mean ASQCI error / mean QSCI error, with a delta-method standard error for paired trials.
"""
import glob
import json
import os

import numpy as np

BOOTSTRAP = 2000


def crossover(mean_difference):
    """p* (1-based) for each row of mean_difference[..., p]; second value is True where p* is only a lower bound."""
    depths = mean_difference.shape[-1]
    nonnegative = mean_difference >= 0
    last = np.where(nonnegative.any(-1), depths - 1 - np.argmax(nonnegative[..., ::-1], -1), -1)
    return last + 2, nonnegative[..., -1]


rng = np.random.default_rng(0)
crossover_results, ratio_results = {}, {}
for path in sorted(glob.glob("output/trials/*.npz")):
    data = np.load(path)
    molecule = os.path.basename(path)[:-len(".npz")].rsplit("_F", 1)[0]
    F = float(data["F"])
    asqci_error, qsci_error = data["asqci_error"], data["qsci_error"]
    trials, _, depths = asqci_error.shape
    key = f"{molecule}|F={F}"
    crossover_results[key] = dict(molecule=molecule, F=F, trials=trials, p_max=depths, rules={})
    ratio_results[key] = dict(molecule=molecule, F=F, trials=trials, p=list(range(1, depths + 1)), rules={})
    weights = rng.multinomial(trials, np.full(trials, 1 / trials), size=BOOTSTRAP) / trials
    for r, rule in enumerate(data["rules"]):
        a, b = asqci_error[:, r], qsci_error[:, r]
        p_star, lower_bound = crossover((a - b).mean(0))
        boot, _ = crossover(weights @ (a - b))
        crossover_results[key]["rules"][str(rule)] = dict(
            p_star=int(p_star), lower_bound=bool(lower_bound), ci95=np.percentile(boot, [2.5, 97.5]).tolist())
        ma, mb = a.mean(0), b.mean(0)
        covariance = ((a - ma) * (b - mb)).sum(0) / (trials - 1)
        variance = (a.var(0, ddof=1) / mb**2 + ma**2 * b.var(0, ddof=1) / mb**4 - 2 * ma * covariance / mb**3) / trials
        ratio_results[key]["rules"][str(rule)] = dict(ratio=(ma / mb).tolist(), ratio_se=np.sqrt(np.maximum(variance, 0)).tolist())
    print(key, {rule: v["p_star"] for rule, v in crossover_results[key]["rules"].items()})

os.makedirs("results", exist_ok=True)
json.dump(crossover_results, open("results/crossover.json", "w"), indent=1)
json.dump(ratio_results, open("results/ratio.json", "w"))
