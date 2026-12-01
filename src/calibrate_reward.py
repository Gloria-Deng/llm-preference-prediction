import json
from pathlib import Path
import numpy as np

import argparse
_ap = argparse.ArgumentParser(description="Calibrate pairwise reward score temperature and tie probability.")
_ap.add_argument("--input", type=Path, default=Path("data/reward_val.npz"))
_ap.add_argument("--output", type=Path, default=Path("outputs/calibration_analysis.json"))
_args = _ap.parse_args()
NPZ = _args.input
OUT = _args.output
OUT.parent.mkdir(parents=True, exist_ok=True)
z = np.load(NPZ)
s = np.asarray(z['scores'], dtype=np.float64)
y = np.asarray(z['y'], dtype=np.int64)
diff = s[:, 0] - s[:, 1]
temps = np.array([2., 4., 8., 16., 32., 64.])
ties = np.array([0., .1, .2, .25, .3, .35, .4, .45, .5])


def grid_losses(d, labels):
    losses = np.empty((len(temps), len(ties)), dtype=np.float64)
    for i, temp in enumerate(temps):
        pa = 1.0 / (1.0 + np.exp(-np.clip(d / temp, -50, 50)))
        for j, tie in enumerate(ties):
            p = np.stack([(1-tie)*pa, (1-tie)*(1-pa), np.full(len(labels), tie)], axis=1)
            p = np.clip(p, 1e-9, 1.0)
            p /= p.sum(1, keepdims=True)
            losses[i, j] = -np.log(p[np.arange(len(labels)), labels]).mean()
    return losses


losses = grid_losses(diff, y)
i, j = np.unravel_index(np.argmin(losses), losses.shape)
best_temp, best_tie = float(temps[i]), float(ties[j])
pa = 1.0 / (1.0 + np.exp(-np.clip(diff / best_temp, -50, 50)))
p = np.stack([(1-best_tie)*pa, (1-best_tie)*(1-pa), np.full(len(y), best_tie)], axis=1)
p = np.clip(p, 1e-9, 1.0); p /= p.sum(1, keepdims=True)
row_loss = -np.log(p[np.arange(len(y)), y])
rng = np.random.default_rng(20261126)
boot = []
for _ in range(2000):
    idx = rng.integers(0, len(y), len(y))
    bl = grid_losses(diff[idx], y[idx])
    bi, bj = np.unravel_index(np.argmin(bl), bl.shape)
    boot.append((float(temps[bi]), float(ties[bj]), float(bl[bi, bj])))
boot = np.asarray(boot)
result = {
    'rows': int(len(y)),
    'best_in_sample_log_loss': float(losses[i, j]),
    'best_temp': best_temp,
    'best_tie': best_tie,
    'best_accuracy': float((p.argmax(1) == y).mean()),
    'per_class_log_loss': {str(k): float(row_loss[y == k].mean()) for k in range(3)},
    'bootstrap_best_temp_counts': {str(t): int((boot[:, 0] == t).sum()) for t in temps},
    'bootstrap_best_tie_counts': {str(t): int((boot[:, 1] == t).sum()) for t in ties},
    'bootstrap_loss_quantiles': {str(q): float(np.quantile(boot[:, 2], q)) for q in [.025, .5, .975]},
    'caveat': 'In-sample diagnostic on competition train rows; not an official leaderboard score.',
}
OUT.write_text(json.dumps(result, indent=2), encoding='utf-8')
print(json.dumps(result, indent=2), flush=True)
