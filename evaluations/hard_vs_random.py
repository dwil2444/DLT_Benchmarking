"""Monte Carlo estimates for syntactically hard subsets of scored examples."""

import numpy as np
import pandas as pd

from utils.logger import CustomLogger


logger = CustomLogger(__name__)


def estimate_deltas(data: pd.DataFrame, model: str, metrics, top_p: float, n_reps: int,
                    seed: int, performance: str = "accuracy") -> tuple:
    rng = np.random.default_rng(seed)
    summary_rows, delta_rows = [], []
    n_hard = int(np.ceil(top_p * len(data)))

    for metric in metrics:
        if metric not in data or data[metric].nunique() < 2:
            logger.info(f"Skipping {metric} because it has insufficient variance.")
            continue

        hard = data.sort_values(metric, ascending=False).head(n_hard)
        hard_mean = hard[performance].mean()
        deltas = []
        for rep in range(n_reps):
            random = data.sample(n=n_hard, replace=False, random_state=rng.integers(10**9))
            delta = random[performance].mean() - hard_mean
            deltas.append(delta)
            delta_rows.append({
                "complexity_metric": metric, "perf_metric": performance,
                "rep": rep, "delta": delta, "model_name": model,
            })

        deltas = np.asarray(deltas)
        ci_low, ci_high = np.percentile(deltas, [2.5, 97.5])
        summary_rows.append({
            "complexity_metric": metric,
            "perf_metric": performance,
            "n_total": len(data),
            "n_hard": n_hard,
            "mean_random": data[performance].mean(),
            "mean_hard": hard_mean,
            "delta_mean": deltas.mean(),
            "delta_std": deltas.std(ddof=1),
            "ci_low": ci_low,
            "ci_high": ci_high,
            "p_one_sided": (1 + (deltas <= 0).sum()) / (len(deltas) + 1),
            "n_reps": n_reps,
            "model_name": model,
        })

    return pd.DataFrame(summary_rows), pd.DataFrame(delta_rows)
