"""Reproduce the paper's length-control regressions from its feature tables."""

import argparse
import csv
from pathlib import Path
from typing import Optional

import pandas as pd
from scipy.stats import chi2

from evaluations.logistic_regression import fit_logit
from reproduction.artifacts import checked_path


REPO_ROOT = Path(__file__).resolve().parents[1]
MANIFEST = REPO_ROOT / "reproduction/length_control_manifest.csv"
EXPECTED = REPO_ROOT / "reproduction/length_control_expected.csv"
METRICS = {"lace_core": "Core", "lace_full": "Full"}
FEATURE_COLUMNS = ["correctness", "length", *METRICS]
ALPHA = 0.05


def load_features(run: dict, rebuild_from: Optional[Path]) -> pd.DataFrame:
    if rebuild_from is not None and run["answer_path"]:
        from evaluations.hierarchical_length_control_v2 import build_dataframe

        path = checked_path(rebuild_from / run["answer_path"], run["answer_sha256"])
        scoring = run["scoring"]
        features = build_dataframe(
            str(path),
            is_numeric=scoring in {"numeric", "mixed"},
            is_freeform=scoring == "mixed",
            freeform_f1_threshold=1.0,
        )[FEATURE_COLUMNS]
    else:
        path = checked_path(REPO_ROOT / run["feature_path"], run["feature_sha256"])
        features = pd.read_csv(path, usecols=FEATURE_COLUMNS)

    if len(features) != int(run["rows"]) or features.isna().to_numpy().any():
        raise ValueError(f"Unexpected observation count or missing feature values in {path}")
    if set(features["correctness"]) != {0, 1}:
        raise ValueError(f"Expected binary correctness with both classes present in {path}")
    return features


def fit_runs(manifest: Path, rebuild_from: Optional[Path]) -> pd.DataFrame:
    results = []
    with manifest.open(newline="", encoding="utf-8") as handle:
        for run in csv.DictReader(handle):
            features = load_features(run, rebuild_from)
            label = f"{run['model']} / {run['dataset']}"
            baseline = fit_logit("correctness ~ length", features, label)
            for metric in METRICS:
                full = fit_logit(f"correctness ~ length + {metric}", features, f"{label} / {metric}")
                if not baseline.mle_retvals["converged"] or not full.mle_retvals["converged"]:
                    raise ValueError(f"Model did not converge for {label} / {metric}")
                lr = 2 * (full.llf - baseline.llf)
                results.append({
                    "table": run["table"],
                    "model": run["model"],
                    "dataset": run["dataset"],
                    "metric": metric,
                    "n": int(full.nobs),
                    "coefficient": full.params[metric],
                    "coefficient_p": full.pvalues[metric],
                    "lr": lr,
                    "lr_p": chi2.sf(lr, 1),
                })
    return pd.DataFrame(results)


def validate_paper_values(results: pd.DataFrame) -> None:
    keys = ["model", "dataset", "metric"]
    expected = pd.read_csv(EXPECTED, dtype=str).set_index(keys, verify_integrity=True)
    actual = results.set_index(keys, verify_integrity=True)
    if set(actual.index) != set(expected.index):
        raise ValueError("Regression results and reference values cover different runs.")
    differences = []
    for key, row in actual.iterrows():
        values = (f"{row.coefficient:.4f}", f"{row.lr:.2f}", str(row.coefficient_p < ALPHA).lower())
        reference = tuple(expected.loc[key, ["coefficient", "lr", "significant"]])
        if values != reference:
            differences.append(f"{' / '.join(key)} expected {reference}, got {values}")
    if differences:
        raise ValueError("Results differ from the paper:\n" + "\n".join(differences))


def latex_cell(coefficient: float, lr: float, significant: bool) -> str:
    coef_text = f"{coefficient:.4f}"
    lr_text = f"{lr:.2f}"
    if significant:
        coef_text = rf"\textbf{{{coef_text}}}"
        lr_text = rf"\textbf{{{lr_text}}}"
    if coefficient < 0:
        coef_text = rf"\underline{{{coef_text}}}"
    return f"{coef_text}, {lr_text}"


def write_table_outputs(results: pd.DataFrame, output: Path, plots: bool) -> None:
    output.mkdir(parents=True, exist_ok=True)
    with (output / "table_rows.tex").open("w", encoding="utf-8") as handle:
        for model, rows in results.groupby("model", sort=False):
            cells = [latex_cell(r.coefficient, r.lr, r.coefficient_p < ALPHA) for r in rows.itertuples()]
            handle.write(" & ".join([model, *cells]) + " \\\\\n")

    coefficients = pd.DataFrame({
        "Model": results["model"],
        "Dataset": results["dataset"],
        "Metric": results["metric"].map({key: f"LACE-{value}" for key, value in METRICS.items()}),
        "Coefficient": results["coefficient"],
        "Significant": results["coefficient_p"] < ALPHA,
    })
    coefficients_path = output / "coefficient_data.csv"
    coefficients.to_csv(coefficients_path, index=False)

    indexed = results.assign(column=results["dataset"] + "_" + results["metric"].map(METRICS))
    lr = indexed.pivot(index="model", columns="column", values="lr")
    model_order = results["model"].drop_duplicates()
    lr = lr.reindex(index=model_order, columns=indexed["column"].drop_duplicates())
    lr_path = output / "lr_statistics_data.csv"
    lr.rename_axis("Model").to_csv(lr_path)

    if plots:
        from utils.coef_plots import make_plots
        from utils.lrt_plot import generate_lrt_plot

        make_plots(str(coefficients_path), str(output), "coefficient_plot.pdf", heatmap=False)
        y_max = 120.0 if output.name == "main" else 10.0
        generate_lrt_plot(str(lr_path), str(output / "lrt_plot.pdf"), y_max=y_max)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=REPO_ROOT / "build/paper/length_control")
    parser.add_argument(
        "--rebuild-from", type=Path, metavar="PORTALOUTPUTS",
        help="recompute the four archived OLMo runs recorded in the manifest",
    )
    parser.add_argument("--plots", action="store_true", help="also write PDFs using the repo plotters")
    args = parser.parse_args()
    try:
        results = fit_runs(MANIFEST, args.rebuild_from)
        validate_paper_values(results)
        args.output_dir.mkdir(parents=True, exist_ok=True)
        results.to_csv(args.output_dir / "results.csv", index=False)
        for table, rows in results.groupby("table", sort=False):
            write_table_outputs(rows, args.output_dir / table, args.plots)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"{exc}\n")
    print(f"Verified {len(results)} paper results. Wrote files to {args.output_dir}")


if __name__ == "__main__":
    main()
