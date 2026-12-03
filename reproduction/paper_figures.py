"""Regenerate manuscript figures from checksummed experiment artifacts."""

import argparse
import json
from pathlib import Path
import subprocess

from reproduction.artifacts import checked_path


REPO_ROOT = Path(__file__).resolve().parents[1]
FIGURES = REPO_ROOT / "reproduction/figure_inputs.json"


def plot_simplification(manifest: dict, output: Path, answers: Path) -> list:
    import matplotlib

    # The simplification plots use the PDF canvas to lay out their text.
    matplotlib.use("pdf")
    from evaluations.benchmark_plotting_only import plot

    runs = manifest["simplification"]
    inputs = [checked_path(REPO_ROOT / run["scores"], run["sha256"]) for run in runs]
    figures = []
    for run, source in zip(runs, inputs):
        paths = [output / run["agreement"], output / run["correlation"]]
        for path in paths:
            path.parent.mkdir(parents=True, exist_ok=True)
        plot(str(source), *(str(path) for path in paths), dataset_name=run["dataset"])
        figures.extend(paths)
    return figures


def paired_inputs(runs: list, answers: Path) -> list:
    return [
        (
            checked_path(answers / run["base"], run["base_sha256"]),
            checked_path(answers / run["instruct"], run["instruct_sha256"]),
        )
        for run in runs
    ]


def plot_surprisal(manifest: dict, output: Path, answers: Path) -> list:
    from utils.surprisal_alignment_dist import plot_surprisal_distributions

    runs = manifest["surprisal"]
    inputs = paired_inputs(runs, answers)
    figures = []
    for run, (base, instruct) in zip(runs, inputs):
        dest = output / run["figure"]
        plot_surprisal_distributions(
            str(base), str(instruct),
            output_dir=str(dest.parent),
            plot_filename=dest.name,
            stats_filename=f"{dest.stem}_stats.csv",
        )
        figures.append(dest)
    return figures


def plot_controls(manifest: dict, output: Path, answers: Path) -> list:
    import pandas as pd

    from reproduction.qa_plots import DATASETS, METRICS, plot_baseline_coefficients, plot_baseline_lr

    run = manifest["controls"]
    results = pd.read_csv(checked_path(REPO_ROOT / run["results"], run["sha256"]))
    results["Dataset"] = pd.Categorical(results["Dataset"], DATASETS, ordered=True)
    results["Metric"] = pd.Categorical(results["Metric"], METRICS, ordered=True)
    output.mkdir(parents=True, exist_ok=True)
    figures = []
    for baseline, spec in run["figures"].items():
        rows = results[results["Baseline"] == baseline]
        lr_path = output / spec["likelihood_ratio"]
        coef_path = output / spec["coefficient"]
        plot_baseline_lr(rows, spec["label"], lr_path)
        plot_baseline_coefficients(rows, coef_path)
        figures.extend([lr_path, coef_path])
    return figures


def plot_lengths(manifest: dict, output: Path, answers: Path) -> list:
    import pandas as pd

    from reproduction.qa_plots import plot_token_lengths

    run = manifest["token-lengths"]
    counts = pd.read_csv(checked_path(REPO_ROOT / run["length_counts"], run["sha256"]))
    destination = output / run["figure"]
    destination.parent.mkdir(parents=True, exist_ok=True)
    plot_token_lengths(counts, destination)
    return [destination]


def plot_length_controls(manifest: dict, output: Path, answers: Path) -> list:
    import matplotlib.pyplot as plt
    import pandas as pd

    from reproduction.length_control import fit_native_runs, read_runs, with_figure_features, write_results
    from utils.coef_plots import make_plots
    from utils.lrt_plot import generate_lrt_plot

    revisions = manifest["token-lengths"]["tokenizers"]
    runs = read_runs()
    results = fit_native_runs(runs, answers, revisions)
    figure_results = fit_native_runs(with_figure_features(runs), answers, revisions)
    keys = ["model", "dataset", "metric"]
    with_variants = results.set_index(keys)
    with_variants.update(figure_results.set_index(keys))
    with_variants = with_variants.reset_index()
    results_dir = output.parent / "length_control"
    write_results(results, results_dir)
    figure_data = results_dir / "figures"
    figure_data.mkdir(exist_ok=True)

    output.mkdir(parents=True, exist_ok=True)
    figures = []
    for spec in manifest["length-plots"]:
        dest = output / spec["figure"]
        reference = pd.read_csv(checked_path(REPO_ROOT / spec["data"], spec["sha256"]))
        selected = with_variants if spec["use_figure_features"] else results
        rows = selected[selected["table"] == spec["table"]]
        data = figure_data / dest.with_suffix(".csv").name
        write_length_plot_data(rows, reference, spec["kind"], data)
        plt.switch_backend(spec["backend"])
        with plt.rc_context():
            plt.rcdefaults()
            if spec["kind"] == "lr":
                generate_lrt_plot(str(data), str(dest), y_max=max(120.0, rows["lr"].max() * 1.05))
            else:
                make_plots(str(data), str(output), dest.name, heatmap=False)
        figures.append(dest)
    return figures


def write_length_plot_data(rows, reference, kind: str, path: Path) -> None:
    from reproduction.length_control import ALPHA, METRICS

    if kind == "lr":
        columns = rows["dataset"] + "_" + rows["metric"].map(METRICS)
        data = rows.assign(column=columns).pivot(index="model", columns="column", values="lr")
        data = data.reindex(index=reference["Model"], columns=reference.columns[1:])
        if data.isna().to_numpy().any():
            raise ValueError(f"Missing tokenizer-based likelihood ratios for {path.name}")
        data.to_csv(path)
    else:
        keys = ["Model", "Dataset", "Metric"]
        data = rows.assign(Model=rows["model"], Dataset=rows["dataset"],
                           Metric="LACE_" + rows["metric"].map(METRICS),
                           Coefficient=rows["coefficient"], Significant=rows["coefficient_p"] < ALPHA)
        data = reference[keys].merge(data[reference.columns], on=keys, how="left", validate="one_to_one")
        if data["Coefficient"].isna().any():
            raise ValueError(f"Missing tokenizer-based coefficients for {path.name}")
        data.to_csv(path, index=False)


def plot_slopes(manifest: dict, output: Path, answers: Path) -> list:
    import matplotlib
    import numpy as np
    import pandas as pd

    matplotlib.use("pdf")
    from utils.dual_space_rlhf import plot_dual_space
    from utils.surprisal_alignment_dist import load_surprisal_records
    from utils.surprisal_slopes import fit_slopes, plot_slope_comparison

    metrics = ["lace_core", "lace_full"]
    datasets = manifest["slopes"]
    reference_dir = REPO_ROOT / "reproduction/reference/gsm8k_dual_space"
    scores = {
        dataset: pd.read_csv(
            checked_path(REPO_ROOT / run["scores"], run["sha256"]),
            usecols=["id", "question", *metrics], dtype={"id": str},
        ).set_index("id", verify_integrity=True)
        for dataset, run in datasets.items()
    }
    runs = manifest["surprisal"]
    figures = []
    for run, (base_path, instruct_path) in zip(runs, paired_inputs(runs, answers)):
        dataset = run["dataset"]
        base = {str(key): row for key, row in load_surprisal_records(base_path).items()}
        instruct = {str(key): row for key, row in load_surprisal_records(instruct_path).items()}
        ids = sorted(base)
        if base.keys() != instruct.keys() or set(ids) != set(scores[dataset].index):
            raise ValueError(f"Different question IDs for {dataset} / {run['model']}")
        data = scores[dataset].loc[ids].copy()
        for condition, records in (("base", base), ("instruct", instruct)):
            if data["question"].tolist() != [records[key]["question"] for key in ids]:
                raise ValueError(f"Different {condition} question text for {dataset} / {run['model']}")
            data[f"surprisal_{condition}"] = [float(records[key]["surprisal"]) for key in ids]

        model = "olmo" if run["model"] == "allenai" else run["model"]
        slopes = fit_slopes(data, model, metrics)
        if dataset == "gsm8k":
            archived = pd.read_csv(reference_dir / f"gsm8k_{model}_base_instruct_slopes.csv")
            expected = archived[archived["metric"].isin(["dlt_core", "dlt_full"])][["slope", "intercept"]]
            if not np.allclose(slopes[["slope", "intercept"]], expected, rtol=1e-10, atol=1e-12):
                raise ValueError(f"GSM8K slopes differ from the archived values for {model}")

        csv_dir = output / "slope_data" / dataset
        csv_dir.mkdir(parents=True, exist_ok=True)
        slopes.to_csv(csv_dir / f"{dataset}_{model}_base_instruct_slopes.csv", index=False)
        figure = output / run["slope_figure"]
        figure.parent.mkdir(parents=True, exist_ok=True)
        plot_slope_comparison(data, slopes, {metric: metric for metric in metrics}, figure, seed=0)
        figures.append(figure)

    for dataset, run in datasets.items():
        figure = output / run["dual_space"]
        figure.parent.mkdir(parents=True, exist_ok=True)
        plot_dual_space(str(output / "slope_data" / dataset), str(figure))
        figures.append(figure)
    return figures


def compare_figures(paths: list, output: Path, reference: Path) -> None:
    def render(path: Path) -> bytes:
        return subprocess.check_output(["pdftoppm", "-r", "65", "-singlefile", str(path)])

    differences = []
    for figure in paths:
        relative_path = figure.relative_to(output)
        if render(figure) != render(reference / relative_path):
            differences.append(str(relative_path))
    if differences:
        raise ValueError("Rendered figures differ from the reference:\n" + "\n".join(differences))
    print(f"Verified {len(paths)} figures against the reference PDFs at 65 DPI.")


def main() -> None:
    stages = {
        "simplification": plot_simplification,
        "surprisal": plot_surprisal,
        "controls": plot_controls,
        "token-lengths": plot_lengths,
        "length-plots": plot_length_controls,
        "slopes": plot_slopes,
    }
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=stages)
    parser.add_argument("--output-dir", type=Path, default=REPO_ROOT / "build/paper/plots")
    parser.add_argument("--answers-dir", type=Path, default=REPO_ROOT / "portaloutputs")
    parser.add_argument("--reference-dir", type=Path, metavar="PAPER_PLOTS",
                        help="compare generated figures to the manuscript plots directory using Poppler")
    args = parser.parse_args()

    try:
        with FIGURES.open(encoding="utf-8") as handle:
            manifest = json.load(handle)
        paths = stages[args.stage](manifest, args.output_dir, args.answers_dir)
        if args.reference_dir is not None:
            compare_figures(paths, args.output_dir, args.reference_dir)
    except (OSError, ValueError, subprocess.CalledProcessError) as exc:
        parser.exit(1, f"{exc}\n")
    print(f"Wrote {len(paths)} figures to {args.output_dir}")


if __name__ == "__main__":
    main()
