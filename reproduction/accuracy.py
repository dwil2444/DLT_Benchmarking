"""Run the paper's hard-vs-random accuracy experiment with an explicit seed."""

import argparse
import json
from pathlib import Path

import pandas as pd

from evaluations.hard_vs_random import estimate_deltas
from reproduction.artifacts import checked_path
from reproduction.paper_figures import FIGURES, REPO_ROOT
from reproduction.tokenizer_lengths import MODELS, question_token_lengths


METRICS = ["dlt_core", "dlt_full", "tunit_len", "mdl", "sub_clause", "length"]
TABLE_ORDER = ["dlt_core", "dlt_full", "tunit_len", "mdl", "length", "sub_clause"]
PAPER_VALUES = REPO_ROOT / "reproduction/accuracy_expected.csv"


def score_questions(path: Path) -> pd.DataFrame:
    from complexity_metrics import get_nlp
    from complexity_metrics.dependency_length import mean_dependency_length_from_doc
    from complexity_metrics.num_sub_clauses import subordinate_clauses_from_doc
    from complexity_metrics.tunit_length import mean_tunit_length_from_doc

    data = pd.read_csv(path, usecols=["id", "question", "lace_core", "lace_full"], dtype={"id": str})
    data = data.set_index("id", verify_integrity=True).rename(columns={"lace_core": "dlt_core", "lace_full": "dlt_full"})
    dependent = [
        (mean_tunit_length_from_doc(doc), mean_dependency_length_from_doc(doc), subordinate_clauses_from_doc(doc))
        for doc in get_nlp().pipe(data["question"], batch_size=128)
    ]
    data[["tunit_len", "mdl", "sub_clause"]] = dependent
    return data


def scored_answers(dataset: str, path: Path, gsm8k: Path) -> list:
    from evaluations.gsm8k_rvu_accuracy import compute_accuracy as score_gsm8k
    from evaluations.mcqa_rvu_accuracy import compute_accuracy as score_mcqa

    records = json.loads(path.read_bytes())
    if dataset != "gsm8k":
        return score_mcqa(records)

    responses = {str(row["id"]): row for row in records}
    prepared = json.loads(gsm8k.read_bytes())
    if len(responses) != len(records) or set(responses) != {str(row["id"]) for row in prepared}:
        raise ValueError(f"GSM8K input examples differ from the saved answers in {path}")
    rows = []
    for row in prepared:
        response = responses[str(row["id"])]
        if row["question"] != response["question"]:
            raise ValueError(f"GSM8K question text differs for {row['id']}")
        rows.append({**response, "answer": row["gold_answer"]})
    return score_gsm8k(rows)


def run_accuracy(manifest: dict, answers: Path, output: Path) -> pd.DataFrame:
    config = manifest["accuracy"]
    gsm8k = checked_path(REPO_ROOT / config["gsm8k_data"], config["gsm8k_sha256"])
    runs = [
        (run, checked_path(answers / run["instruct"], run["instruct_sha256"]))
        for run in manifest["surprisal"]
    ]
    output.mkdir(parents=True, exist_ok=True)
    summaries = []
    for dataset in config["datasets"]:
        feature = manifest["slopes"][dataset]
        print(f"Computing hard-subset features for {dataset}.", flush=True)
        features = score_questions(checked_path(REPO_ROOT / feature["scores"], feature["sha256"]))
        for run, path in runs:
            if run["dataset"] != dataset:
                continue
            model = run["model"]
            records = scored_answers(dataset, path, gsm8k)
            ids = [str(row["id"]) for row in records]
            if len(ids) != len(features) or set(ids) != set(features.index):
                raise ValueError(f"Question IDs differ for {dataset} / {model}")
            data = features.loc[ids].copy()
            if data["question"].tolist() != [row["question"] for row in records]:
                raise ValueError(f"Question text differs for {dataset} / {model}")
            data["length"] = question_token_lengths(data["question"], model, manifest["token-lengths"]["tokenizers"])
            data["accuracy"] = [row["accuracy"] for row in records]
            summary, deltas = estimate_deltas(data, model, METRICS, config["top_p"], config["n_reps"], config["seed"])
            if len(summary) != len(METRICS):
                raise ValueError(f"Missing metric results for {dataset} / {model}")
            deltas.to_csv(output / f"{dataset}_{model}_draws.csv", index=False)
            summaries.append(summary.assign(dataset=dataset, length_method=config["length_method"]))
            print(f"Finished {dataset} / {model}.", flush=True)
    return pd.concat(summaries, ignore_index=True)


def write_table_rows(results: pd.DataFrame, path: Path) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for dataset, group in results.groupby("dataset", sort=False):
            handle.write(rf"\multicolumn{{7}}{{c}}{{{dataset}}}" + " \\\\\n")
            for model, rows in group.groupby("model_name", sort=False):
                rows = rows.set_index("complexity_metric").loc[TABLE_ORDER]
                shown_means = rows["delta_mean"].round(3)
                cells = []
                for metric, row in rows.iterrows():
                    cell = rf"\errpm{{{row['delta_mean']:.3f}}}{{{row['delta_std']:.3f}}}"
                    if row["p_one_sided"] < 0.05:
                        cell = rf"\textbf{{{cell}}}"
                    if shown_means[metric] == shown_means.max():
                        cell = rf"\rowmax{{{cell}}}"
                    cells.append(cell)
                handle.write(" & ".join([MODELS[model][0], *cells]) + " \\\\\n")


def compare_table(results: pd.DataFrame, destination: Path) -> int:
    columns = ["dataset", "model_name", "complexity_metric"]
    paper = pd.read_csv(PAPER_VALUES, dtype=str)
    paired = paper.merge(results, on=columns, validate="one_to_one")
    if len(paired) != len(paper) or len(paired) != len(results):
        raise ValueError("Generated results and paper values cover different runs")

    for paper_col, measured in (("paper_delta", "delta_mean"), ("paper_uncertainty", "delta_std")):
        paired[f"{measured}_matches"] = [
            round(value, len(reference.split(".")[1])) == float(reference)
            for value, reference in zip(paired[measured], paired[paper_col])
        ]
    paired.to_csv(destination, index=False)
    return int((paired["delta_mean_matches"] & paired["delta_std_matches"]).sum())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--answers-dir", type=Path, default=REPO_ROOT / "portaloutputs")
    parser.add_argument("--output-dir", type=Path, default=REPO_ROOT / "build/paper/accuracy")
    args = parser.parse_args()
    try:
        manifest = json.loads(FIGURES.read_bytes())
        results = run_accuracy(manifest, args.answers_dir, args.output_dir)
        results.to_csv(args.output_dir / "results.csv", index=False)
        write_table_rows(results, args.output_dir / "table_rows.tex")
        matches = compare_table(results, args.output_dir / "paper_comparison.csv")
    except (OSError, ValueError) as exc:
        parser.exit(1, f"{exc}\n")
    print(f"{matches}/{len(results)} mean and uncertainty pairs match the historical table.")


if __name__ == "__main__":
    main()
