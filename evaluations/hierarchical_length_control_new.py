#!/usr/bin/env python3
import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import pandas as pd
import statsmodels.formula.api as smf
from fire import Fire
from scipy.stats import chi2
from statsmodels.tools.sm_exceptions import PerfectSeparationError
from tqdm import tqdm
import os
import csv

from complexity_metrics.tokenizer_length import compute_tokenizer_length
from dlt.complexity import compute_dlt_complexity_normalized
from utils.logger import CustomLogger

logger = CustomLogger(__name__)


def lace_core(text: str, lang: str = "en") -> float:
    return compute_dlt_complexity_normalized(text, full=False, lang=lang)["total"]


def lace_full(text: str, lang: str = "en") -> float:
    return compute_dlt_complexity_normalized(text, full=True, lang=lang)["total"]


def safe_compute(func, text: str, key: str, default: float = 0.0) -> float:
    try:
        return float(func(text))
    except Exception as e:
        logger.error(f"{key} failed on: {text[:80]}... ({e})")
        return default


def load_records(path: Union[str, Path]) -> List[Dict[str, Any]]:
    path = Path(path)
    with path.open("r", encoding="utf-8") as f:
        first = f.read(1)
        f.seek(0)
        if first == "[":
            data = json.load(f)
        else:
            data = [json.loads(line) for line in f if line.strip()]
    if not isinstance(data, list):
        raise ValueError("Input must be a JSON array or JSONL with one JSON object per line.")
    return data


def normalize_text(text: str) -> str:
    return " ".join(str(text).strip().split()).lower()


def extract_number(x: Any) -> Optional[float]:
    match = re.search(r"-?\d+\.?\d*", str(x))
    return float(match.group()) if match else None


def get_gold_answer_values(gold_answer: Any) -> List[Any]:
    if isinstance(gold_answer, dict):
        spans = gold_answer.get("spans")
        if isinstance(spans, list) and spans:
            return spans

        number = gold_answer.get("number")
        if number not in (None, ""):
            return [number]

        date = gold_answer.get("date")
        if isinstance(date, dict):
            date_parts = [
                str(value)
                for value in date.values()
                if value not in (None, "")
            ]
            if date_parts:
                return [" ".join(date_parts)]

        return []

    if isinstance(gold_answer, list):
        return gold_answer

    return [gold_answer]


def is_gold_answer_numeric(gold_answer: Any) -> bool:
    if isinstance(gold_answer, dict):
        answer_types = gold_answer.get("types")
        if isinstance(answer_types, list):
            normalized_types = {
                normalize_text(answer_type) for answer_type in answer_types
            }
            if "number" in normalized_types:
                return True
            if normalized_types:
                return False

        if gold_answer.get("number") not in (None, ""):
            return True

    values = get_gold_answer_values(gold_answer)
    return bool(values) and all(extract_number(value) is not None for value in values)


def tokenize(text: str) -> List[str]:
    return normalize_text(text).split()


def f1_score(pred: str, gold: str) -> float:
    pred_tokens = tokenize(pred)
    gold_tokens = tokenize(gold)

    if not pred_tokens or not gold_tokens:
        return 0.0

    pred_counts: Dict[str, int] = {}
    gold_counts: Dict[str, int] = {}

    for tok in pred_tokens:
        pred_counts[tok] = pred_counts.get(tok, 0) + 1
    for tok in gold_tokens:
        gold_counts[tok] = gold_counts.get(tok, 0) + 1

    overlap = 0
    for tok, count in pred_counts.items():
        if tok in gold_counts:
            overlap += min(count, gold_counts[tok])

    if overlap == 0:
        return 0.0

    precision = overlap / len(pred_tokens)
    recall = overlap / len(gold_tokens)
    return 2 * precision * recall / (precision + recall)


def is_correct_numeric(model_response: Any, gold_values: List[Any]) -> int:
    pred = extract_number(model_response)
    if pred is None:
        return 0

    for g in gold_values:
        gold_val = extract_number(g)
        if gold_val is not None and pred == gold_val:
            return 1
    return 0


def is_correct_freeform(
    model_response: Any,
    gold_values: List[Any],
    freeform_f1_threshold: float = 0.5,
) -> int:
    best_f1 = max(
        f1_score(str(model_response), str(g)) for g in gold_values
    ) if gold_values else 0.0
    return int(best_f1 >= freeform_f1_threshold)


def is_correct(
    model_response: Any,
    gold_answer: Any,
    is_numeric: bool = False,
    is_freeform: bool = False,
    freeform_f1_threshold: float = 0.5,
) -> int:
    if model_response is None:
        return 0

    gold_values = get_gold_answer_values(gold_answer)

    if is_numeric and is_freeform:
        if is_gold_answer_numeric(gold_answer):
            return is_correct_numeric(model_response, gold_values)
        return is_correct_freeform(
            model_response,
            gold_values,
            freeform_f1_threshold=freeform_f1_threshold,
        )

    if is_numeric:
        return is_correct_numeric(model_response, gold_values)

    if is_freeform:
        return is_correct_freeform(
            model_response,
            gold_values,
            freeform_f1_threshold=freeform_f1_threshold,
        )

    model_norm = normalize_text(model_response)
    return int(any(model_norm == normalize_text(gold) for gold in gold_values))


def compute_length(text: str, model_name: Optional[str] = None) -> float:
    if model_name:
        return float(compute_tokenizer_length(text, model_name))
    return float(len(text.split()))


def build_dataframe(
    input_path: str,
    model_name: Optional[str] = None,
    lang: str = "en",
    is_numeric: bool = False,
    is_freeform: bool = False,
    freeform_f1_threshold: float = 0.5,
) -> pd.DataFrame:
    records = load_records(input_path)
    rows = []

    if model_name:
        logger.info(f"Using tokenizer-based length with tokenizer: {model_name}")
    else:
        logger.info("No model_name provided; falling back to whitespace token count.")

    for rec in tqdm(records, desc="Computing features"):
        question = str(rec.get("question", ""))
        row = {
            "id": rec.get("id"),
            "question": question,
            "gold_answer": rec.get("gold_answer"),
            "model_response": rec.get("model_response"),
            "correctness": is_correct(
                rec.get("model_response"),
                rec.get("gold_answer"),
                is_numeric=is_numeric,
                is_freeform=is_freeform,
                freeform_f1_threshold=freeform_f1_threshold,
            ),
            "length": safe_compute(
                lambda text: compute_length(text, model_name),
                question,
                "length",
            ),
            "lace_core": safe_compute(
                lambda text: lace_core(text, lang=lang),
                question,
                "lace_core",
            ),
            "lace_full": safe_compute(
                lambda text: lace_full(text, lang=lang),
                question,
                "lace_full",
            ),
        }
        rows.append(row)

    return pd.DataFrame(rows)


def _validate_regression_inputs(df: pd.DataFrame, lace_metric: str) -> None:
    if df.empty:
        raise ValueError("No rows were loaded from the input file.")

    if df["correctness"].nunique(dropna=True) < 2:
        raise ValueError("Correctness is constant; logistic regression cannot be fit.")

    if df["length"].nunique(dropna=True) < 2:
        raise ValueError("Length is constant; logistic regression cannot be fit.")

    valid_lace_metrics = {"lace_core", "lace_full"}
    if lace_metric not in valid_lace_metrics:
        raise ValueError(f"lace_metric must be one of {sorted(valid_lace_metrics)}")

    if df[lace_metric].nunique(dropna=True) < 2:
        raise ValueError(f"{lace_metric} is constant; logistic regression cannot be fit.")


def _fit_logit(formula: str, df: pd.DataFrame, model_label: str):
    try:
        return smf.logit(formula, data=df).fit(disp=False)
    except PerfectSeparationError as e:
        raise ValueError(
            f"{model_label} could not be fit because the data exhibits perfect separation."
        ) from e
    except Exception as e:
        raise ValueError(f"{model_label} could not be fit: {e}") from e


def _build_summary_df(model) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "coefficient": model.params,
            "p_value": model.pvalues,
        }
    )


def fit_hierarchical_length_control(
    input_path: str,
    df_output_dir: str,
    lr_stats_dir:str,
    model_id: str,
    dataset:str,
    model_name: Optional[str] = None,
    lang: str = "en",
    df_output_path: Optional[str] = None,
    lace_metric: str = "lace_full",
    is_numeric: bool = False,
    is_freeform: bool = False,
    freeform_f1_threshold: float = 0.5,
):
    df = build_dataframe(
        input_path=input_path,
        model_name=model_name,
        lang=lang,
        is_numeric=is_numeric,
        is_freeform=is_freeform,
        freeform_f1_threshold=freeform_f1_threshold,
    )
    _validate_regression_inputs(df, lace_metric)

    if not os.path.isdir(df_output_dir): #create the directory if it doesn't exist yet
        os.mkdir(df_output_dir)

    df_output_path = df_output_dir + "/" + "_".join([model_id, lace_metric, dataset, "df.csv"])

    Path(df_output_path).parent.mkdir(parents=True, exist_ok=True)
    
    df.to_csv(df_output_path, index=False)
    logger.info(f"Saved feature dataframe to {df_output_path}")

    logger.info(f"Loaded {len(df)} records for hierarchical regression.")

    baseline_formula = "correctness ~ length"
    full_formula = f"correctness ~ length + {lace_metric}"

    logger.info(f"Fitting baseline logistic regression: {baseline_formula}")
    baseline_model = _fit_logit(baseline_formula, df, "Baseline model")

    logger.info(f"Fitting full logistic regression: {full_formula}")
    full_model = _fit_logit(full_formula, df, "Full model")

    baseline_summary_df = _build_summary_df(baseline_model)
    full_summary_df = _build_summary_df(full_model)

    
    full_summary_dict = pd.DataFrame.to_dict(full_summary_df)
    row_1 = ["Model", "Dataset", "Metric", "Coefficient", "Significant"]
    
    if lace_metric == "lace_full":
        metric = "Full"
    elif lace_metric == "lace_core":
        metric = "Core"
    else:
        raise ValueError(f"Invalid LACE metric name: {lace_metric}")

    
    coef = full_summary_dict["coefficient"][lace_metric]
    significant = full_summary_dict["p_value"][lace_metric] < 0.05

    row_2 = [model_id, dataset, metric, coef, significant]

    coef_csv_path = df_output_path.replace("df.csv", "coefficient_data.csv")

    with open(coef_csv_path, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerows([row_1, row_2])
    
    
    lr_stat = -2.0 * (baseline_model.llf - full_model.llf)
    df_diff = int(full_model.df_model - baseline_model.df_model)
    if df_diff <= 0:
        raise ValueError(
            "Full model does not add any degrees of freedom beyond the baseline model."
        )
    p_value = float(chi2.sf(lr_stat, df_diff))

    with open(lr_stats_dir + f"/{model_id}_{dataset}_{metric}.json", 'w') as lr_stat_outfile:
        lr_str = json.dumps({"model": model_id, "dataset": dataset, "lace_metric": metric, "lr_stat": lr_stat})
        lr_stat_outfile.write(lr_str)

    logger.info("\n=== Baseline Logistic Regression Results ===")
    logger.info(baseline_summary_df.to_string())

    logger.info("\n=== Full Logistic Regression Results ===")
    logger.info(full_summary_df.to_string())

    logger.info("\n=== Likelihood Ratio Test ===")
    logger.info(
        "baseline_vs_full: "
        f"lr_stat={lr_stat:.6f}, "
        f"df_diff={df_diff}, "
        f"p_value={p_value:.6g}"
    )

    return {
        "baseline_model": {
            "formula": baseline_formula,
            "coefficients": baseline_model.params.to_dict(),
            "p_values": baseline_model.pvalues.to_dict(),
            "llf": float(baseline_model.llf),
            "df_model": float(baseline_model.df_model),
            "n_obs": int(baseline_model.nobs),
        },
        "full_model": {
            "formula": full_formula,
            "coefficients": full_model.params.to_dict(),
            "p_values": full_model.pvalues.to_dict(),
            "llf": float(full_model.llf),
            "df_model": float(full_model.df_model),
            "n_obs": int(full_model.nobs),
        },
        "likelihood_ratio_test": {
            "lr_stat": float(lr_stat),
            "df_diff": df_diff,
            "p_value": p_value,
        },
    }


if __name__ == "__main__":
    Fire(fit_hierarchical_length_control)
