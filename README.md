# LACE: Locality-Aware (Syntactic) Complexity Estimation

**Dane Williamson, Caroline Gihlstorf, and Yangfeng Ji** · University of Virginia

[![Paper manuscript PDF](https://img.shields.io/badge/Paper-manuscript-2563eb)](legacy/lace_eacl_27.pdf)
[![Reproduce with make paper](https://img.shields.io/badge/Reproduce-make_paper-0f766e)](#reproduce-the-paper-results)
[![Saved answer bundle setup](https://img.shields.io/badge/Saved_answers-bundle_setup-7c3aed)](#data-and-saved-model-outputs)
[![Python 3.9 setup](https://img.shields.io/badge/Python-3.9-3776AB?logo=python&logoColor=white)](#setup)

This repository contains the implementation of LACE and the workflows for reproducing the paper's experiments. LACE-Core measures the memory load and integration cost of syntactic dependencies. LACE-Full adds the cost of introducing discourse referents. The paper evaluates both metrics on human sentence simplification judgments, their relationship to other complexity measures, and their ability to predict language-model difficulty.

## Setup

Use Python 3.9 and GNU Make. From the repository root, install the CPU analysis dependencies and the English spaCy parser.

```bash
python3.9 -m venv .venv-repro
source .venv-repro/bin/activate
python -m pip install -r reproduction/requirements.txt
```

The QA length analyses use each model's pinned Hugging Face tokenizer. The workflow downloads and caches the tokenizer JSONs. Sign in with a Hugging Face account with access to the gated models, or use a cache that already contains those revisions. [Tokenizer revisions](reproduction/figure_inputs.json)

### Score a sentence

```python
from dlt.complexity import compute_dlt_complexity_normalized

text = "The book that I borrowed from the library was fascinating."
core = compute_dlt_complexity_normalized(text)["total"]
full = compute_dlt_complexity_normalized(text, full=True)["total"]
print({"LACE-Core": core, "LACE-Full": full})
```

## Repository layout

| Path | Contents |
| --- | --- |
| [`dlt/`](dlt) and [`complexity_metrics/`](complexity_metrics) | LACE and baseline complexity metrics |
| [`data/`](data) | Dataset loaders, preprocessing scripts, and prepared inputs |
| [`qa/`](qa), [`batched_qa/`](batched_qa), and [`batched_base_qa/`](batched_base_qa) | Model prompting and answer generation |
| [`evaluations/`](evaluations) and [`utils/`](utils) | Evaluation, statistical analysis, and plotting |
| [`reproduction/`](reproduction) | Experiment manifests, saved analysis inputs, and reference values for `make paper` |
| [`legacy/`](legacy) | Historical experiment files |

New experiment runs write to `outputs/`. To run an older analysis target on archived experiment files, pass `EXPERIMENT_INPUT_DIR=legacy/outputs` to Make. The saved simplification scores for `benchmark_plots_only` are in `reproduction/features/`, and the GSM8K slope CSVs for `dual_space_plots_base_vs_instruct` are under `reproduction/reference/`. Pass the corresponding directory as `EXPERIMENT_INPUT_DIR`.

## Data and saved model outputs

The simplification experiments use ASSET, the syntactic subset of ASSET-Ann, and WikiAuto. The QA experiments cover CoLA, Quoref, SuperGPQA, MMLU, DROP, ScienceQA, and GSM8K.

The repository includes [`chatjson.tar.gz`](chatjson.tar.gz) with the **27 saved answer JSONs** required by the paper workflow. `make answer_bundle` extracts and verifies the files in `chatjson/`. The manifests, saved features, and verification inputs are under `reproduction/`. [Figure and answer manifest](reproduction/figure_inputs.json)

## Reproduce the paper results

Run `make paper` from the repository root. It uses an existing `chatjson/` directory or extracts `chatjson.tar.gz` before running the analysis. If both are missing, Make exits with an error before starting any analysis.

```bash
make paper
```

Use `ANSWER_DIR` for an extracted bundle in another location, or `ANSWER_ARCHIVE` for an archive in another location.

PDFs are written to `build/paper/plots/` using the manuscript's filenames. The accuracy run writes its summaries and comparison to `build/paper/accuracy/`.

| Make target | Experiment |
| --- | --- |
| `paper-simplification` | Human agreement and construct overlap on the simplification corpora |
| `paper-length-plots` | Likelihood-ratio and coefficient figures refit with each model's native tokenizer |
| `paper-controls` | Likelihood-ratio and coefficient figures for mean dependency length, subordinate clause count, and mean T-unit length |
| `paper-token-lengths` | Model-tokenizer length distributions |
| `paper-surprisal` | Base and instruction-tuned peak-surprisal distributions |
| `paper-slopes` | Surprisal regression fits, scatter panels, and dual-space plots |
| `paper-accuracy` | Seeded hard-vs-random accuracy estimates with a model-tokenized length baseline |

### Verification

The four question-length regression figures and Table 1's length baseline use the corrected token counts, so they can differ from the manuscript snapshot. Of the other figure panels, 28 match the manuscript PDFs at 65 DPI and 12 scatter panels are regenerated as vector PDFs with seeded confidence bands. See `build/paper/accuracy/paper_comparison.csv` for the comparison with the historical Table 1 values.

To compare a plot group with a copy of the manuscript assets, install Poppler and pass its plot directory.

```bash
python -m reproduction.paper_figures controls --reference-dir "/path/to/paper/plots"
```

### Refit the length-control regressions

`make paper-lrt` refits all 28 runs from checksummed per-example features. Both the regression controls and Table 1's length baseline count tokens in the question text, excluding special tokens. A missing tokenizer stops the analysis. Regression tables and figure inputs are written under `build/paper/length_control/`. In the manifest, `archived_length_method` describes the saved input tables. New results record their method as `model_tokenizer`. [Regression manifest](reproduction/length_control_manifest.csv)

The CoLA fits use the 8,551 training examples, and the ScienceQA fits use 2,144 text-only examples. The main likelihood-ratio figure uses token F1 ≥ 1.0 for Quoref text answers, and the main coefficient figure uses ≥ 0.5. Both use numeric matching for numeric answers. The appendix plots use the inputs recovered for the historical figures. The output CSV reports coefficient and likelihood-ratio p-values separately.

To verify the 56 historical whitespace-based estimates, use the separate historical mode. Pass `--rebuild-from chatjson` to also rebuild the four recovered OLMo feature sets from their original answers.

```bash
python -m reproduction.length_control --historical
```

## Citation

```bibtex
@misc{williamson_lace,
  title  = {{LACE}: Locality-Aware (Syntactic) Complexity Estimation},
  author = {Williamson, Dane and Gihlstorf, Caroline and Ji, Yangfeng},
  note   = {Manuscript},
  url    = {https://github.com/dwil2444/DLT_Benchmarking}
}
```
