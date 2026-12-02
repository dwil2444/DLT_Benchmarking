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
| [`legacy/`](legacy) | Historical experiment files and archived features for the standalone regression refit |

New experiment runs write to `outputs/`. To run an older analysis target on archived experiment files, pass `EXPERIMENT_INPUT_DIR=legacy/outputs` to Make. The saved simplification scores for `benchmark_plots_only` are in `reproduction/features/`, and the GSM8K slope CSVs for `dual_space_plots_base_vs_instruct` are under `reproduction/reference/`. Pass the corresponding directory as `EXPERIMENT_INPUT_DIR`.

## Data and saved model outputs

The simplification experiments use ASSET, the syntactic subset of ASSET-Ann, and WikiAuto. The QA experiments cover CoLA, Quoref, SuperGPQA, MMLU, DROP, ScienceQA, and GSM8K.

The complete paper workflow uses **24 saved answer JSONs** from a separate answer bundle. From the repository root, package an existing `chatjson/` directory with the following command. Preserve the paths inside the bundle. The manifests, saved features, and verification inputs for `make paper` are under `reproduction/`. [Figure and answer manifest](reproduction/figure_inputs.json)

```bash
tar -czf chatjson.tar.gz chatjson/
```

`make answer_bundle` extracts the archive and verifies the required files against their SHA-256 checksums. If the answer directory already exists, it verifies it in place. For an archive or destination in another location, pass `ANSWER_ARCHIVE` or `ANSWER_DIR`.

```bash
make answer_bundle ANSWER_ARCHIVE="/path/to/chatjson.tar.gz" ANSWER_DIR="/path/to/answers"
```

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
| `paper-length-plots` | Published likelihood-ratio and coefficient figures for the question-length control |
| `paper-controls` | Likelihood-ratio and coefficient figures for mean dependency length, subordinate clause count, and mean T-unit length |
| `paper-token-lengths` | Model-tokenizer length distributions |
| `paper-surprisal` | Base and instruction-tuned peak-surprisal distributions |
| `paper-slopes` | Surprisal regression fits, scatter panels, and dual-space plots |
| `paper-accuracy` | Seeded hard-vs-random accuracy estimates and comparison with Table 1 |

### Verification

In the verified environment, 32 generated figure panels match the manuscript PDFs when rendered at 65 DPI. The 12 scatter panels are regenerated as vector PDFs with seeded confidence bands. The seed-0 accuracy run is repeatable and matches 37 of the 72 historical Table 1 entries at the printed precision. See `build/paper/accuracy/paper_comparison.csv` for the per-entry comparison.

To compare a plot group with a copy of the manuscript assets, install Poppler and pass its plot directory.

```bash
python -m reproduction.paper_figures length-plots --reference-dir "/path/to/paper/plots"
```

### Refit the length-control regressions

`make paper-lrt` refits the regressions from checksummed per-example features and verifies all 56 entries from the earlier numerical tables. It writes results under `build/paper/length_control/`. The published plots are built by `paper-length-plots` from the historical summaries selected for those figures. [Regression manifest](reproduction/length_control_manifest.csv)

The archived length-control fits use whitespace counts of the question field. The CoLA fits use the 8,551 training examples, and the ScienceQA fits use 2,144 text-only examples. Figure 7's Quoref fits use token F1 ≥ 1.0 for text answers and numeric matching for numeric answers. Figures 8–10 use token F1 ≥ 0.5 for Quoref. The output CSV reports coefficient and likelihood-ratio p-values separately.

The optional JSON rebuild checks the four recovered OLMo feature sets using the original answer files.

```bash
python -m reproduction.length_control --rebuild-from chatjson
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
