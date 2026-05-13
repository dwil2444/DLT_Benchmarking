

### Dual-Space Plots:

**Purpose:**
Visualizes before→after regression shifts in slope–intercept space for DLT-Core and DLT-Full metrics across models.

**Expected arguments:**

| Argument          | Type  | Description                                                                                                                                                                               |
| ----------------- | ----- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `--dir_path`      | `str` | Directory  containing all the csv from the output of each per-model call on `utils.compute_dlt_slopes`. The expected file name format is: `$(DATASET_NAME)_$(MODEL_ID)_slopes.csv` |
| `--output_path`   | `str` | Path to save the output PDF (default: `dual_space_base_instruct.pdf`). |

**Example:**

```bash
python -m utils.combined_slope_v_intercept \
  --dir_path results/ \
  --target_metric "surprisal" \
  --output_path slope_shift_dlt.pdf
```

### Hierarchical Length-Control LRT Analysis and Plots:

**Purpose:**
Runs a LRT test to measure whether LACE-Core or LACE-Full explains model correctness beyond question length, then plots the aggregated coefficients and likelihood-ratio statistics.

#### `evaluations.hierarchical_length_control`

This script is the per-model/per-dataset analysis step. It loads a model answer JSON or JSONL file, computes a feature dataframe, and fits two logistic regressions:

```text
baseline: correctness ~ length
full:     correctness ~ length + lace_metric
```

`lace_metric` must be either `lace_core` or `lace_full`. The likelihood-ratio statistic is computed as:


**Example:**

```bash
python -m evaluations.hierarchical_length_control \
  --input_path outputs/allenai/olmo3_7b/allenai_instruct_quoref_answers.json \
  --model_name "allenai/OLMo-3-7B-Instruct" \
  --df_output_path outputs/allenai/olmo3_7b/df_full.csv \
  --lace_metric "lace_full" \
  --is_freeform True
```
###### N.B. is_numeric is only for MWP style datsets like GSM8K  


After running this once for each model, dataset, and LACE metric, copy the printed values into the summary CSVs used by the plotting scripts.  


#### `utils.coef_plots`

This script plots the aggregated LACE coefficients and significance labels. It reads `coefficient_data.csv`, which is expected to have this shape:

```csv
Model,Dataset,Metric,Coefficient,Significant
OLMo3-7B,Quoref,Full,-0.1545,True
```

It writes two files to `--output_dir`:

```text
coefficient_plot.pdf
significance_heatmap.pdf
```

**Example:**

```bash
python -m utils.coef_plots \
  --csv_path coefficient_data.csv \
  --output_dir outputs
```

#### `utils.lrt_plot`

This script plots the aggregated likelihood-ratio statistics. It reads `lr_statistics_data.csv`, which is expected to have one row per model and one column per dataset/metric pair:

```csv
Model,GPQA_Core,GPQA_Full,MMLU_Core,MMLU_Full,GSM8K_Core,GSM8K_Full,Quoref_Core,Quoref_Full
OLMo3-7B,45.9,16.5,14.28,99.71,0.28,0.0,10.707167,28.718394
```

The plot includes a reference line at LR `3.84`, the approximate chi-square threshold for `p = 0.05` with one added degree of freedom.

**Example:**

```bash
python -m utils.lrt_plot \
  --csv_path lr_statistics_data.csv \
  --output_name lrt_plot.pdf
```

**Workflow summary:**

```text
model answer JSON
  -> evaluations.hierarchical_length_control
  -> stdout/logs with coefficient, p-value, and LR statistic
  -> manually aggregated coefficient_data.csv and lr_statistics_data.csv
  -> utils.coef_plots and utils.lrt_plot
  -> final PDF plots
```
