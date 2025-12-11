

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
