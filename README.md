

### Dual-Space Plots:

**Purpose:**
Visualizes before→after regression shifts in slope–intercept space for DLT-Core and DLT-Full metrics across models.

**Expected arguments:**

| Argument          | Type  | Description                                                                                                                                                                               |
| ----------------- | ----- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `--dir_path`      | `str` | Directory containing per-model regression CSVs (e.g., `quoref_llama_entropy_complexity.csv`). Each must include `target_metric`, `metric`, `condition`, `slope`, and `intercept` columns. |
| `--output_path`   | `str` | Path to save the output PDF (default: `slope_shift_dlt.pdf`).                                                                                                                             |
| `--target_metric` | `str` | Regression target to visualize (`entropy` or `surprisal`).                                                                                                                                |

**Example:**

```bash
python -m utils.combined_slope_v_intercept \
  --dir_path results/ \
  --target_metric "surprisal" \
  --output_path slope_shift_dlt.pdf
```
