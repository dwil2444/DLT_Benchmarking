from dlt.complexity import compute_dlt_complexity_normalized

text = "I have a friend named Jordan and they are nice."

complexity_dict = compute_dlt_complexity_normalized(text)

print(complexity_dict)

dlt_dict = {}

dlt_core_val = dlt_dict["total"]
dlt_full_val = dlt_dict["total"] + dlt_dict["discourse"]
dlt_storage_val = dlt_dict["normalized_storage"]
dlt_integration_val = dlt_dict["normalized_integration"]
dlt_discourse_val = dlt_dict["discourse"]