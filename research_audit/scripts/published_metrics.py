"""Read numerical holdout values from the author release without executing training code."""
import ast
from inventory import ROOT, write_csv

path = next((ROOT / "original_code/extracted").rglob("accuracy_barchart.py"))
tree = ast.parse(path.read_text())
names = {"models", "synth_res", "real_res", "res"}
values = {}
for item in tree.body:
    if isinstance(item, ast.Assign) and isinstance(item.targets[0], ast.Name):
        name = item.targets[0].id
        if name in names:
            values[name] = ast.literal_eval(item.value)
records = []
for domain, key in [("synthetic", "synth_res"), ("real", "real_res"), ("transfer", "res")]:
    for pattern, scores in zip(("line", "infill"), values[key]):
        for name, score in zip(values["models"], scores):
            records.append(dict(plot_model=name, training_regime=domain, pattern=pattern,
                                archived_accuracy_percent=score,
                                figure_2_failed_training=(name, domain, pattern) == ("vgg19", "transfer", "infill")))
write_csv(ROOT / "manifests/published_code_holdout_values.csv", records[0].keys(), records)
print(f"Read {len(records)} accuracy constants from {path.name}")
