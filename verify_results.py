"""Check saved classification metrics against confusion matrix counts."""
import sys
import numpy as np
import pandas as pd

path = sys.argv[1] if len(sys.argv) > 1 else "reference_results/metrics.csv"
df = pd.read_csv(path)
assert len(df) == 192, "Expected 192 records for the full run"
assert not df.duplicated(["seed", "split", "model", "experiment", "policy"]).any()
tn, fp, fn, tp = (df[c].to_numpy() for c in ("tn", "fp", "fn", "tp"))
def ratio(a, b):
    return np.divide(a, b, out=np.zeros(len(a), dtype=float), where=b != 0)
checks = {
    "accuracy": ratio(tp + tn, tp + tn + fp + fn),
    "precision": ratio(tp, tp + fp),
    "recall": ratio(tp, tp + fn),
    "f1": ratio(2 * tp, 2 * tp + fp + fn),
    "fpr": ratio(fp, fp + tn),
}
for metric, expected in checks.items():
    np.testing.assert_allclose(df[metric], expected, rtol=1e-10, atol=1e-10)
print(f"Verified {len(df)} evaluation records across {len(checks)} metrics.")
