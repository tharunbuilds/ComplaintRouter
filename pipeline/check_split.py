"""The held-out claim: train < calibration < test in time, and no complaint is in two splits."""
import pathlib, sys, pandas as pd

ROOT = pathlib.Path(__file__).resolve().parent.parent

def main():
    d = pd.read_parquet(ROOT / "data/processed/corpus.parquet"); problems = []
    s = {k: d[d.split == k] for k in ("train", "calib", "test")}
    if not (s["train"].date.max() <= s["calib"].date.min() and s["calib"].date.max() <= s["test"].date.min()): problems.append("splits overlap in time")
    if d.complaint_id.duplicated().any(): problems.append("a complaint appears twice")
    if min(len(x) for x in s.values()) == 0: problems.append("an empty split")
    if d.label.isna().any() or "Other" not in set(d.label): problems.append("labels missing or no catch-all class")
    print("split check:", "FAIL " + "; ".join(problems) if problems else "PASS", {k: len(v) for k, v in s.items()})
    sys.exit(1 if problems else 0)

if __name__ == "__main__":
    main()
