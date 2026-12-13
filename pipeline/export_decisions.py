"""Write train, calibration and test complaints in the decision-model format (state, questions, expected).

    python3 pipeline/export_decisions.py

Output: data/processed/decisions/{train,calib,test}.jsonl. The test file is the same 8,000 complaints the page scores.
"""
import json, pathlib, sys
import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from train import CLASSES  # noqa: E402
from queues import DESCRIBE  # noqa: E402
from predict_laya import Q  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parent.parent
OUT = ROOT / "data/processed/decisions"

def main():
    assert list(DESCRIBE) == CLASSES
    d = pd.read_parquet(ROOT / "data/processed/corpus.parquet")
    shipped = json.loads((ROOT / "site/data/results.json").read_text())["complaints"]
    by_id = d.set_index(d.complaint_id.astype(str))
    parts = {"train": d[d.split == "train"], "calib": d[d.split == "calib"], "test": by_id.loc[shipped["id"]]}
    assert (parts["test"].split == "test").all()
    assert parts["test"].label.tolist() == [CLASSES[i] for i in shipped["label"]]
    OUT.mkdir(parents=True, exist_ok=True)
    for name, part in parts.items():
        rows = [{"state": t[:4000], "questions": Q, "expected": {"product": y}} for t, y in zip(part.text, part.label)]
        f = OUT / f"{name}.jsonl"
        f.write_text("".join(json.dumps(r) + "\n" for r in rows))
        back = [json.loads(x) for x in f.read_text().split("\n") if x]
        assert back == rows and len(back) == len(part)
        print(name, len(rows), part.date.min().date(), part.date.max().date(), f"{f.stat().st_size / 1e6:.0f} MB")
    seen = set(parts["train"].text.str[:4000])
    for name in ("calib", "test"):
        print(f"{name} texts also in train:", int(parts[name].text.str[:4000].isin(seen).sum()))

if __name__ == "__main__":
    main()
