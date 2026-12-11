"""No fabricated metrics: every number in results.json's model summaries must recompute from the stored predictions."""
import json, pathlib, sys
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent

def macro_f1(y, p, k):
    f = []
    for c in range(k):
        tp = int(((p == c) & (y == c)).sum()); fp = int(((p == c) & (y != c)).sum()); fn = int(((p != c) & (y == c)).sum())
        f.append(0.0 if tp == 0 else 2 * tp / (2 * tp + fp + fn))
    return float(np.mean(f))

def ece(conf, ok, bins=10):
    edges = np.linspace(0, 1, bins + 1); idx = np.clip(np.digitize(conf, edges) - 1, 0, bins - 1)
    return float(sum((idx == b).mean() * abs(conf[idx == b].mean() - ok[idx == b].mean()) for b in range(bins) if (idx == b).any()))

def main():
    r = json.loads((ROOT / "site/data/results.json").read_text()); c = r["complaints"]; k = len(r["meta"]["classes"])
    y = np.array(c["label"]); n = len(y); problems = []
    for key in ("id", "day", "text"):
        if len(c[key]) != n: problems.append(f"{key} has {len(c[key])} rows, expected {n}")
    if any(b < a for a, b in zip(c["day"], c["day"][1:])): problems.append("complaints are not in date order")
    for mid, m in r["models"].items():
        if m["status"] != "measured":
            extra = set(m) - {"name", "status"}
            if extra: problems.append(f"{mid} is not run but carries {sorted(extra)}")
            continue
        col = c["models"][mid]; p = np.array(col["pred"]); conf = np.array(col["conf"])
        if not (len(p) == len(conf) == n): problems.append(f"{mid}: column lengths differ"); continue
        if conf.min() < 0 or conf.max() > 1 or p.min() < 0 or p.max() >= k: problems.append(f"{mid}: value out of range")
        ok = (p == y).astype(float)
        for name, got, want in (("accuracy", m["accuracy"], ok.mean()), ("macro_f1", m["macro_f1"], macro_f1(y, p, k)), ("ece_cal", m["ece_cal"], ece(conf, ok))):
            if abs(got - want) > 5e-4: problems.append(f"{mid}.{name}: stored {got}, recomputed {want:.4f}")
        if sum(b["n"] for b in m["reliability_cal"]) != n: problems.append(f"{mid}: reliability bins do not cover all {n} complaints")
    print("results.json recompute:", "FAIL" if problems else "PASS", *problems, sep="\n  " if problems else " ")
    sys.exit(1 if problems else 0)

if __name__ == "__main__":
    main()
