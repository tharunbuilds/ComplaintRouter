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

def problems_of(r):
    c = r["complaints"]; k = len(r["meta"]["classes"])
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
            # stored to 4 decimals, so rounding alone is at most 5e-5
            if abs(got - want) > 6e-5: problems.append(f"{mid}.{name}: stored {got}, recomputed {want:.4f}")
        if sum(b["n"] for b in m["reliability_cal"]) != n: problems.append(f"{mid}: reliability bins do not cover all {n} complaints")
    return problems

def tampered(r):
    """Copies of the results with one planted lie each. The check must flag every one."""
    import copy
    out = {}
    a = copy.deepcopy(r); a["models"]["tfidf-lr"]["accuracy"] = round(a["models"]["tfidf-lr"]["accuracy"] + 0.02, 4); out["fabricated accuracy"] = a
    b = copy.deepcopy(r); b["models"]["tfidf-lr"]["macro_f1"] = 0.99; out["fabricated macro F1"] = b
    d = copy.deepcopy(r); d["models"]["tfidf-lr"]["ece_cal"] = 0.0; out["fabricated calibration error"] = d
    e = copy.deepcopy(r); e["models"]["openai"]["accuracy"] = 0.9; out["numbers on a model that was not run"] = e
    f = copy.deepcopy(r); f["complaints"]["day"][0], f["complaints"]["day"][-1] = f["complaints"]["day"][-1], f["complaints"]["day"][0]; out["out of date order"] = f
    g = copy.deepcopy(r); g["models"]["tfidf-lr"]["reliability_cal"][0]["n"] += 1; out["reliability bins miss complaints"] = g
    h = copy.deepcopy(r); hc = h["complaints"]; i = next(i for i, (p, y) in enumerate(zip(hc["models"]["tfidf-lr"]["pred"], hc["label"])) if p == y)
    hc["models"]["tfidf-lr"]["pred"][i] = (hc["label"][i] + 1) % len(r["meta"]["classes"]); out["one prediction changed after the metrics"] = h
    return out

def main():
    r = json.loads((ROOT / "site/data/results.json").read_text())
    problems = problems_of(r)
    print("results.json recompute:", "FAIL" if problems else "PASS", *problems, sep="\n  " if problems else " ")
    missed = [name for name, t in tampered(r).items() if not problems_of(t)]
    print("planted lies caught:", 7 - len(missed), "of 7", ("; missed: " + ", ".join(missed)) if missed else "")
    sys.exit(1 if problems or missed else 0)

if __name__ == "__main__":
    main()
