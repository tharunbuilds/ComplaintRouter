"""The drift numbers recompute: a hand-worked case, then the stored summary against a second formula.

drift.py reweights rows. This adds up per-class rates instead, so a slip in one is not repeated in the other.
"""
import copy, json, pathlib, sys
import numpy as np
from drift import summarize

ROOT = pathlib.Path(__file__).resolve().parent.parent
close = lambda a, b: abs(a - b) <= 6e-5  # stored to 4 decimals

def by_class(label, pred, conf, mix, t, k):
    label, pred, conf = map(np.asarray, (label, pred, conf))
    mix = np.bincount(label, minlength=k) / len(label) if mix is None else np.asarray(mix, float)
    mix = mix / mix.sum()
    cell = np.zeros((k, k)); cov = right_auto = ece = 0.0
    bins = [[0.0, 0.0, 0.0] for _ in range(10)]  # weight, confidence, correct
    edges = np.linspace(0, 1, 11)
    for c in range(k):
        rows = np.flatnonzero(label == c)
        for i in rows:
            w = mix[c] / len(rows)
            cell[c, pred[i]] += w
            if conf[i] >= t:
                cov += w
                right_auto += w * (pred[i] == c)
            b = bins[min(9, max(0, int(np.searchsorted(edges, conf[i], side="right")) - 1))]
            b[0] += w; b[1] += w * conf[i]; b[2] += w * (pred[i] == c)
    tp = np.diag(cell); both = cell.sum(0) + cell.sum(1)
    return {"accuracy": tp.sum(), "macro_f1": np.mean([2 * tp[c] / both[c] if tp[c] else 0.0 for c in range(k)]),
            "ece": sum(abs(b[1] - b[2]) for b in bins), "coverage": cov, "accuracy_auto": right_auto / cov if cov else None,
            "recall": [tp[c] / cell[c].sum() if cell[c].sum() else None for c in range(k)]}

def differences(got, want, where):
    bad = []
    for key, w in want.items():
        pairs = zip(got[key], w) if key == "recall" else [(got[key], w)]
        if any((g is None) != (x is None) or (g is not None and not close(g, x)) for g, x in pairs):
            bad.append(f"{where}.{key}: stored {got[key]}, recomputed {w}")
    return bad

def problems_of(d, columns, results):
    bad, k, t = [], len(d["classes"]), d["threshold"]
    then_y, now_y = results["complaints"]["label"], columns["label"]
    if len(now_y) != d["n"]: bad.append(f"n: stored {d['n']}, predictions {len(now_y)}")
    mix = np.bincount(then_y, minlength=k) / len(then_y)
    for name, y in (("mix_then", then_y), ("mix_now", now_y)):
        if not np.allclose(d[name], np.bincount(y, minlength=k) / len(y), atol=1e-6): bad.append(f"{name} differs from the labels")
    for mid, m in d["models"].items():
        old, new = results["complaints"]["models"][mid], columns["models"][mid]
        for name, args in (("then", (then_y, old["pred"], old["conf"], None)), ("now", (now_y, new["pred"], new["conf"], mix)),
                           ("now_unweighted", (now_y, new["pred"], new["conf"], None))):
            bad += differences(m[name], by_class(*args, t, k), f"{mid}.{name}")
        for name, y, col in (("then", then_y, old), ("now", now_y, new)):  # with credit reporting, queue 0, taken out
            keep = [i for i, c in enumerate(y) if c != 0]
            want = by_class(*([v[i] for i in keep] for v in (y, col["pred"], col["conf"])), [0.0, *mix[1:]], t, k)
            got = m["no_credit_reporting"][name]
            bad += differences(got, {key: want[key] for key in got}, f"{mid}.no_credit_reporting.{name}")
    return bad

def hand_case():
    """Four rows worked out on paper: raw, then reweighted to half and half."""
    args = ([0, 0, 0, 1], [0, 0, 1, 1], [0.9, 0.5, 0.9, 0.9], 2)
    raw = {"accuracy": 0.75, "macro_f1": 0.7333, "ece": 0.3, "coverage": 0.75, "accuracy_auto": 0.6667, "recall": [0.6667, 1.0]}
    even = {"accuracy": 0.8333, "macro_f1": 0.8286, "ece": 0.1667, "coverage": 0.8333, "accuracy_auto": 0.8, "recall": [0.6667, 1.0]}
    bad = differences(summarize(*args), raw, "hand raw") + differences(summarize(*args, mix=[0.5, 0.5]), even, "hand reweighted")
    at_cut = summarize([0, 1], [0, 1], [0.8, 0.7999], 2)  # exactly on the threshold is auto-routed
    if at_cut["coverage"] != 0.5: bad.append(f"hand cut: coverage {at_cut['coverage']}, want 0.5")
    if summarize([0], [0], [0.5], 2)["accuracy_auto"] is not None: bad.append("hand empty: accuracy with nothing routed")
    return bad

def main():
    load = lambda p: json.loads((ROOT / p).read_text())
    d, columns, results = load("site/data/drift.json"), load("results/drift_columns.json"), load("site/data/results.json")
    bad = hand_case() + problems_of(d, columns, results)
    # the stored numbers must also be what summarize() gives today, so a change to it cannot go unnoticed
    for mid, col in columns["models"].items():
        bad += differences(d["models"][mid]["now"], summarize(columns["label"], col["pred"], col["conf"], len(d["classes"]), d["mix_then"], d["threshold"]), f"{mid}.now via summarize")
    lie = copy.deepcopy(d); lie["models"]["tfidf-lr"]["now"]["coverage"] += 0.02
    caught = bool(problems_of(lie, columns, results))
    print("drift numbers recompute:", "FAIL" if bad else "PASS", *bad, sep="\n  " if bad else " ")
    print("planted lie (coverage +0.02) caught:", caught)
    sys.exit(1 if bad or not caught else 0)

if __name__ == "__main__":
    main()
