"""Independent check of the slider's numbers.

The page's math (site/stats.js: sort + binary search) is run in Node on the shipped predictions, and compared with a
separate recomputation here (a plain boolean mask, no sorting) at several thresholds. Then it plants a flaw, flips one
stored prediction in a copy that only Python sees, and shows the check fails. A check that cannot fail proves nothing.
"""
import json, pathlib, subprocess, sys, copy
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent
THRESHOLDS = [0.70, 0.75, 0.82, 0.90, 0.95, 0.5, 0.0, 0.99, 1.5]  # 1.5: above every confidence, so nothing is auto-routed

def python_numbers(label, pred, conf, t):
    label, pred, conf = map(np.asarray, (label, pred, conf))
    mask = conf >= t; n = len(conf)
    auto, right = int(mask.sum()), int((pred[mask] == label[mask]).sum())
    total_right = int((pred == label).sum())
    return [t, auto, right, n - auto, auto / n, (right / auto if auto else None), total_right - right, (n - auto) - (total_right - right), auto - right]

def node_numbers(r):
    payload = {"label": r["complaints"]["label"], "thresholds": THRESHOLDS,
               "models": {k: v for k, v in r["complaints"]["models"].items()}}
    out = subprocess.run(["node", str(ROOT / "pipeline/stats_probe.js")], input=json.dumps(payload), capture_output=True, text=True, check=True)
    return json.loads(out.stdout)

def mismatches(r, nodes):
    bad = []
    for mid, m in r["complaints"]["models"].items():
        for row in nodes[mid]:
            want = python_numbers(r["complaints"]["label"], m["pred"], m["conf"], row[0])
            # integers must match exactly; coverage and accuracy to 1e-12
            same = row[:4] == want[:4] and row[6:] == want[6:] and abs(row[4] - want[4]) < 1e-12 and (row[5] is None) == (want[5] is None) and (row[5] is None or abs(row[5] - want[5]) < 1e-12)
            if not same: bad.append((mid, row, want))
    return bad

def invariants(r):
    n = len(r["complaints"]["label"]); problems = []
    for mid, m in r["complaints"]["models"].items():
        prev = None
        for t in np.arange(0, 1.0001, 0.01):
            auto = python_numbers(r["complaints"]["label"], m["pred"], m["conf"], float(t))[1]
            if prev is not None and auto > prev: problems.append((mid, "coverage rose", float(t)))
            prev = auto
        if python_numbers(r["complaints"]["label"], m["pred"], m["conf"], 0.0)[1] != n: problems.append((mid, "t=0 is not everything"))
    return problems

def main():
    r = json.loads((ROOT / "site/data/results.json").read_text())
    nodes = node_numbers(r)
    bad = mismatches(r, nodes)
    inv = invariants(r)
    print(f"page math vs independent recompute: {sum(len(v) for v in nodes.values())} (model, threshold) pairs, {len(bad)} mismatches")
    print(f"invariants (coverage never rises with t; t=0 routes everything): {len(inv)} problems")
    # planted flaw: flip one stored prediction in the Python copy only; the check must now disagree with the page.
    planted = copy.deepcopy(r); m = planted["complaints"]["models"]["tfidf-lr"]
    i = next(k for k, c in enumerate(m["conf"]) if c >= 0.95)
    m["pred"][i] = (m["pred"][i] + 1) % len(r["meta"]["classes"])
    caught = len(mismatches(planted, nodes)) > 0
    print("planted flaw (one flipped prediction at confidence >= 0.95) caught:", caught)
    ok = not bad and not inv and caught
    print("PASS" if ok else "FAIL"); sys.exit(0 if ok else 1)

if __name__ == "__main__":
    main()
