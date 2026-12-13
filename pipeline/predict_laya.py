"""OPTIONAL. Score the shipped test complaints with Laya (local, zero-shot, no API key) and write results/laya.json.

    pip install laya
    python3 pipeline/predict_laya.py [--limit 8000]

First run downloads the checkpoint. Confidence is the top class probability Laya reports (answer_confidence).
Laya warns on load that the checkpoint ships an out-of-range temperature (the choice:11+ entry). No rescaling is applied here.
A full run writes results/laya.json for train.py; a --limit run writes results/laya.partial.json, which train.py ignores.
"""
import argparse, json, pathlib, sys, time
import numpy as np, pandas as pd
from sklearn.metrics import f1_score

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from train import CLASSES, ece  # noqa: E402
from queues import DESCRIBE  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parent.parent
Q = {"product": {"type": "choice", "instructions": "Which product queue should this consumer complaint be routed to?", "criteria": DESCRIBE}}

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--limit", type=int, default=8000); args = ap.parse_args()
    from laya import Router
    router = Router(preload=True)
    shipped = json.loads((ROOT / "site/data/results.json").read_text())["complaints"]
    corpus = pd.read_parquet(ROOT / "data/processed/corpus.parquet"); corpus["cid"] = corpus.complaint_id.astype(str); corpus = corpus.set_index("cid")
    ids = shipped["id"][: args.limit]; y = np.array(shipped["label"][: len(ids)])
    pred, conf, lat, top3 = [], [], [], []
    for n, i in enumerate(ids):
        t0 = time.perf_counter(); a = router.predict(corpus.loc[i, "text"][:4000], Q)["answers"]["product"]; lat.append((time.perf_counter() - t0) * 1000)
        pred.append(CLASSES.index(a["choice"])); conf.append(round(float(max(a["probabilities"].values())), 4))
        top3.append([[CLASSES.index(c), round(float(v), 3)] for c, v in sorted(a["probabilities"].items(), key=lambda kv: (-kv[1], kv[0] != a["choice"]))[:3]])
        if n % 500 == 0: print(n, flush=True)
    pred, conf = np.array(pred), np.array(conf); ok = pred == y
    e, rel = ece(conf, ok)
    summary = {"name": "Laya (local, zero-shot)", "status": "measured", "accuracy": round(float(ok.mean()), 4),
               "macro_f1": round(float(f1_score(y, pred, average="macro")), 4), "ece_raw": round(e, 4), "ece_cal": round(e, 4),  # no temperature scaling applied; ece_cal repeats raw
               "temperature": 1.0, "latency_ms": round(float(np.median(lat)), 1), "cost_per_1k_usd": 0.0,
               "reliability_raw": rel, "reliability_cal": rel}
    out = ROOT / ("results/laya.json" if len(ids) == len(shipped["id"]) else "results/laya.partial.json"); out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps({"ids": ids, "summary": summary, "columns": {"pred": pred.tolist(), "conf": conf.tolist(), "top3": top3}}))
    print("wrote", out, summary["accuracy"], "median ms", summary["latency_ms"])

if __name__ == "__main__":
    main()
