"""OPTIONAL, needs a GPU and laya==0.6.0. Fine-tune Laya on a sample of the training complaints, then score.

    python3 pipeline/export_decisions.py
    python3 pipeline/finetune_laya.py [--april CCDB_Export_17_April_2026.zip]

Writes results/laya_ft.json, and with --april also results/laya_ft_april.json. An existing model in --out is reused.
"""
import argparse, json, pathlib, random, subprocess, sys, time
import numpy as np
from sklearn.metrics import f1_score

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from train import CLASSES, SEED, ece, fit_temperature  # noqa: E402
from router import softmax  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parent.parent
DATA = ROOT / "data/processed/decisions"
SAMPLE = 14000

def rows(name):
    return [json.loads(x) for x in (DATA / f"{name}.jsonl").read_text().split("\n") if x]

def train(out):
    lines = (DATA / "train.jsonl").read_text().split("\n")[:-1]
    random.seed(SEED)
    sub = DATA / "sub14k.jsonl"; sub.write_text("\n".join(random.sample(lines, SAMPLE)) + "\n")
    subprocess.run(["laya-train", "--data", str(sub), "--eval", str(DATA / "calib.jsonl"), "--out", str(out), "--epochs", "1", "--seed", str(SEED)], check=True)

def predict(agent, texts, questions):
    """Class probabilities (clipped, for taking logs), the model's choice, and milliseconds per complaint."""
    P, pred, ms = [], [], []
    for t in texts:
        t0 = time.perf_counter(); a = agent.predict(t[:4000], questions)["answers"]["product"]; ms.append((time.perf_counter() - t0) * 1000)
        P.append([a["probabilities"][c] for c in CLASSES]); pred.append(CLASSES.index(a["choice"]))
    return np.clip(np.array(P), 1e-6, 1), np.array(pred), ms

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=pathlib.Path, default=ROOT / "data/processed/laya_ft")
    ap.add_argument("--april", type=pathlib.Path)
    args = ap.parse_args()
    if not (args.out / "model.safetensors").exists():
        train(args.out)
    import laya
    agent = laya.load(str(args.out))
    calib, test = rows("calib"), rows("test")
    q = test[0]["questions"]
    gold = lambda part: np.array([CLASSES.index(r["expected"]["product"]) for r in part])
    ids = json.loads((ROOT / "site/data/results.json").read_text())["complaints"]["id"]
    assert len(ids) == len(test), "test.jsonl is not the shipped test set; rerun export_decisions.py"

    P, _, _ = predict(agent, [r["state"] for r in calib], q)
    T = fit_temperature(np.log(P), gold(calib))  # one more temperature, on the calibration slice
    P, pred, ms = predict(agent, [r["state"] for r in test], q)
    y = gold(test); ok = pred == y
    p = softmax(np.log(P) / T); conf = np.round(p[np.arange(len(pred)), pred], 4)
    e_raw, rel_raw = ece(P.max(1), ok); e_cal, rel_cal = ece(conf, ok)
    summary = {"name": "Laya (fine-tuned on 14k, 1 epoch)", "status": "measured", "accuracy": round(float(ok.mean()), 4),
               "macro_f1": round(float(f1_score(y, pred, average="macro")), 4), "ece_raw": round(e_raw, 4), "ece_cal": round(e_cal, 4),
               "temperature": round(T, 3), "latency_ms": round(float(np.median(ms)), 1), "cost_per_1k_usd": 0.0,
               "reliability_raw": rel_raw, "reliability_cal": rel_cal}
    top3 = [[[int(c), round(float(p[i, c]), 3)] for c in sorted(range(len(CLASSES)), key=lambda c: (-p[i, c], c != pred[i]))[:3]] for i in range(len(p))]
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results/laya_ft.json").write_text(json.dumps({"ids": ids, "summary": summary, "columns": {"pred": pred.tolist(), "conf": conf.tolist(), "top3": top3}}))
    print("test accuracy", summary["accuracy"], "temperature", summary["temperature"])

    if args.april:
        from drift import RENAMED, load  # same rows, same order as the drift check
        from prepare import CLASS_OF
        new = load([args.april], {**CLASS_OF, **RENAMED})[0]
        P, pred, _ = predict(agent, new.text, q)
        conf = softmax(np.log(P) / summary["temperature"])[np.arange(len(pred)), pred]  # not refitted on 2026
        (ROOT / "results/laya_ft_april.json").write_text(json.dumps({"id": new.id.astype(str).tolist(), "label": [CLASSES.index(x) for x in new.label],
            "pred": pred.tolist(), "conf": np.round(conf, 4).tolist()}, separators=(",", ":")))
        print("april rows", len(new))

if __name__ == "__main__":
    main()
