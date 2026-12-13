"""OPTIONAL. Score the shipped test complaints with an OpenAI chat model and write results/openai.json for train.py.

    export OPENAI_API_KEY=...            # set in your own terminal, never in chat or a file
    export OPENAI_MODEL=<model id>       # a non-reasoning chat model that supports logprobs
    export OPENAI_INPUT_PRICE_PER_M=<usd per 1M input tokens>   # optional, for the cost column
    python3 pipeline/predict_openai.py --limit 5     # check by hand first
    python3 pipeline/predict_openai.py               # full 8,000

The model answers with one letter (A-G). Probabilities are the softmax of that first token's top logprobs, restricted to the 7 letters,
so they are real token probabilities, not self-reported. Not run in this repository until you run it.
A full run writes results/openai.json; --limit writes results/openai.partial.json, which train.py ignores.
"""
import argparse, json, math, os, pathlib, sys, time
import numpy as np, pandas as pd
from sklearn.metrics import f1_score

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from train import CLASSES, ece  # noqa: E402
from queues import DESCRIBE  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parent.parent
LETTERS = "ABCDEFG"
GUIDE = "\n".join(f"{L}. {k}: {DESCRIBE[k]}" for L, k in zip(LETTERS, CLASSES))

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--limit", type=int, default=8000); args = ap.parse_args()
    model = os.environ.get("OPENAI_MODEL") or sys.exit("Set OPENAI_MODEL to a chat model id. Nothing was called.")
    if not os.environ.get("OPENAI_API_KEY"): sys.exit("OPENAI_API_KEY is not set. Nothing was called.")
    from openai import OpenAI
    client = OpenAI()
    shipped = json.loads((ROOT / "site/data/results.json").read_text())["complaints"]
    corpus = pd.read_parquet(ROOT / "data/processed/corpus.parquet"); corpus["cid"] = corpus.complaint_id.astype(str); corpus = corpus.set_index("cid")
    ids = shipped["id"][: args.limit]; y = np.array(shipped["label"][: len(ids)])
    pred, conf, lat, top3, toks = [], [], [], [], 0
    for n, i in enumerate(ids):
        prompt = f"Route this consumer complaint to one product queue. Reply with the letter only.\n{GUIDE}\n\nComplaint:\n{corpus.loc[i, 'text'][:4000]}"
        t0 = time.perf_counter()
        r = client.chat.completions.create(model=model, messages=[{"role": "user", "content": prompt}], temperature=0, max_tokens=1, logprobs=True, top_logprobs=20)
        lat.append((time.perf_counter() - t0) * 1000); toks += r.usage.prompt_tokens
        p = np.full(len(CLASSES), 1e-9)
        for t in r.choices[0].logprobs.content[0].top_logprobs:
            if t.token.strip() in LETTERS: p[LETTERS.index(t.token.strip())] += math.exp(t.logprob)
        p /= p.sum(); pred.append(int(p.argmax())); conf.append(round(float(p.max()), 4))
        top3.append([[int(c), round(float(p[c]), 3)] for c in np.argsort(-p, kind="stable")[:3]])
        if n % 500 == 0: print(n, flush=True)
    pred, conf = np.array(pred), np.array(conf); ok = pred == y
    e, rel = ece(conf, ok)
    price = float(os.environ.get("OPENAI_INPUT_PRICE_PER_M", "nan"))
    summary = {"name": f"OpenAI {model} (logprobs)", "status": "measured", "accuracy": round(float(ok.mean()), 4),
               "macro_f1": round(float(f1_score(y, pred, average="macro")), 4), "ece_raw": round(e, 4), "ece_cal": round(e, 4),  # no temperature scaling; ece_cal repeats raw
               "temperature": 1.0, "latency_ms": round(float(np.median(lat)), 1), "cost_per_1k_usd": round(toks / len(ids) * 1000 / 1e6 * price, 4) if price == price else None,
               "reliability_raw": rel, "reliability_cal": rel}
    out = ROOT / ("results/openai.json" if len(ids) == len(shipped["id"]) else "results/openai.partial.json"); out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps({"ids": ids, "summary": summary, "columns": {"pred": pred.tolist(), "conf": conf.tolist(), "top3": top3}}))
    print("wrote", out, summary["accuracy"])

if __name__ == "__main__":
    main()
