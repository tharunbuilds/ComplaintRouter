"""Train the local models, calibrate on a later slice, evaluate on the latest slice, export site/data/results.json."""
import json, pathlib, time, datetime, joblib, numpy as np, pandas as pd
from scipy.optimize import minimize_scalar
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.metrics import f1_score
from router import LinearRouter, prep, softmax

ROOT = pathlib.Path(__file__).resolve().parent.parent
SHIP = 8000          # test complaints shipped with the page (seeded sample of the held-out slice)
TEXT_CHARS = 600
SEED = 7
CLASSES = ["Credit reporting", "Debt collection", "Credit card", "Checking or savings", "Mortgage", "Student loan", "Other"]

def ece(conf, correct, bins=10):
    edges = np.linspace(0, 1, bins + 1); idx = np.clip(np.digitize(conf, edges) - 1, 0, bins - 1)
    out, tot = [], 0.0
    for b in range(bins):
        m = idx == b
        if m.any():
            tot += m.mean() * abs(conf[m].mean() - correct[m].mean())
            out.append({"lo": float(edges[b]), "hi": float(edges[b + 1]), "n": int(m.sum()),
                        "conf": round(float(conf[m].mean()), 4), "acc": round(float(correct[m].mean()), 4)})
    return float(tot), out

def fit_temperature(logits, y):
    def nll(t):
        p = softmax(logits / t); return -np.log(p[np.arange(len(y)), y] + 1e-12).mean()
    return float(minimize_scalar(nll, bounds=(0.05, 30), method="bounded").x)

def main():
    d = pd.read_parquet(ROOT / "data/processed/corpus.parquet")
    cid = {c: i for i, c in enumerate(CLASSES)}; d["y"] = d.label.map(cid)
    tr, ca, te = (d[d.split == s].reset_index(drop=True) for s in ("train", "calib", "test"))
    print("sizes", len(tr), len(ca), len(te))
    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_features=300000, sublinear_tf=True, preprocessor=prep)
    Xtr = vec.fit_transform(tr.text); Xca = vec.transform(ca.text)
    ship = te.sample(min(SHIP, len(te)), random_state=SEED).sort_values(["date", "complaint_id"]).reset_index(drop=True)
    Xte_full, Xship = vec.transform(te.text), vec.transform(ship.text)

    specs = {
        "tfidf-lr": ("TF-IDF + logistic regression", LogisticRegression(C=12, max_iter=400)),
        "tfidf-svm": ("TF-IDF + linear SVM", LinearSVC(C=0.4)),
    }
    models, cols, store = {}, {}, {}
    for key, (name, clf) in specs.items():
        t0 = time.time(); clf.fit(Xtr, tr.y); fit_s = time.time() - t0
        T = fit_temperature(clf.decision_function(Xca), ca.y.values)
        r = LinearRouter(vec, clf, CLASSES, T); store[key] = r
        z = clf.decision_function(Xship); p_raw, p = softmax(z), softmax(z / T)
        pred, conf, conf_raw = p.argmax(1), p.max(1), p_raw.max(1)
        ok = pred == ship.y.values
        e_raw, rel_raw = ece(conf_raw, (p_raw.argmax(1) == ship.y.values))
        e_cal, rel_cal = ece(conf, ok)
        zf = clf.decision_function(Xte_full)
        full_acc = float((zf.argmax(1) == te.y.values).mean())
        sample = ship.text.iloc[:200].tolist(); lat = []
        for t in sample:
            t0 = time.perf_counter(); r.route(t); lat.append((time.perf_counter() - t0) * 1000)
        models[key] = {"name": name, "status": "measured", "accuracy": round(float(ok.mean()), 4),
            "macro_f1": round(float(f1_score(ship.y, pred, average="macro")), 4), "ece_raw": round(e_raw, 4), "ece_cal": round(e_cal, 4),
            "temperature": round(T, 3), "latency_ms": round(float(np.median(lat)), 2), "cost_per_1k_usd": 0.0,
            "full_test_accuracy": round(full_acc, 4), "train_seconds": round(fit_s, 1),
            "reliability_raw": rel_raw, "reliability_cal": rel_cal,
            "per_class_f1": dict(zip(CLASSES, map(lambda v: round(float(v), 3), f1_score(ship.y, pred, average=None, labels=range(len(CLASSES))))))}
        cols[key] = {"pred": pred.tolist(), "conf": np.round(conf, 4).tolist()}
        if key == "tfidf-lr":
            top = np.argsort(-p, axis=1)[:, :3]
            cols[key]["top3"] = [[[int(c), round(float(p[i, c]), 3)] for c in top[i]] for i in range(len(p))]
        print(key, models[key]["accuracy"], models[key]["macro_f1"], "ECE", models[key]["ece_raw"], "->", models[key]["ece_cal"], "T", T)

    for key, name in (("gemini-decisions", "Gemini Decisions API"), ("gemini-flash-lite", "Gemini Flash-Lite (structured output)")):
        f = ROOT / f"results/{key}.json"   # written by pipeline/predict_gemini.py when a key exists
        if f.exists():
            g = json.loads(f.read_text()); models[key] = g["summary"]; cols[key] = g["columns"]
        else:
            models[key] = {"name": name, "status": "not_run"}

    epoch = datetime.date(1970, 1, 1)
    out = {"meta": {"classes": CLASSES, "default_model": "tfidf-lr", "n": len(ship), "n_test_full": len(te),
                    "split": {s: [str(x.date.min().date()), str(x.date.max().date()), len(x)] for s, x in (("train", tr), ("calib", ca), ("test", te))},
                    "source": "Hugging Face Mouwiya/cfpb-consumer-complaints (Parquet copy of the CFPB Consumer Complaint Database)",
                    "label_note": "Label = the product the consumer picked on the complaint form. It is not a gold label.",
                    "generated": datetime.date.today().isoformat()},
           "models": models,
           "complaints": {"id": ship.complaint_id.astype(str).tolist(), "day": [(x.date() - epoch).days for x in ship.date],
                          "label": ship.y.tolist(), "text": [t[:TEXT_CHARS] for t in ship.text], "models": cols}}
    p = ROOT / "site/data/results.json"; p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, separators=(",", ":")))
    joblib.dump(store, ROOT / "data/processed/models.joblib")
    print("wrote", p, round(p.stat().st_size / 1e6, 2), "MB")

if __name__ == "__main__":
    main()
