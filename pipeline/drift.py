"""How do the trained models do on much newer complaints? Scores a CFPB narratives-archive zip without retraining.

The models are refitted from the same corpus and must first reproduce every stored test prediction.
Writes site/data/drift.json (numbers for the page) and results/drift_columns.json (labels and predictions, no text).
"""
import json, pathlib, sys
import numpy as np, pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))  # run with python -I, which leaves this off
ROOT = pathlib.Path(__file__).resolve().parent.parent
T = 0.80  # the page's default threshold
RENAMED = {  # product names CFPB uses now that the 2021-2023 data did not have
    "Credit reporting or other personal consumer reports": "Credit reporting",
    "Credit card": "Credit card",
    "Prepaid card": "Credit card",
    "Payday loan, title loan, personal loan, or advance loan": "Other",
}
BY_SUB_PRODUCT = {  # "Debt or credit management" is new as a product; these parts of it have a queue from training
    "Credit repair services": "Credit reporting",
    "Mortgage modification or foreclosure avoidance": "Mortgage",
    "Student loan debt relief": "Student loan",
}
NO_COUNTERPART = "Debt settlement"  # no matching queue in training, so it is left out and counted

def summarize(label, pred, conf, k, mix=None, t=T):
    """Metrics over the stored predictions. With mix (a share per class), reweight the rows to that class mix."""
    label, pred, conf = np.asarray(label), np.asarray(pred), np.asarray(conf)
    w = np.ones(len(label))
    if mix is not None:
        own = np.bincount(label, minlength=k) / len(label)
        w = np.asarray(mix)[label] / own[label]
    ok, auto = pred == label, conf >= t
    share = lambda mask, of: float(w[mask & of].sum() / w[of].sum()) if w[of].sum() else None
    every = np.ones(len(label), bool)
    f1, recall = [], []
    for c in range(k):
        tp, fp, fn = (w[m].sum() for m in ((pred == c) & (label == c), (pred == c) & (label != c), (pred != c) & (label == c)))
        f1.append(2 * tp / (2 * tp + fp + fn) if tp else 0.0)
        recall.append(share(ok, label == c))
    bins = np.clip(np.digitize(conf, np.linspace(0, 1, 11)) - 1, 0, 9)
    ece = sum(w[m].sum() * abs(np.average(conf[m], weights=w[m]) - np.average(ok[m], weights=w[m])) for b in range(10) if (m := bins == b).any()) / w.sum()
    r = lambda x: None if x is None else round(float(x), 4)
    return {"accuracy": r(share(ok, every)), "macro_f1": r(np.mean(f1)), "ece": r(ece), "coverage": r(share(auto, every)),
            "accuracy_auto": r(share(ok, auto)), "recall": [r(x) for x in recall]}

def without_first(label, pred, conf, mix):
    """The same figures with the first queue (credit reporting) taken out of both years."""
    label, pred, conf = map(np.asarray, (label, pred, conf))
    keep = label != 0
    rest = np.r_[0.0, mix[1:]] / mix[1:].sum()
    m = summarize(label[keep], pred[keep], conf[keep], len(mix), rest)
    return {key: m[key] for key in ("accuracy", "coverage", "accuracy_auto")}

def load(paths, class_of):
    """Rows with text, how many were left out, and per queue [rows with text, all rows]."""
    cols = ["Complaint ID", "Date received", "Product", "Sub-product", "Consumer complaint narrative"]
    d = pd.concat(pd.read_csv(p, usecols=cols, low_memory=False) for p in paths).rename(columns=dict(zip(cols, ["id", "date", "product", "sub", "text"])))
    d = d.drop_duplicates("id")
    d["label"] = d["product"].map(class_of).fillna(d["sub"].map(BY_SUB_PRODUCT))
    has_text = d.text.fillna("").str.len() >= 30
    unmapped = d.label.isna() & (d["sub"] != NO_COUNTERPART)
    assert not unmapped[has_text].any(), f"unmapped: {sorted(set(zip(d[unmapped & has_text]['product'], d[unmapped & has_text]['sub'])))}"
    seen, total = d[has_text].label.value_counts(), d.label.value_counts()
    return d[has_text & d.label.notna()], int((has_text & (d["sub"] == NO_COUNTERPART)).sum()), seen, total

def main(paths):
    from prepare import CLASS_OF
    from router import softmax
    from train import CLASSES, SHIP, SEED, vectorizer, specs, fit_temperature

    stored = json.loads((ROOT / "site/data/results.json").read_text())
    c = pd.read_parquet(ROOT / "data/processed/corpus.parquet")
    cid = {name: i for i, name in enumerate(CLASSES)}
    tr, ca, te = (c[c.split == s].reset_index(drop=True) for s in ("train", "calib", "test"))
    ship = te.sample(min(SHIP, len(te)), random_state=SEED).sort_values(["date", "complaint_id"])
    assert ship.complaint_id.astype(str).tolist() == stored["complaints"]["id"], "corpus no longer matches results.json"
    mix = np.bincount(stored["complaints"]["label"], minlength=len(CLASSES)) / len(ship)

    new, left_out, seen, total = load(paths, {**CLASS_OF, **RENAMED})
    y = new.label.map(cid).to_numpy()
    vec = vectorizer(); Xtr = vec.fit_transform(tr.text)
    Xca, Xship, Xnew = (vec.transform(x.text) for x in (ca, ship, new))
    out = {"source": "CFPB Consumer Complaint Database Narratives Archive", "files": [pathlib.Path(p).name for p in paths],
           "received": [str(new.date.min())[:10], str(new.date.max())[:10]], "n": len(new), "left_out": left_out, "threshold": T,
           "classes": CLASSES, "text_by_queue": [[int(seen.get(x, 0)), int(total.get(x, 0))] for x in CLASSES], "mix_then": [round(float(x), 6) for x in mix],
           "mix_now": [round(float(x), 6) for x in np.bincount(y, minlength=len(CLASSES)) / len(y)], "models": {}}
    columns = {"label": y.tolist(), "models": {}}

    def add(key, pred, conf):
        columns["models"][key] = {"pred": np.asarray(pred).tolist(), "conf": np.asarray(conf).tolist()}
        old = stored["complaints"]["models"][key]
        out["models"][key] = {"then": summarize(stored["complaints"]["label"], old["pred"], old["conf"], len(CLASSES)),
                              "now": summarize(y, pred, conf, len(CLASSES), mix), "now_unweighted": summarize(y, pred, conf, len(CLASSES)),
                              "no_credit_reporting": {"then": without_first(stored["complaints"]["label"], old["pred"], old["conf"], mix),
                                                      "now": without_first(y, pred, conf, mix)}}

    for key, (_, clf) in specs().items():
        clf.fit(Xtr, tr.label.map(cid))
        temp = fit_temperature(clf.decision_function(Xca), ca.label.map(cid).to_numpy())
        p = softmax(clf.decision_function(Xship) / temp)
        assert p.argmax(1).tolist() == stored["complaints"]["models"][key]["pred"], f"{key}: the refit is not the published model"
        print(key, "reproduces all", len(ship), "stored predictions")
        p = softmax(clf.decision_function(Xnew) / temp)
        add(key, p.argmax(1), np.round(p.max(1), 4))
    extra = ROOT / "results/laya_ft_april.json"  # fine-tuned Laya, scored in Colab: its weights are not here to rerun
    if extra.exists():
        g, ids = json.loads(extra.read_text()), new.id.astype(str).tolist()
        assert g["label"] == columns["label"] and g.get("id", ids) == ids, "laya_ft_april.json was scored on different complaints"
        add("laya_ft", g["pred"], g["conf"])
    (ROOT / "results/drift_columns.json").write_text(json.dumps(columns, separators=(",", ":")))
    (ROOT / "site/data/drift.json").write_text(json.dumps(out, indent=1))
    print("complaints", len(new), "left out", left_out, out["received"])
    for key, m in out["models"].items():
        for name in ("then", "now", "now_unweighted"):
            print(key, name, {k: v for k, v in m[name].items() if k != "recall"})
    print("recall then", out["models"]["tfidf-lr"]["then"]["recall"]); print("recall now ", out["models"]["tfidf-lr"]["now"]["recall"]); print("mix now", out["mix_now"])

if __name__ == "__main__":
    main(sys.argv[1:])
