"""Build the time-split corpus from the CFPB Parquet mirror on Hugging Face.

Why a mirror: the official CFPB CSV/API no longer carries narratives (checked Dec 2026).
Mirror: Mouwiya/cfpb-consumer-complaints (a Parquet copy of the CFPB database, public-domain source data).
"""
import json, urllib.request, pathlib, pandas as pd, pyarrow.parquet as pq

ROOT = pathlib.Path(__file__).resolve().parent.parent
SHARDS = ROOT / "data/raw/shards"
OUT = ROOT / "data/processed"
URL = "https://huggingface.co/datasets/Mouwiya/cfpb-consumer-complaints/resolve/main/data/complaints-{:05d}.parquet"
SHARD_IDS = range(61, 67)  # May 2021 - Mar 2023, one stable product taxonomy
CAP_PER_CLASS = 15000      # keeps credit reporting (66% of rows) from making accuracy trivial
SEED = 7

CLASS_OF = {
    "Credit reporting, credit repair services, or other personal consumer reports": "Credit reporting",
    "Debt collection": "Debt collection",
    "Credit card or prepaid card": "Credit card",
    "Checking or savings account": "Checking or savings",
    "Mortgage": "Mortgage",
    "Student loan": "Student loan",
    # catch-all: small products that would otherwise spread probability across unrelated queues
    "Money transfer, virtual currency, or money service": "Other",
    "Vehicle loan or lease": "Other",
    "Payday loan, title loan, or personal loan": "Other",
}

def main():
    SHARDS.mkdir(parents=True, exist_ok=True); OUT.mkdir(parents=True, exist_ok=True)
    frames = []
    for i in SHARD_IDS:
        f = SHARDS / f"complaints-{i:05d}.parquet"
        if not f.exists():
            print("downloading", f.name); urllib.request.urlretrieve(URL.format(i), f)
        frames.append(pq.read_table(f, columns=["complaint_id", "date_received", "product", "consumer_complaint_narrative"]).to_pandas())
    d = pd.concat(frames).rename(columns={"consumer_complaint_narrative": "text", "date_received": "date"})
    d = d[d.text.fillna("").str.len() >= 30]
    d["label"] = d["product"].map(CLASS_OF)
    assert d.label.notna().all(), d[d.label.isna()]["product"].unique()
    d = d.drop_duplicates("complaint_id")
    facts = {"cap_per_class": CAP_PER_CLASS, "raw_credit_reporting_share": round(float((d.label == "Credit reporting").mean()), 4)}
    (OUT / "facts.json").write_text(json.dumps(facts))
    # per-class cap, random but seeded; time distribution is preserved
    d = d.groupby("label", group_keys=False).apply(lambda g: g.sample(min(len(g), CAP_PER_CLASS), random_state=SEED))
    d = d.sort_values(["date", "complaint_id"]).reset_index(drop=True)
    n = len(d); a, b = int(n * 0.70), int(n * 0.80)
    d["split"] = ["train"] * a + ["calib"] * (b - a) + ["test"] * (n - b)  # earlier -> later
    d[["complaint_id", "date", "label", "text", "split"]].to_parquet(OUT / "corpus.parquet")
    print(d.groupby("split").agg(n=("label", "size"), start=("date", "min"), end=("date", "max")))
    print(d[d.split == "test"].label.value_counts(normalize=True).round(3).to_dict())

if __name__ == "__main__":
    main()
