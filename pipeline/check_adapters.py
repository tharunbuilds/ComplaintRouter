"""Run predict_openai.py and predict_laya.py offline against fake clients, in a temporary folder. No key, no network, no model.

This checks the parsing and the files they write. It says nothing about either real service's accuracy.
"""
import json, math, os, pathlib, sys, tempfile, types
import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import predict_laya, predict_openai  # noqa: E402
from train import CLASSES  # noqa: E402

NS = types.SimpleNamespace
# Card (C) wins: " C" with a leading space adds to "C"; "Z" is not a queue letter and is ignored.
LOGPROBS = [NS(token=t, logprob=math.log(p)) for t, p in (("C", 0.5), (" C", 0.2), ("B", 0.2), ("Z", 0.1))]

class FakeOpenAI:
    def __init__(self):
        reply = NS(usage=NS(prompt_tokens=100), choices=[NS(logprobs=NS(content=[NS(top_logprobs=LOGPROBS)]))])
        self.chat = NS(completions=NS(create=lambda **kw: reply))

class FakeRouter:
    def __init__(self, preload): pass
    def predict(self, text, question):
        p = {k: 0.05 for k in CLASSES}; p["Debt collection"] = p["Credit card"] = 0.375  # a tie: the choice must lead the top three
        return {"answers": {"product": {"choice": "Credit card", "probabilities": p}}}

def run(module, argv, root):
    module.ROOT = root; sys.argv = argv; module.main()
    return root / "results"

def main():
    sys.modules["openai"] = NS(OpenAI=FakeOpenAI); sys.modules["laya"] = NS(Router=FakeRouter)
    os.environ.update(OPENAI_API_KEY="fake", OPENAI_MODEL="fake-model", OPENAI_INPUT_PRICE_PER_M="2")
    with tempfile.TemporaryDirectory() as tmp:
        root = pathlib.Path(tmp); (root / "site/data").mkdir(parents=True); (root / "data/processed").mkdir(parents=True)
        ids = ["1", "2", "3"]
        (root / "site/data/results.json").write_text(json.dumps({"complaints": {"id": ids, "label": [2, 2, 1]}}))
        pd.DataFrame({"complaint_id": [1, 2, 3], "text": ["a", "b", "c"]}).to_parquet(root / "data/processed/corpus.parquet")

        out = run(predict_openai, ["x", "--limit", "2"], root)
        assert (out / "openai.partial.json").exists() and not (out / "openai.json").exists(), "a --limit run must not write openai.json"
        run(predict_openai, ["x"], root); g = json.loads((out / "openai.json").read_text())
        assert g["ids"] == ids and g["columns"]["pred"] == [2, 2, 2], g["columns"]
        assert g["columns"]["conf"] == [0.7778] * 3 and g["columns"]["top3"][0][:2] == [[2, 0.778], [1, 0.222]], g["columns"]
        assert g["summary"]["accuracy"] == 0.6667 and g["summary"]["cost_per_1k_usd"] == 0.2, g["summary"]

        run(predict_laya, ["x"], root); g = json.loads((out / "laya.json").read_text())
        assert g["ids"] == ids and g["columns"]["pred"] == [2, 2, 2] and g["columns"]["top3"][0][0] == [2, 0.375], g["columns"]
    print("adapters (offline, fake clients): PASS")

if __name__ == "__main__":
    main()
