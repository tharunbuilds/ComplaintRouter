# Complaint Router

- **Problem:** consumer complaints have to reach the right team, and a wrong guess wastes someone's time.
- **What I built:** models that sort a complaint on their own when they are confident, and pass it to a person when they aren't.
- **Result:** logistic regression at a 0.80 confidence threshold sorts 67% of 8,000 newer complaints automatically and matches the consumer's own choice on 94% of those.
- **Also tried:** fine-tuning the open-source Laya model raised it from 57% to 82% accuracy, just behind logistic regression (83%).
- **Live demo:** https://complaint-router-2jp.pages.dev

![The dashboard: a confidence slider with the share sorted automatically and how often that is right](docs/screenshot.jpg)

It's a single static page with no backend, API key or login, built from a Python pipeline you can rerun. The models were measured on complaints they didn't train on, and separate scripts [recompute the figures](docs/verification.md).

> To run it locally, serve `site/` with `make serve`, then open http://localhost:8000. To publish your own copy, see [Deploy](#deploy).

## What you see

- **A confidence slider** from 0.70 to 0.95. At or above it a complaint is sorted automatically; below it, a person reads it. Two figures follow it: the share sorted automatically, and how often the model is right on those.
- **A model switch** between logistic regression, linear SVM and fine-tuned Laya.
- **Sorting run:** replays saved predictions one by one, oldest first. It starts when you scroll to it (not if your system asks for reduced motion). Click any complaint to read it.
- **Model comparison**, including Laya before fine-tuning.
- **Three years later:** the same models on April 2026 complaints.
- **Confident mistakes:** the ones the model was surest about.

The address keeps the threshold and model, so a link such as https://complaint-router-2jp.pages.dev/#t=0.90&m=tfidf-svm opens that view.

## Results

Test set: 8,000 complaints, a seeded sample of the latest 19,249 held-out complaints (2022-12-06 to 2023-03-11). Full held-out accuracy of the same models: 83.1% (logistic regression), 83.9% (SVM), so the sample matches the full set closely.

| Model | Accuracy | Macro F1 | ECE raw | ECE calibrated | Temperature | Latency / complaint | Cost |
|---|---|---|---|---|---|---|---|
| TF-IDF + logistic regression | 83.4% | 0.842 | 0.025 | 0.020 | 1.094 | 0.23 ms | $0 |
| TF-IDF + linear SVM | 84.1% | 0.847 | 0.363 | 0.029 | 0.35 | 0.21 ms | $0 |
| Laya (local, zero-shot, no fine-tuning) | 57.1% | 0.567 | 0.044 | no scaling | | 358 ms (CPU) | $0 |
| Laya (fine-tuned: 14,000 sampled, 13,600 trained, 1 epoch) | 81.7% | 0.820 | 0.009 | 0.010 | 0.997 | 43 ms (T4 GPU) | $0 |
| OpenAI chat model (logprobs) | not run | | | | | | |

The default model (TF-IDF + logistic regression) at different thresholds:

| Threshold | Sorted automatically | Accuracy on those | Sent to review | Mismatches caught by review |
|---|---|---|---|---|
| 0.00 | 100.0% | 83.4% | 0 | 0 |
| 0.70 | 75.8% | 91.7% | 1,935 | 822 |
| 0.80 | 67.1% | 93.8% | 2,634 | 995 |
| 0.90 | 53.4% | 95.9% | 3,732 | 1,150 |
| 0.95 | 41.3% | 97.3% | 4,697 | 1,237 |

With no threshold at all, the model agrees with the consumer 83.4% of the time. At 0.95 it routes only 41% of complaints, but agrees on 97.3% of them. People get the other 59%, which includes 1,237 of the 1,327 complaints where the model would have disagreed with the form.

Latency is the median wall-clock time for one complaint (vectorize, score, calibrate) on a laptop CPU, except fine-tuned Laya, which was timed on a Colab T4 GPU, so don't compare its figure with the others. Treat all of them as rough. An earlier version showed logistic regression about ten times slower than the SVM: its fitted weights were stored non-contiguously, so SciPy copied them on every call. `router.py` now stores them contiguously.

For fine-tuned Laya, "ECE raw" is not raw: `laya-train` fits a temperature on 400 held-out rows before saving, and the temperature shown is a second fit on the calibration slice, which changes almost nothing. Its $0 is free Colab GPU time.

## Three years later: April 2026

The models trained on 2021-2023 data, not retrained, on 20,940 complaints received in April 2026. CFPB stopped publishing complaint text in August 2026; this uses its [narratives archive](https://www.consumerfinance.gov/foia-requests/foia-electronic-reading-room/cfpb-consumer-complaint-database-narratives-archive/). Figures are at a threshold of 0.80, 2023 test first:

| Model | Accuracy | Sorted automatically | Accuracy on those |
|---|---|---|---|
| Logistic regression | 83.4% to 79.5% | 67.1% to 61.1% | 93.8% to 91.1% |
| Linear SVM | 84.1% to 81.3% | 69.0% to 63.0% | 93.5% to 90.9% |
| Laya fine-tuned | 81.7% to 80.1% | 66.9% to 65.2% | 92.7% to 91.7% |

Both years are weighted to the product mix of the 2023 test set, which is capped per product. Unweighted 2026 accuracy is 76.6% (logistic regression), 78.8% (SVM) and 78.6% (Laya fine-tuned). All three slipped. Laya fine-tuned slipped least and its calibration error stayed at 0.010. In 2026 it is ahead of logistic regression by 0.67 points weighted (before rounding) (paired standard error 0.3) and 2.1 unweighted (0.3), a small lead that is probably real, and it still trails the SVM. It starts from a model pretrained elsewhere, on data we can't date, which may be why it slips less. The threshold sends more to people, but accuracy on what it still routes fell too. Calibration error rose (0.020 to 0.033 for logistic regression, 0.029 to 0.050 for the SVM), so a real system should refit the temperature now and then. The biggest drop by queue is Checking or savings (recall 83% to 76%).

Read it with care:

- Published text is very uneven. About 24% to 51% of April complaints have it in most queues, but only 0.15% of credit reporting (857 of 561,476), and we don't know how those were chosen. Without credit reporting in either year, accuracy falls from 82.9% to 78.4% for logistic regression and from 83.6% to 80.2% for the SVM, a bigger drop than the headline.
- It is one month. April was picked before any results, as far enough ahead of the August cut-off for text to have been published; the August file has one complaint with text. Other months were not tested.
- CFPB's new "debt or credit management" product is mapped by sub-product. The 112 debt settlement complaints have no queue from training and are left out.
- The 2023 accuracy figures carry about 0.8 points of sampling error either way, and per-queue figures more. Zero-shot Laya was not tested on 2026 data. The fine-tuned one was scored in Colab (`results/laya_ft_april.json`), so `make drift` reads its predictions rather than rerunning the model.

To rerun it, download `CCDB_Export_17_April_2026.zip` (23 MB) from the archive into `data/raw/recent/`, then `make data` and `make drift`.

## Architecture

```
CFPB database (Parquet mirror) --pipeline/prepare.py--> data/processed/corpus.parquet
        corpus --pipeline/train.py--> TF-IDF + linear models, temperature scaling
        train.py --> site/data/results.json  (metrics + stored predictions for 8,000 held-out complaints)
        site/{index.html,styles.css,stats.js,app.js} reads results.json   (no model runs in the browser)
        pipeline/predict_laya.py, predict_openai.py (optional) --> results/*.json --> merged by train.py
        pipeline/export_decisions.py --> data/processed/decisions/ --> finetune_laya.py (GPU) --> results/laya_ft*.json
        pipeline/drift.py (April 2026) --> site/data/drift.json
```

Every model sits behind one interface (`pipeline/router.py`): `route(complaint) -> {choice, probabilities, confidence}`. The dashboard only ever sees stored predictions in that shape, so a new model is one more column in `results.json`.

`site/stats.js` holds the slider math (sort once, binary search per threshold). It is a pure function, so the same file runs in the browser and in Node for testing.

## Method

- Data: consumer complaints with a narrative, received 2021-05-25 to 2023-03-11, from the Hugging Face Parquet copy [`Mouwiya/cfpb-consumer-complaints`](https://huggingface.co/datasets/Mouwiya/cfpb-consumer-complaints) of the CFPB Consumer Complaint Database (U.S. government data). The official CFPB CSV and API no longer carry narratives (checked December 2026), so the training data comes from a mirror that ends in March 2023. CFPB's narratives archive, used for the 2026 check, was not used for training.
- Label: the product the consumer selected on the complaint form, folded into 7 queues: Credit reporting, Debt collection, Credit card, Checking or savings, Mortgage, Student loan, and a catch-all called Other (money transfer, vehicle loan or lease, payday, title and personal loans). The catch-all exists because a classifier forced to choose among fixed options spreads probability onto a wrong one when none fits.
- Class cap: credit reporting is two thirds of raw complaints, so each product is capped at 15,000 rows (seeded random sample). Without the cap, always answering "Credit reporting" would look accurate. The cap changes the class mix, so accuracy here is not the accuracy on the raw complaint stream.
- Split: by time, not at random. Sorted by date, the earliest 70% trains (2021-05-25 to 2022-10-09, 67,370 complaints), the next 10% calibrates (2022-10-09 to 2022-12-06, 9,624), the latest 20% is the held-out test (2022-12-06 to 2023-03-11, 19,249).
- Models: TF-IDF (1 to 2-grams, 300k features, sublinear term frequency) feeding logistic regression and a linear SVM.
- Confidence: the highest class probability after temperature scaling, with one temperature per model fitted on the calibration slice by minimizing log loss. The SVM's raw scores are badly underconfident as probabilities (ECE 0.363, fitted temperature 0.35 sharpens them); scaling brings it to 0.029. Logistic regression is already well calibrated (0.025 to 0.020).

## Evaluation

Accuracy and macro F1 are computed against the consumer's label on the test slice. ECE uses 10 equal-width confidence bins. The slider reports coverage (share sorted automatically) and accuracy on that share.

F1 by queue for the logistic regression: Mortgage 0.942, Student loan 0.920, Checking or savings 0.845, Credit reporting 0.844, Credit card 0.806, Debt collection 0.780, Other 0.754. Other is the hardest, which makes sense for a mixed bag.

How the figures are checked: [docs/verification.md](docs/verification.md).

## Limitations

- The label is only what the consumer chose on a form, and "accuracy" always means agreeing with that choice. People pick neighbouring products (a foreclosure complaint filed under debt collection). Several of the most confident "mistakes" in the error list look to me like the form is wrong and the model is right.
- Calibration was fitted on one time slice and checked on a later one. It can drift when the mix of complaints changes.
- The training data ends on 2023-03-11. It was checked once on April 2026 complaints (above), which says nothing about other months.
- The sorting run is a replay. Nothing is streamed, and its speed is set for watching, not by how fast the model is.
- Products are capped, so the accuracy here isn't what you'd get on the raw stream of complaints.
- The complaint text was written by consumers and redacted by the CFPB, and is cut to 600 characters here. It can still be upsetting, or contain personal details the redaction missed.
- The OpenAI model hasn't been run. The adapter exists but no API key was used, so no OpenAI number appears anywhere, and it is untested against the live API. Laya is much less accurate than the trained models zero-shot, and still slightly behind them after a short fine-tune.
- Latency numbers come from one run each, on one laptop CPU except fine-tuned Laya (Colab T4 GPU).
- 68 of the 8,000 test complaints have the same text as a training complaint. Leaving them out lowers accuracy by about 0.1 points for the trained models.

## Reproducibility

```bash
python3 -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
make data      # downloads ~150 MB of Parquet shards from Hugging Face, builds the capped, time-split corpus
make train     # trains, calibrates, evaluates, writes site/data/results.json (a few minutes on a laptop CPU)
make check     # checks the split, metrics, slider math, adapters and 2026 figures; needs Node
make serve     # http://localhost:8000
```

Seeds are fixed (`SEED = 7`). The shipped `site/data/results.json` is committed, so the dashboard works without running anything.

## Optional model runs

### Laya (run, no key)

`pipeline/predict_laya.py` scores the same 8,000 test complaints with [Laya](https://huggingface.co/convaiinnovations/laya), an open-source (Apache-2.0) decision model that runs locally: `pip install laya`, then `make data` (builds the corpus) and `make laya`. A `choice` question over the 7 queues, with "Other" as the catch-all. Measured: 57.1% accuracy, macro F1 0.567, median 358 ms per complaint on CPU. Zero-shot, so far below the trained TF-IDF models (83-84%). I applied no temperature scaling to this run. The page shows it only as the "Laya before fine-tuning" table row, using its confidences as they come.

**Fine-tuned.** One epoch of `laya-train` (laya 0.6.0, base `convaiinnovations/laya`, seed 7) on a random 14,000 of the training complaints (13,600 trained, 400 held out by the trainer), on a free Colab T4: 81.7% accuracy, macro F1 0.820. At a threshold of 0.80 it sorts 66.9% automatically at 92.7% accuracy (logistic regression: 67.1% at 93.8%), and it is behind logistic regression on F1 in all 7 queues. Training on all 67,370 rows was not tried.

```bash
python3 pipeline/export_decisions.py   # writes data/processed/decisions/{train,calib,test}.jsonl
# on a GPU machine with laya==0.6.0:
python3 pipeline/finetune_laya.py --april data/raw/recent/CCDB_Export_17_April_2026.zip
```

The committed predictions were made by the same steps run as Colab notebook cells; `finetune_laya.py` collects them and has not itself been run on a GPU. The model weights are not in the repository.

### OpenAI (not run)

`pipeline/predict_openai.py` asks a chat model for one letter (A-G) and turns that first token's top log-probabilities into class probabilities. Set `OPENAI_API_KEY` and `OPENAI_MODEL` in your own shell (never commit a key), try `--limit 5` first, then `make openai`. A `--limit` run writes `results/openai.partial.json`, which `make train` ignores; a full run writes `results/openai.json`, and `make train` merges it so its model tab and table row appear. The adapter has not been run against the live API by the author; `pipeline/check_adapters.py` only tests it against a fake client.

## Deploy

```bash
npx wrangler pages deploy site --project-name complaint-router
```

`site/` is plain static files: no build step, no server, no external requests (system fonts only).

## Data and licence

CFPB complaint data is U.S. government data. Narratives are the consumers' words as published by the CFPB. The Hugging Face copy is a third-party mirror; check its terms before redistributing the raw data. No licence is declared yet; add one before others reuse the code.
