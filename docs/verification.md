# Checks on the numbers

| Check | What it proves |
|---|---|
| `pipeline/recompute_check.py` | The page's slider math (`site/stats.js`, run in Node) equals an independent recomputation (plain boolean masks, in Python) for every measured model at 9 thresholds, including 0 and one above every confidence. Coverage never rises with the threshold. A planted flaw (one flipped prediction) is caught. |
| `pipeline/check_results.py` | Every accuracy, macro F1 and ECE in `results.json` recomputes from the stored predictions, to the rounding of 4 decimals. Seven tampered copies (fabricated metrics, numbers on a not-run model, shuffled dates, one changed prediction) are each flagged. |
| `pipeline/check_adapters.py` | The Laya and OpenAI adapters parse replies and write their files correctly, run offline against fake clients. Not a test of either real service. |
| `pipeline/check_drift.py` | The 2023 and 2026 figures in `drift.json` recompute from stored predictions with a second formula. |
| `pipeline/check_split.py` | Train, calibration and test are in time order (a boundary day can fall in two of them), no complaint appears twice, and the catch-all class exists. |

The slider and results checks are recorded in `verify/ledger.tsv`. To test the checks themselves, I planted defects in the code they cover. The slider check killed 34 of 38 edits (30 by failing, 4 by timing out), and the 4 that survived are export glue that behaves the same in Node. I also planted 8 defects in the results check's own code, and all 8 were caught.
