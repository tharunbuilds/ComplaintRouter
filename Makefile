PY ?= python3
.PHONY: all data train site check serve laya openai drift
all: data train check
data:    ; $(PY) pipeline/prepare.py
train:   ; $(PY) pipeline/train.py
check:   ; $(PY) pipeline/check_split.py && $(PY) pipeline/check_results.py && $(PY) pipeline/recompute_check.py && $(PY) pipeline/check_adapters.py && $(PY) pipeline/check_drift.py
drift:   ; $(PY) -I pipeline/drift.py data/raw/recent/CCDB_Export_17_April_2026.zip   # download it first, see README
serve:   ; $(PY) -m http.server 8000 --directory site
laya:    ; $(PY) pipeline/predict_laya.py   # local, no key; needs pip install laya; about 1 h on CPU
openai:  ; $(PY) pipeline/predict_openai.py   # needs OPENAI_API_KEY and OPENAI_MODEL; optional
