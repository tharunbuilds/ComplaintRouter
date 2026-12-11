PY ?= python3
.PHONY: all data train site check serve gemini
all: data train check
data:    ; $(PY) pipeline/prepare.py
train:   ; $(PY) pipeline/train.py
check:   ; $(PY) pipeline/recompute_check.py
serve:   ; $(PY) -m http.server 8000 --directory site
gemini:  ; $(PY) pipeline/predict_gemini.py   # needs GOOGLE_API_KEY; optional
