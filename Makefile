# To use another Python, put PYTHON=/path/to/python in local.mk.
PYTHON := python3
-include local.mk
PY := PYTHONPATH=src $(PYTHON)

.PHONY: data test baseline gonogo app
data:      ; scripts/download_data.sh
test:      ; $(PY) -m pytest -q && node --test app/tests/*.mjs
baseline:  ; $(PY) -m pawid.baseline
gonogo:    ; $(PY) -m pawid.gonogo
app:       ; python3 -m http.server 8137 --bind 127.0.0.1 -d app
