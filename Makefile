PY ?= python

.PHONY: install build test e2e lint format validate demo app results benchmark figures notebook

install:      ## editable install with dev tools (PyTorch for the autograd cross-check)
	$(PY) -m pip install -e ".[dev]"

build:        ## wheel + sdist into dist/
	$(PY) -m pip wheel --no-deps -w dist .

lint:         ## ruff lint + format check
	ruff check . && ruff format --check .

format:
	ruff format . && ruff check . --fix

test:         ## physics, optimisation, CLI and Streamlit (AppTest) tests
	$(PY) -m pytest -q

e2e:          ## browser end-to-end tests (needs: playwright install chromium)
	$(PY) -m pytest -m e2e -q

validate:     ## 17-check analytic validation suite
	$(PY) -m lithography validate

demo:         ## manual reference experiment (193 nm, 100 nm L/S) -> results/duv/
	$(PY) -m lithography simulate --config configs/duv.yaml

app:          ## interactive front end
	streamlit run app/streamlit_app.py

results:      ## every config + imaging studies (~5 min)
	$(PY) -m lithography simulate --config configs/duv.yaml
	$(PY) -m lithography simulate --config configs/euv.yaml
	$(PY) -m lithography optimize --config configs/opc.yaml
	$(PY) -m lithography optimize --config configs/ilt.yaml
	cd experiments && $(PY) imaging_studies.py

benchmark:    ## OPC vs ILT held-out benchmark + ablations (~30 min)
	cd experiments && $(PY) benchmark.py && $(PY) plot_benchmark.py

figures:      ## README figures and ILT animation -> docs/images/
	$(PY) docs/make_figures.py

notebook:     ## execute the walkthrough notebook in place
	jupyter nbconvert --to notebook --execute --inplace notebooks/litho_walkthrough.ipynb
