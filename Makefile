# CMG developer entry points.  Equivalent explicit commands are documented
# in README.md; this Makefile is a convenience for Unix-like shells.
PY ?= python

.PHONY: all reproduce figures tables papers parts check test clean
# (tables target below)

all: figures papers

reproduce:
	$(PY) scripts/phase22_scaling.py
	$(PY) scripts/phase_eta.py
	$(PY) scripts/phase26_holdout.py

figures:
	$(PY) scripts/make_figures.py

tables:
	$(PY) scripts/make_tables.py

papers:
	$(PY) scripts/build_papers.py

parts:
	$(PY) scripts/build_papers.py --parts

check: test
	$(PY) -m compileall -q scripts cmg tests

test:
	$(PY) -m pytest -q

clean:
	rm -rf latex/build build __pycache__ cmg/__pycache__ scripts/__pycache__ tests/__pycache__ .pytest_cache
