# CMG developer entry points.  Equivalent explicit commands are documented
# in README.md; this Makefile is a convenience for Unix-like shells.
PY ?= python

.PHONY: all figures papers parts check test clean

all: figures papers

figures:
	$(PY) scripts/make_figures.py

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
