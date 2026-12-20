ifeq ($(OS),Windows_NT)
PYTHON := .venv/Scripts/python.exe
PREP_PYTHON ?= ../finetuning/.venv/Scripts/python.exe
else
PYTHON := .venv/bin/python
PREP_PYTHON ?= ../finetuning/.venv/bin/python
endif
ENGINE ?= vllm
QUALITY_ENGINE ?= both
SMOKE_ENGINE ?= both

.PHONY: env prep discover obs-up serve stop eval bench smoke report all test screenshot
.NOTPARALLEL:
env:
	uv sync --locked --python 3.12
	$(PYTHON) -m llm_lab.audit
prep:
	$(PREP_PYTHON) -m llm_lab.prep
discover:
	$(PYTHON) -m llm_lab.engines discover
obs-up:
	$(PYTHON) -m llm_lab.observability up
serve:
	$(PYTHON) -m llm_lab.engines serve --engine $(ENGINE)
stop:
	$(PYTHON) -m llm_lab.engines stop
eval:
	$(PYTHON) -m llm_lab.evaluate $(QUALITY_ENGINE)
bench:
	$(PYTHON) -m llm_lab.experiments
smoke:
	$(PYTHON) -m llm_lab.experiments --smoke-only --only-engine $(SMOKE_ENGINE)
report:
	$(PYTHON) -m llm_lab.report
screenshot:
	node observability/screenshot.mjs
test:
	$(PYTHON) -m pytest -q --basetemp=.pytest-tmp
all: env prep discover obs-up eval smoke report
