PYTHON ?= python
VENV_PY := .venv/bin/python
ifeq ($(OS),Windows_NT)
	VENV_PY := .venv/Scripts/python.exe
endif

.PHONY: setup data train attack harden evaluate demo web test all

setup:
	$(PYTHON) -m venv .venv
	$(VENV_PY) -m pip install --upgrade pip
	$(VENV_PY) -m pip install -r requirements.txt

data:
	$(VENV_PY) -m src.data

train:
	$(VENV_PY) -m src.models

attack:
	$(VENV_PY) -m src.attacker

harden:
	$(VENV_PY) -m src.harden

evaluate:
	$(VENV_PY) -m src.evaluate

demo:
	$(VENV_PY) -m streamlit run app/streamlit_app.py

web:
	$(VENV_PY) -m app.web_app

test:
	$(VENV_PY) -m pytest -v

all: data train harden evaluate test
