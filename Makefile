.PHONY: lint test-cpu test-gpu wheel hygiene

PYTHON ?= python3

lint:
	$(PYTHON) -m ruff check ora_vllm tests examples

hygiene:
	$(PYTHON) -m pytest tests/cpu/test_hygiene.py tests/cpu/test_no_vllm_import.py -q

test-cpu:
	$(PYTHON) -m pytest tests/cpu -q

test-gpu:
	$(PYTHON) -m pytest tests/gpu -q

wheel:
	rm -rf build dist *.egg-info
	$(PYTHON) -m pip wheel --no-deps --no-build-isolation -w dist .
