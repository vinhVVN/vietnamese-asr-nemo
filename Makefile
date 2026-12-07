.PHONY: test check
test:
	python -m pytest

check:
	python -m compileall -q src scripts tests
	python -m pytest
