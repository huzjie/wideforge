PY ?= python

.PHONY: doctor test bench examples clean

doctor:
	$(PY) -m wideforge doctor

test:
	$(PY) -m unittest discover -s tests -v

bench:
	$(PY) -m wideforge bench

examples:
	for f in examples/*.py; do echo "== $$f =="; $(PY) $$f; done

serve:
	$(PY) -m wideforge serve

clean:
	find . -name __pycache__ -type d -exec rm -rf {} + 2>/dev/null || true
	find . -name "*.pyc" -delete 2>/dev/null || true
