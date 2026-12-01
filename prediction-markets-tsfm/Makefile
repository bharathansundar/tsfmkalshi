PYTHON ?= python
export MPLCONFIGDIR := $(CURDIR)/.cache/matplotlib
export TABPFN_DISABLE_TELEMETRY := 1
.PHONY: report reproduce refresh-data test

report:
	$(PYTHON) -m marketstudy.evaluate
	$(PYTHON) -m marketstudy.figures
	$(PYTHON) -m marketstudy.presentation

reproduce:
	$(PYTHON) -m marketstudy.sample
	$(PYTHON) -m marketstudy.foundations
	$(PYTHON) -m marketstudy.gbc
	$(PYTHON) -m marketstudy.forecast
	$(MAKE) report
	$(MAKE) test

refresh-data:
	$(PYTHON) -m marketstudy.exchange
	$(PYTHON) -m marketstudy.sample

test:
	$(PYTHON) -m unittest discover -s tests -v
