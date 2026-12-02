PYTHON ?= python
export MPLCONFIGDIR := $(CURDIR)/.cache/matplotlib
export TABPFN_DISABLE_TELEMETRY := 1
.PHONY: report report-all report-volatility presentation-multicategory reproduce refresh-data test

# Rebuild every saved category and the combined 30-minute presentation offline.
report-all:
	$(PYTHON) scripts/rebuild_reports.py

presentation-multicategory:
	$(PYTHON) scripts/multicategory_presentation.py

report-volatility:
	$(PYTHON) -m volatilitystudy --reports-only
	$(PYTHON) scripts/multicategory_presentation.py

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
