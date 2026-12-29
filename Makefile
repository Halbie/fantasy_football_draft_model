# Shortcuts
.PHONY: install test board draft warroom result research fixtures lint clean

# Installs local python package in editable mode with development extras 
install:
	pip install -e ".[dev]"

# Runs python tests via pytest
# Executes node.js tests for parity and consistency
test:
	python -m pytest -q
	node web/test_parity.mjs
	node web/test_consistency.mjs

# Uses Ruff to analyze and lint source code and test directories
lint:
	ruff check src tests

# Generates draft board
board:
	ff-board

# Launches draft assistant, with customizable draft slot
draft:
	ff-draft --slot $(or $(SLOT),1)

# Builds the draft day warroom
warroom: fixtures
	ff-payload
	ff-warroom

# Builds test fixtures for JS/Node validation
fixtures:
	ff-fixtures

# Calculates historical benchmarks for 6 season test
result:
	ff-pooled

# Calibration, model backtests, and walk forward testing
research:
	ff-research

# Removes distribution and build folders
# Deletes all pycache directories
clean:
	rm -rf build dist *.egg-info .pytest_cache
	find . -name __pycache__ -type d -prune -exec rm -rf {} +
