# Tests

The test suite checks core numerical conventions, input preparation, model
contracts, classification reproducibility, result exports, and notebook
publication metadata. Isolated notebook lookup and finalization expressions
are tested; full interactive notebooks are not executed.

The tests use [pytest](https://pytest.org), a Python test runner that discovers
and executes the `test_*.py` files in this directory. Pytest is needed only to
run the tests, not to use GSGxSCALES.

From the repository root, activate the intended environment and run:

```bash
python -m pip install -e .
python -m pip install pytest
python -m pytest -q
```

The first run may be slower while Numba compiles the numerical kernels.
