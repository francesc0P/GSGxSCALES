# Installation details and troubleshooting

This page contains additional setup information, compatibility constraints, and common fixes.

## Python requirement

GSGxSCALES currently supports Python `>=3.12,<3.13`.

- **macOS:** use the official [Python 3.12 download](https://www.python.org/downloads/release/python-31210/).
- **Windows:** use the official [Python 3.12 download](https://www.python.org/downloads/release/python-31210/); the Python launcher should then provide `py -3.12`.
- **Linux:** install Python 3.12 with the distribution package manager when available, or use the official Python release page above.


## Check the active environment

```bash
python --version
python -c "import sys; print(sys.executable)"
```

The Python version should begin with `3.12`. The executable path should point
inside `GSGxSCALES_env` for either installation method.

## Dependency constraints

The repository currently uses:

- Python `>=3.12,<3.13`
- `numpy>=1.26.4,<2`
- `numba==0.60.0`
- `pandas>=3.0.5,<3.1`
- `scipy>=1.17,<1.18`
- `matplotlib>=3.11.1,<3.12`
- `ipykernel>=7.3,<8`
- `ipympl>=0.10,<0.11`
- `ipywidgets>=8.1.8,<9`
- `notebook>=7.6,<8`

`numba==0.60.0` is pinned to reproduce the dependency combination tested on
Intel `x86_64` macOS; it installs a compatible `llvmlite` release
automatically. Other dependency combinations may work but have not been
tested.

## Troubleshooting

### `import gsgscales` fails

Activate the intended environment, return to the repository root, and reinstall:

```bash
python -m pip install .
```

Then check:

```bash
python -c "import gsgscales; print(gsgscales.__file__)"
```

### Jupyter uses the wrong Python environment

Stop Jupyter, activate the intended environment, and restart it from that environment:

```bash
python -m notebook
```

If prompted for a kernel, select the Python 3 kernel associated with the active environment.

Inside a notebook, verify the interpreter with:

```python
import sys
print(sys.executable)
```

### Jupyter does not open a browser

Keep the terminal running and open the `http://localhost:...` or `http://127.0.0.1:...` address printed by Jupyter in a browser.

## Related documentation

- [README](../README.md)
- [Software architecture](ARCHITECTURE.md)
