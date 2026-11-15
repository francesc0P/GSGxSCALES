![Python](https://img.shields.io/badge/Python-3.12-blue)
![Jupyter Notebook](https://img.shields.io/badge/Jupyter-Notebook-F37626?logo=jupyter&logoColor=white)
[![Tests: pytest](https://img.shields.io/badge/tests-pytest-0A9EDC?logo=pytest&logoColor=white)](tests/README.md)
![License](https://img.shields.io/badge/License-MIT-green)

# GSGxSCALES: Generalized sub-Gaussian Modeling across Scales

![Project logo](docs/GSGxSCALES_logo.png)

GSGxSCALES (Generalized sub-Gaussian Modeling across Scales) is a Python package for joint stochastic characterization of non-Gaussian marginal distributions and their spatial or temporal increments within a single theoretical framework. It provides guided Jupyter notebook workflows and a direct Python interface for unimodal [Generalized Sub-Gaussian (GSG)](https://doi.org/10.1002/2015WR016998) and bimodal [Generalized Sub-Gaussian Mixture (GSG-MIX)](https://doi.org/10.1029/2024WR038487) models.

GSGxSCALES supports regularly and irregularly spaced one-dimensional spatial profiles and temporal series, as well as two-dimensional observations on regular grids or at irregularly distributed locations.

## Main capabilities

- Unimodal GSG and bimodal GSG-MIX stochastic characterization.
- One-dimensional spatial profiles or temporal series with regular or irregular sampling.
- Two-dimensional spatial fields on regular grids or at irregularly distributed locations.
- Joint analysis of variable and lag-dependent increment statistics.
- Method-of-moments-based parameter estimation `MOM_A` and `MOM_B`.
- Sequential Bayesian classification for GSG-MIX workflows.
- Interactive notebook workflows and direct Python execution.
- Export of figures, CSV tables, and analysis metadata.

![GSGxSCALES workflow](docs/workflow_preview.gif)

## Installation

Clone the repository:

```bash
git clone https://github.com/francesc0P/GSGxSCALES.git
cd GSGxSCALES
```

Alternatively, select **Code → Download ZIP** on GitHub, extract the archive, and open a terminal window in the repository directory.

### Installation with Python `venv`

This installation requires Python 3.12. If you do not have Python, see [`docs/INSTALLATION.md`](docs/INSTALLATION.md) for beginners Python setup, platform-specific alternatives, dependency constraints, and troubleshooting.

**macOS / Linux**
```bash
python3.12 -m venv GSGxSCALES_env
source GSGxSCALES_env/bin/activate
python -m pip install --upgrade pip
python -m pip install .
```

**Windows Command Prompt**

```bat
py -3.12 -m venv GSGxSCALES_env
GSGxSCALES_env\Scripts\activate.bat
python -m pip install --upgrade pip
python -m pip install .
```

**Windows PowerShell**

```powershell
py -3.12 -m venv GSGxSCALES_env
GSGxSCALES_env\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install .
```

### Installation with Conda

For users with Conda available through major distributions, run from the repository root:

```bash
conda env create --file environment.yml
conda activate GSGxSCALES_env
```

## Quick start

### Notebook workflow

With the selected environment active, run from the repository root:

```bash
python -m notebook
```

Open `notebooks/` and select the workflow matching the model and input dimensionality. Run the cells sequentially from top to bottom using the **Run** button (or **Shift+Enter**), completing any interactive selection before continuing.

### Programmatic workflow

The same workflows can be executed directly from Python:

```python
from gsgscales import GSG, GSGMIX
```

Complete examples are provided in:

- [`examples/gsg_example.py`](examples/gsg_example.py)
- [`examples/gsg_mix_example.py`](examples/gsg_mix_example.py)

Run them from the repository root with:

```bash
python examples/gsg_example.py
python examples/gsg_mix_example.py
```

## Workflows

The GSG workflows analyze one component through variable and increment statistics. The GSG-MIX workflows first classify observations into two components, then analyze bimodal data, classified components, and ensuing indicator random variable.

| Notebook | Purpose |
| --- | --- |
| [`notebooks/GSG_2D.ipynb`](notebooks/GSG_2D.ipynb) | Apply the unimodal GSG model to characterize statistics of observations distributed on 2D regular grids or at irregularly distributed locations. |
| [`notebooks/GSG_MIX_2D.ipynb`](notebooks/GSG_MIX_2D.ipynb) | Classify observations distributed on 2D regular grids or at irregularly distributed locations in two modes, then characterize ensuing statistics via the GSG-MIX model. |
| [`notebooks/GSG_1D.ipynb`](notebooks/GSG_1D.ipynb) | Apply the unimodal GSG model to characterize statistics of observations distributed on a regularly or irregularly spaced 1D spatial profile or temporal series. |
| [`notebooks/GSG_MIX_1D.ipynb`](notebooks/GSG_MIX_1D.ipynb) | Classify observations distributed on regularly or irregularly spaced 1D spatial profile or temporal series in two modes, then characterize ensuing statistics via the GSG-MIX model. |

## Input and output

### Input formats

- 2D workflows use a headerless `x,y,z` table, where `z` is the observed value. CSV, whitespace-delimited text, and conventional `.xyz` files are supported.
- 1D workflows use a headerless `x,y` table. The `x` coordinate can represent distance along a spatial profile or time in a temporal series.

Commas, semicolons, and whitespace separators are detected automatically.

### Output organization

Notebook results are written under:

```text
results/<workflow>/<run_name>/
```

where `<workflow>` is `gsg_2d`, `gsg_mix_2d`, `gsg_1d`, or `gsg_mix_1d`.

The programmatic examples write CSV tables under `results/<example_name>/tables/` and also generate `analysis_metadata.json`.

## Documentation

- [Installation details and troubleshooting](docs/INSTALLATION.md)
- [Software architecture and Python interface](docs/ARCHITECTURE.md)
- [Executable programmatic examples](examples/)

## Citation

If you use GSGxSCALES in your research, please cite the software as

> Francesco Pierini (2026). *GSGxSCALES: Generalized sub-Gaussian Modeling across Scales*
> (Version 1.0). GitHub.
> https://github.com/francesc0P/GSGxSCALES

using the metadata provided in [`CITATION.cff`](CITATION.cff).

## License

GSGxSCALES is distributed under the MIT License. See [`LICENSE`](LICENSE) for details.

## Acknowledgements

This repository was developed within the [MIPORE](https://www.mipore.polimi.it) group (Porous Media Across Scales @Polimi; [LinkedIn](https://www.linkedin.com/in/mipore-porous-media-across-scales-at-polimi-b00a542ba/)) at the [Department of Civil and Environmental Engineering](https://www.dica.polimi.it/it/), [Politecnico di Milano](https://www.polimi.it/en/). It builds on baseline algorithmic implementations originally developed by [Dr. Chiara Recalcati](https://orcid.org/0000-0003-4134-3782) during her [PhD work](https://hdl.handle.net/20.500.14242/206284).
