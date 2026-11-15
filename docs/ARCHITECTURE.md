# GSGxSCALES architecture

GSGxSCALES separates user-facing workflows from workflow coordination and
model-specific numerical routines. Four Jupyter notebooks provide the
guided interactive interfaces, while the `GSG` and `GSGMIX` classes provide
direct programmatic access to the same modeling workflows. Dedicated backend
modules implement GSG and GSG-MIX calculations, increment statistics, and
classification routines.

## Architecture overview

```mermaid
flowchart LR

subgraph U["User-facing interfaces"]
    direction TB
    N["Jupyter notebooks"]
    E["Example / user scripts"]
end

subgraph W["Workflow and interface support"]
    direction TB
    M["models.py<br/>GSG and GSGMIX classes"]
    UI["notebook_ui.py"]
    NS["notebook_support.py"]
    PT["pdf_tables.py"]
end

subgraph B["Model and numerical routines"]
    direction TB
    G["gsg.py"]
    GM["gsg_mix.py"]
    I["increments.py"]
    C["classification.py"]
end

N --> M
E --> M
N --> UI
N --> NS
NS --> PT
M --> PT

M --> G
M --> GM
M --> I

G --> I
GM --> I
GM --> C
```

## User interfaces

### Notebook workflows

Four Jupyter notebooks provide guided interactive workflows for GSG and
GSG-MIX analysis of one- and two-dimensional datasets:

- `notebooks/GSG_1D.ipynb`
- `notebooks/GSG_MIX_1D.ipynb`
- `notebooks/GSG_2D.ipynb`
- `notebooks/GSG_MIX_2D.ipynb`

They combine the package workflow classes with notebook-specific controls,
visualization, and interactive model-selection steps. 

### Programmatic interface

The GSG and GSGMIX classes provide the Python interface

```python
from gsgscales import GSG, GSGMIX
```

Executable scripts included in [`examples/`](../examples/) demonstrate model calibration, lag-dependent analysis, parameter selection, and result export.

## Workflow coordination

The `GSG` and `GSGMIX` classes in `models.py` coordinate the analysis:

1. `fit()` prepares observations and estimates MOM_A parameters. GSG-MIX also classifies observations and estimates parameters for each mode.
2. `GSGMIX.select_lags()` optionally resolves mode-specific lag ranges.
3. `analyze()` computes increment statistics and fits MOM_B parameters at each lag.
4. `finalize()` applies the selected parameter-estimation method and, where applicable, the selected MOM_B averaging ranges.

Both notebook and programmatic interfaces use these stages. Numerical calculations remain in the model-specific modules.

## Main modules

| Module | Responsibility |
| --- | --- |
| `__init__.py` | Package-level imports and version information |
| `models.py` | `GSG` and `GSGMIX` workflow coordination |
| `gsg.py` | GSG model calculation routines and input loaders |
| `gsg_mix.py` | GSG-MIX model calculations and mixture-specific routines |
| `increments.py` | Regular and irregular 1D/2D increment computation and statistics (`numba`-compiled) |
| `classification.py` | Sequential GSG-MIX classification routines (`numba`-compiled) |
| `notebook_ui.py` | Interactive controls and selectors used by the notebooks |

