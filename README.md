# dynsysutils

Framework for dynamical systems modeling, control, ODE and Simscape simulation engines, and scenario-based evaluation/visualization.

## Requirements

- Python >= 3.10 (Python 3.10 required if using MATLAB R2024a Simscape mode)
- PyPI packages: `numpy`, `scipy`, `matplotlib`, `beartype`, `torch`
- Internal repository dependencies:
  - [`areftr/sciutils`](https://github.com/areftr/sciutils)
  - [`areftr/pymatlabutils`](https://github.com/areftr/pymatlabutils) *(required at import time even for ODE-only runs)*

## Installation

Install the dependencies first, then `dynsysutils`:

```bash
pip install numpy scipy matplotlib beartype torch
pip install git+https://github.com/areftr/sciutils.git
pip install git+https://github.com/areftr/pymatlabutils.git
pip install git+https://github.com/areftr/dynsysutils.git
```

Or in editable mode from local clones:

```bash
git clone https://github.com/areftr/sciutils.git
git clone https://github.com/areftr/pymatlabutils.git
git clone https://github.com/areftr/dynsysutils.git

pip install -e ./sciutils
pip install -e ./pymatlabutils
pip install -e ./dynsysutils
```
