# MHD SparseWave Inverse

Reproducible Python implementation for *Physics-Informed Identification of Magnetic Strength and Shear-Layer Thickness from Sparse Wave Observations* by Mohammed Ali Shaik, Abdul Rahim and Ayesha Sultana.

The study generates synthetic growing-mode frequencies for a stratified magnetohydrodynamic shear layer, checks two independent discretizations, and estimates field strength and shear-layer thickness from sparse observations.

## Reproduce the calculations

Use Python 3.12. From the repository root, create a virtual environment and run:

```sh
python -m venv .venv
.venv/bin/python -m pip install -r code/requirements.txt
.venv/bin/python code/run_study.py
```

For Windows PowerShell commands, stage descriptions, seeds and result locations, see [execution steps](code/steps_to_execute.txt). All numerical inputs are generated locally. The runner produces the case-level tables, figures, stage logs and a run manifest in `results/`. The five Extended Data figures can be redrawn from those tables by running `python code/plot_extended_results.py` with the same environment.
