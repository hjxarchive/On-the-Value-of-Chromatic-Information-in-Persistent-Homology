# On the Value of Chromatic Information in Persistent Homology

**Juyoung Cho, Woojin Kim and Hanjin Tak**

This repository provides code for reproducing the experiments in *On the Value of Chromatic Information in Persistent Homology*.

## Required software and installation

The experiments use **Python 3.13.15**. The packages and versions needed to set up this environment are listed in [`requirements.txt`](requirements.txt) (a **C++17 compiler** is additionally required only for generating new simulated patterns).

Notebook 04 optionally uses a C compiler (`clang` by default, configurable via `CC`) on macOS/Linux to accelerate SMP/QM9 regression; it uses SciPy when this acceleration is unavailable.

Install **Python 3.13.15** before running the commands below. On Windows, ensure that the Python launcher (`py`) is also installed.

The following commands create a virtual environment and install the required packages. Run the commands for your operating system in the folder containing `requirements.txt`.

**macOS / Linux**

```bash
python3.13 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

**Windows (PowerShell or Command Prompt)**

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Use the same Python environment for all notebooks.

## Reproducing the experiments

Download the external benchmark datasets following the instructions at the beginning of [Notebook 00](Notebook/00_inputs.ipynb#Benchmarks), then run Notebooks 00–06 in order with the default settings.

| Notebook | Outputs |
| --- | --- |
| [00 — Data preparation](Notebook/00_inputs.ipynb) | Data preprocessing and computation of persistence diagrams and persistence images |
| [01 — §3.1](Notebook/01_section_3_1.ipynb) | RF and HC-based classification, Table 1 |
| [02 — §3.2](Notebook/02_section_3_2.ipynb) | Per-class error analysis, Table 2 and figure examples |
| [03 — §3.3](Notebook/03_section_3_3.ipynb) | Class separability measures, Tables 3–4 |
| [04 — §3.4](Notebook/04_section_3_4.ipynb) | Real-world benchmark results, Table 5 |
| [05 — Appendix B](Notebook/05_appendix.ipynb) | Appendix results, Tables 7, 10, and 11 |
| [06 — Figures](Notebook/06_paper_figures.ipynb) | Figures 1–3 |

The notebooks automatically create the run directories under `runs/reproduction/`, grouped into `preprocessed_data/`, `main/` and `appendix/`. Tables and figures are saved within the corresponding `main/` or `appendix/` folder.

The [`generate_patterns.ipynb`](Notebook/generate_patterns.ipynb) notebook lets you run and inspect the pattern-generation procedure for Bi-512.

## Citation and license

When using this code or Bi-512, cite *On the Value of Chromatic Information in Persistent Homology* by Juyoung Cho, Woojin Kim and Hanjin Tak.

See [LICENSE](LICENSE) for the code license and third-party attribution notices.
