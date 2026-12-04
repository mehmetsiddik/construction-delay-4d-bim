# Machine Learning for Task-Level Construction Delay Prediction in 4D BIM

This repository contains the Python workflows and reference outputs for a synthetic task-level benchmark and a separate empirical analysis of 115 tracked construction projects. The synthetic workflow covers delay prediction, out-of-fold TreeSHAP explanations, CPM risk classification and Navisworks-compatible exports. The empirical workflow evaluates duration and finish forecasts using project-grouped cross-validation.

| Location | Contents |
| --- | --- |
| `data/` | Synthetic CSV and instructions for obtaining DSLIB |
| `figures/` | Reference plots, grouped by study |
| `results/` | Reference metrics, predictions, LaTeX tables and BIM exports |
| `src/` | Python code for the synthetic and empirical workflows |
| `Simulation_Study.ipynb` | Jupyter entry point for the synthetic benchmark |
| `Real_Data_Applications.ipynb` | Jupyter entry point for the DSLIB analysis |

## Setup

Use Python 3.12 and run the following from the repository root.

```sh
python -m pip install -r requirements.txt
```

For Jupyter, open the notebooks from the repository root with a Python kernel from the same environment. Install JupyterLab with `python -m pip install jupyterlab` if needed. The notebooks run the same scripts listed below. Running a workflow overwrites its bundled reference outputs.

## Synthetic benchmark

Run `Simulation_Study.ipynb` in order, or run these commands from the repository root.

```sh
python src/synthetic/data/generate_dataset.py
python src/synthetic/models/treeshap.py
python src/synthetic/models/ml_pipeline.py
python src/synthetic/shap_analysis/shap_analysis.py
python src/synthetic/bim/bim_integration.py
python src/synthetic/make_tables.py
```

The training step creates the fold-model checkpoint consumed by the SHAP workflow. The BIM exports are under `results/synthetic/bim/`. The example uses an illustrative schedule network and exports files for import into Navisworks. The optional IFC and Navisworks adapters require their own runtime environments.

## Empirical analysis

Download DSLIB 3.4 from the [DSLIB releases page](https://github.com/MarioVanhoucke/DSLIB-Dynamic-Scheduling-Empirical-Project-Library/releases) and extract it locally. Use the directory containing `DSLIB_Analysis_Sheet.xlsx` as the input path. The raw DSLIB files and the parsed activity-level inputs are obtained locally.

Run `Real_Data_Applications.ipynb` in order, or run the following. Replace the first command's argument if you extracted DSLIB elsewhere.

```sh
python src/empirical/parse_dslib.py "data/empirical/raw/DSLIB 3.4"
python src/empirical/realdata_analysis.py
python src/empirical/dynamic_analysis.py
python src/empirical/fig_real_cv.py
python src/empirical/make_real_tables.py
```

The empirical figures and tables are written to `figures/empirical/` and `results/empirical/`. When using DSLIB, cite Batselier and Vanhoucke (2015) and follow the source repository's data-use terms.
