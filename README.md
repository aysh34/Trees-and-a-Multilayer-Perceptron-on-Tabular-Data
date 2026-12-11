# Trees and a Multilayer Perceptron on Tabular Data

A small-scale, partial reproduction of Grinsztajn, Oyallon and Varoquaux (NeurIPS 2022), "Why do tree-based models still outperform deep learning on typical tabular data?"

Paper: https://papers.neurips.cc/paper_files/paper/2022/file/0378c7692da36807bdec87ab043cdadc-Paper-Datasets_and_Benchmarks.pdf

## What this is

10 of the paper's 45 datasets, 4 models, no tuning in the first part, then tuning in the second part. It is not a full reproduction of the paper. The paper used about 20,000 compute hours. This work runs in about 30 minutes.

## File

`Tabular_ML_Full_Experiment.ipynb` — one notebook, Phases 0 to 5.

## Method

- Split: 60/20/20, stratified, seed 42
- Models: XGBoost, LightGBM, RandomForest, MLP
- Phase 4: Optuna tuning, 20 trials per model per dataset, same budget for all, refit on 3 seeds (42, 1, 2)
- Phase 5: sigmoid and isotonic calibration, and MAPIE conformal prediction at 90%

## Datasets

| Dataset | OpenML ID | Rows | Features | Classes |
|---|---|---:|---:|---:|
| credit-g | 31 | 1000 | 20 | 2 |
| kr-vs-kp | 3 | 3196 | 36 | 2 |
| cmc | 23 | 1473 | 9 | 3 |
| segment | 36 | 2310 | 19 | 7 |
| optdigits | 28 | 5620 | 64 | 10 |
| pendigits | 32 | 10992 | 16 | 10 |
| spambase | 44 | 4601 | 57 | 2 |
| splice | 46 | 3190 | 60 | 3 |
| phoneme | 1489 | 5404 | 5 | 2 |
| wall-robot-navigation | 1497 | 5456 | 24 | 4 |

## Results

### Untuned accuracy, Phase 2

| Model | Mean accuracy |
|---|---:|
| LightGBM | 0.9080 |
| RandomForest | 0.9060 |
| XGBoost | 0.9045 |
| MLP | 0.8923 |

Trees win 8 of 10 datasets. MLP wins optdigits and pendigits only.

### Tuned accuracy, Phase 4

| Model | Accuracy | Macro-F1 | Balanced accuracy |
|---|---:|---:|---:|
| XGBoost | 0.9104 | 0.8957 | 0.8951 |
| RandomForest | 0.9099 | 0.8930 | 0.8899 |
| LightGBM | 0.9063 | 0.8933 | 0.8926 |
| MLP | 0.8884 | 0.8759 | 0.8755 |

Tuning did not change the ranking.

### Calibration, Phase 5

Mean ECE, lower is better.

| Model | Before | Sigmoid | Isotonic |
|---|---:|---:|---:|
| XGBoost | 0.019 | 0.025 | 0.021 |
| LightGBM | 0.031 | 0.028 | 0.019 |
| RandomForest | 0.089 | 0.027 | 0.014 |
| MLP | 0.058 | 0.030 | 0.029 |

Mean Brier, lower is better.

| Model | Before | Sigmoid | Isotonic |
|---|---:|---:|---:|
| XGBoost | 0.123 | 0.126 | 0.127 |
| LightGBM | 0.126 | 0.126 | 0.126 |
| RandomForest | 0.145 | 0.122 | 0.125 |
| MLP | 0.170 | 0.154 | 0.154 |

Isotonic calibration fixes RandomForest most.

### MAPIE conformal, Phase 5

90% prediction sets.

| Model | Coverage | Mean set size |
|---|---:|---:|
| XGBoost | 0.958 | 1.23 |
| LightGBM | 0.953 | 1.21 |
| RandomForest | 0.961 | 1.39 |
| MLP | 0.945 | 1.22 |

## How to run

Open the notebook in Google Colab and run all cells. The notebook installs optuna and mapie at the start of Phases 4 and 5.

## Limits

- 10 datasets, not 45
- 4 models
- 20 tuning trials per model
- Optuna has no fixed seed, so tuned numbers vary slightly between runs. The top three tree models are within 0.004 of each other in all runs.

## Author

Ayesha Saleem, Emerson University Multan
