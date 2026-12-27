# Lab 1: Linear Methods

Binary classification of the `Depression` label in the [Student Depression Dataset](https://www.kaggle.com/datasets/hopesb/student-depression-dataset).

## Work completed

- EDA: missing values, distributions, outliers, category frequencies, and correlations.
- Custom preprocessing: data splitting, rare-category grouping, age filtering, one-hot encoding, and standardization. Preprocessing parameters are fitted on training data.
- NumPy implementations of Ridge regression and a gradient-based linear classifier with logistic, hinge, and exponential losses; L1, L2, and Elastic Net regularization.
- Custom classification metrics, hyperparameter search, learning curves, and regularization paths.

## Results

Test metrics after preprocessing corrections:

| Model | Accuracy | F1 |
|---|---:|---:|
| Ridge (λ = 1373) | 0.8494 | 0.8743 |
| Hinge + L2 (λ = 1) | 0.8489 | 0.8740 |
| Logistic + Elastic Net (λ = 1, L1 ratio = 0.25) | 0.8446 | 0.8709 |

Ridge and Hinge + L2 achieved similar performance, with F1 around 0.874.

## Run

Python 3.13. Dependencies are pinned in `requirements.txt`.

```bash
python -m pip install -r requirements.txt
python download.py
python -m notebook main.ipynb
```