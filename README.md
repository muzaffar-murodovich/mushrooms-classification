# Mushrooms Classification

A machine learning project that classifies mushrooms as **edible** or **poisonous** based on their physical characteristics, using the classic [UCI Mushroom dataset](https://archive.ics.uci.edu/dataset/73/mushroom).

## Dataset

`mushrooms.csv` contains 8,124 mushroom samples described by 22 categorical features (cap shape, cap surface, cap color, odor, gill attributes, stalk attributes, veil type, ring type, spore print color, population, habitat, etc.), plus a `class` label:

- `e` — edible
- `p` — poisonous

## Approach

The analysis and modeling live in `main.ipynb`:

1. **Data cleaning** — inspect the data, handle the `?` placeholder as missing values in `stalk-root`, and drop nulls.
2. **Preprocessing** — encode the target with `LabelEncoder` and the categorical features with `OneHotEncoder`.
3. **Modeling** — train and compare several classifiers:
   - Logistic Regression
   - Decision Tree
   - K-Nearest Neighbors
   - Random Forest
4. **Evaluation** — accuracy, classification reports, confusion matrices, and cross-validation.

## Requirements

Dependencies are managed with [Pipenv](https://pipenv.pypa.io/) and defined in `Pipfile`:

- Python 3.12
- pandas
- numpy
- scikit-learn
- matplotlib
- seaborn

## Setup

```bash
pipenv install
pipenv run jupyter notebook main.ipynb
```

## Project Structure

```
.
├── mushrooms.csv   # Dataset
├── main.ipynb      # Data analysis and model training/evaluation
├── Pipfile          # Project dependencies
└── Pipfile.lock
```
