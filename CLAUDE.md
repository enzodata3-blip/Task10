# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Purpose

Replicate and enhance an R-based statistical/ML study in Python, using **human-guided interaction term analysis** to push the model beyond its natural equilibrium. The human role here is to read the correlation matrix, identify which dropped variables should be reintroduced as interaction terms, and validate that each addition improves robustness rather than just training accuracy.

Reference R runtime: [Renjin (JVM-based R interpreter)](https://github.com/bedatadriven/renjin).

## Pre-work Rules

1. **Translate first**: Any non-English content (variable names, comments, output) must be translated to English before analysis or implementation begins.
2. **Fix before enhancing**: Identify and resolve bugs or statistical errors in the source material before porting or extending it.
3. **Read before editing**: Never propose changes to a file you haven't read. Understand the existing logic before modifying it.

## Workflow: Human-in-the-Loop Optimization

The model runs to its equilibrium. The human (this agent) breaks it out by:

1. **Establish baseline** — train the initial model, record train/test metrics.
2. **Correlation matrix analysis** — generate the full correlation matrix; identify features with meaningful correlation to the target and non-trivial cross-correlations with each other.
3. **Candidate interaction terms** — rank candidate pairs by `|r| > 0.3` to the target, flag multicollinearity risk for pairs with `|r| > 0.8` between themselves.
4. **Selective reintroduction** — add one interaction term at a time; record delta in train AUC/RMSE and test AUC/RMSE.
5. **Robustness gate** — only keep an interaction term if it improves **test** performance without widening the train/test gap by more than ~2-3%.
6. **Iterate** until marginal gains flatten.

## R → Python Translation Mappings

| R | Python |
|---|--------|
| `data.frame` | `pd.DataFrame` |
| `cor()` / `corrplot` | `df.corr()` + `seaborn.heatmap` |
| `lm()` / `glm()` | `statsmodels.formula.api.ols` / `logit` |
| `model.matrix(~ a*b)` | `patsy.dmatrix("a:b")` or manual `df["a_x_b"] = df.a * df.b` |
| `summary(model)` | `model.summary()` |
| `predict()` | `model.predict()` |
| `train/test split` | `sklearn.model_selection.train_test_split(random_state=42)` |

Always fix the random seed (`random_state=42`) for reproducible splits.

## Key Python Dependencies

```bash
pip install pandas numpy scikit-learn statsmodels scipy matplotlib seaborn patsy jupyter
```

## Running the Analysis

```bash
# Interactive exploration
jupyter notebook

# Run a script directly
python <script_name>.py

# Run a single test file
pytest tests/<test_file>.py -v
```

## Statistical Validation Checklist

Before accepting any model change:
- [ ] p-values for new terms are significant (p < 0.05)
- [ ] VIF (Variance Inflation Factor) < 5 for all retained features
- [ ] Test metric improved or held stable
- [ ] Train/test performance gap did not widen meaningfully
- [ ] Residual plots show no obvious pattern

## Project File Conventions

- `data/` — raw and processed datasets
- `notebooks/` — exploratory analysis, correlation matrix work
- `src/` — reusable modules (preprocessing, feature engineering, evaluation)
- `models/` — serialized trained models
- `results/` — metrics logs, comparison tables (R vs Python outputs)

Separate scripts for: data prep, feature engineering, training, and evaluation. Log every experiment run with parameters and results so iterations are traceable.

## Architecture Priority

**Interpretability > raw performance.** Every interaction term must have a statistical justification (correlation, domain logic, or significance test). Prefer a simpler, explainable model that generalizes well over a complex one that only fits training data.
