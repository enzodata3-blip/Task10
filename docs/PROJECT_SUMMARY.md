# Project Summary: ML Optimization with Interaction Terms

## Project Status: ✓ Initial Setup Complete

This document summarizes the project structure and provides guidance for next steps.

---

## Overview

This project translates and enhances an R-based statistical analysis in Python, focusing on:
- **Correlation analysis** to identify potential interaction terms
- **Model optimization** through human-guided feature engineering
- **Robust evaluation** comparing training and test performance

**Reference Implementation**: https://github.com/bedatadriven/renjin (R interpreter)

---

## Project Structure

```
model_a/
├── analysis/                    # Analysis scripts
│   ├── __init__.py
│   ├── correlation_study.py            # Correlation analysis workflow
│   └── complete_workflow_example.py    # Full end-to-end example
│
├── data/                        # Data directories
│   ├── raw/                    # Original data (place data here)
│   ├── interim/                # Intermediate processing
│   └── processed/              # Clean data for modeling
│
├── docs/                        # Documentation
│   ├── PROJECT_SUMMARY.md      # This file
│   └── RENJIN_REFERENCE.md     # R-to-Python translation guide
│
├── models/                      # Model training
│   ├── __init__.py
│   ├── train_model.py          # Model training pipeline
│   └── saved_models/           # Saved trained models
│
├── reference/                   # R reference materials
│   ├── r_scripts/              # Original R scripts
│   │   ├── example_correlation_analysis.R
│   │   └── README.md
│   ├── r_outputs/              # R analysis outputs (for validation)
│   └── README.md
│
├── tests/                       # Unit tests
│   └── __init__.py
│
├── utils/                       # Utility functions
│   ├── __init__.py
│   ├── correlation_analysis.py # Correlation utilities
│   ├── model_evaluation.py     # Evaluation metrics
│   └── validation.py           # R vs Python comparison
│
├── .gitignore                   # Git ignore rules
├── CLAUDE.md                    # Claude Code development guide
├── environment.yml              # Conda environment
├── Makefile                     # Common commands
├── QUICKSTART.md                # Quick start guide
├── README.md                    # Project README
├── requirements.txt             # Python dependencies
├── requirements-dev.txt         # Development dependencies
└── setup.py                     # Package setup
```

---

## Setup Instructions

### 1. Environment Setup

```bash
# Create and activate virtual environment
python3 -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# For development
pip install -r requirements-dev.txt
```

Or using make:
```bash
make install      # Production dependencies
make install-dev  # Development dependencies
```

### 2. Verify Installation

```bash
python3 -c "import pandas, numpy, sklearn; print('✓ All packages installed')"
```

---

## Key Components

### Correlation Analysis (`utils/correlation_analysis.py`)

Functions for identifying interaction terms:
- `compute_correlation_matrix()` - Calculate correlations
- `identify_target_correlations()` - Find features correlated with target
- `suggest_interaction_terms()` - Recommend interaction pairs
- `create_interaction_features()` - Generate interaction columns

### Model Evaluation (`utils/model_evaluation.py`)

Functions for robust model assessment:
- `evaluate_train_test_performance()` - Compare train/test metrics
- `check_overfitting()` - Detect overfitting
- `feature_importance_analysis()` - Analyze feature contributions
- `plot_predictions_vs_actual()` - Visualize predictions

### Model Training (`models/train_model.py`)

Complete training pipeline:
- `ModelTrainer` class with `.prepare_data()`, `.train_model()`, `.evaluate()`
- Support for multiple model types (linear, ridge, lasso, random_forest)
- Automatic scaling and feature engineering
- Model persistence (save/load)

### Validation (`utils/validation.py`)

R-Python comparison utilities:
- `compare_results()` - Compare CSV outputs
- `validate_correlation_matrix()` - Check matrix properties
- `compare_model_metrics()` - Verify model metrics match

---

## Workflow

### Step 1: Data Preparation
```python
import pandas as pd

# Load your data
df = pd.read_csv('data/raw/your_data.csv')

# Basic preprocessing
df = df.dropna()  # Handle missing values
# Save to processed
df.to_csv('data/processed/clean_data.csv', index=False)
```

### Step 2: Correlation Analysis
```python
from analysis.correlation_study import analyze_correlations

results = analyze_correlations(df, target_column='target')

# Review suggested interactions in:
# analysis/results/suggested_interactions.csv
```

### Step 3: Train Baseline Model
```python
from models.train_model import ModelTrainer

trainer = ModelTrainer(random_state=42)
X_train, X_test, y_train, y_test = trainer.prepare_data(
    df, target_column='target', test_size=0.2
)
trainer.train_model(X_train, y_train, model_type='linear')
baseline_results = trainer.evaluate(X_train, y_train, X_test, y_test)
```

### Step 4: Train Enhanced Model with Interactions
```python
# Define interaction pairs from correlation analysis
interactions = [('feature1', 'feature2'), ('feature3', 'feature4')]

trainer_enhanced = ModelTrainer(random_state=42)
X_train, X_test, y_train, y_test = trainer_enhanced.prepare_data(
    df, target_column='target', interaction_pairs=interactions
)
trainer_enhanced.train_model(X_train, y_train, model_type='linear')
enhanced_results = trainer_enhanced.evaluate(X_train, y_train, X_test, y_test)
```

### Step 5: Compare Performance
```python
print(f"Baseline R²: {baseline_results['metrics']['Test_R2']}")
print(f"Enhanced R²: {enhanced_results['metrics']['Test_R2']}")
```

**Or use the complete workflow:**
```python
from analysis.complete_workflow_example import run_complete_workflow

results = run_complete_workflow(
    df, target_column='target', use_interactions=True
)
```

---

## R-to-Python Translation

### If You Have R Scripts

1. **Place R scripts** in `reference/r_scripts/`
2. **Run R analysis** and save outputs to `reference/r_outputs/`
3. **Translate to Python** using the utilities in this project
4. **Validate results** using `utils/validation.py`

See `docs/RENJIN_REFERENCE.md` for detailed translation guidelines.

### Example R Script

An example R correlation analysis script is provided:
```bash
cd reference/r_scripts
Rscript example_correlation_analysis.R
```

### Validation Example
```python
from utils.validation import compare_results

compare_results(
    r_output='reference/r_outputs/correlation_matrix.csv',
    py_output='analysis/results/correlation_matrix.csv',
    tolerance=1e-10
)
```

---

## Common Commands

```bash
# Development
make install-dev    # Install all dependencies
make test           # Run tests
make lint           # Check code quality
make format         # Format code with black
make clean          # Clean generated files

# Help
make help           # Show all available commands
```

---

## Next Steps

### Immediate Tasks

1. **Add Your Data**
   - Place data files in `data/raw/` or `data/processed/`
   - Update `.gitignore` if needed for sensitive data

2. **Run Example Analysis**
   ```python
   # Create sample data or use your own
   import pandas as pd
   from analysis.complete_workflow_example import run_complete_workflow

   df = pd.read_csv('data/processed/your_data.csv')
   results = run_complete_workflow(df, target_column='target')
   ```

3. **Translate R Scripts** (if available)
   - Place R scripts in `reference/r_scripts/`
   - Follow translation guide in `docs/RENJIN_REFERENCE.md`
   - Validate outputs using `utils/validation.py`

### Development Tasks

- [ ] Add unit tests in `tests/`
- [ ] Create Jupyter notebooks for exploratory analysis
- [ ] Add more model types (XGBoost, Neural Networks)
- [ ] Implement cross-validation
- [ ] Add feature selection algorithms
- [ ] Create visualization dashboard

---

## Key Principles

As documented in `CLAUDE.md`:

1. **Statistical Rigor**: Every interaction term needs statistical justification
2. **Human Guidance**: Use correlation analysis to guide feature engineering
3. **Robust Performance**: Test set performance matters more than training
4. **Interpretability**: Prefer explainable models over black boxes
5. **Translation Accuracy**: Verify Python results match R outputs

---

## Documentation

- **CLAUDE.md** - Development guidelines for Claude Code
- **QUICKSTART.md** - Quick start guide
- **README.md** - Project overview
- **docs/RENJIN_REFERENCE.md** - R-to-Python translation guide
- **docs/PROJECT_SUMMARY.md** - This file

---

## Support

For questions or issues:
1. Check existing documentation
2. Review example scripts in `analysis/`
3. Consult R translation guide in `docs/RENJIN_REFERENCE.md`

---

## License

[Add your license here]

---

**Project Initialized**: February 2026
**Status**: Ready for development
