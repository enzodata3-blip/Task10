# Quick Start Guide

## Environment Setup

### Option 1: Using pip (Recommended)

```bash
# Create virtual environment
python3 -m venv venv

# Activate virtual environment
# On macOS/Linux:
source venv/bin/activate
# On Windows:
# venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# For development (includes testing tools)
pip install -r requirements-dev.txt
```

### Option 2: Using conda

```bash
# Create conda environment from file
conda env create -f environment.yml

# Activate environment
conda activate ml-optimization
```

### Option 3: Using make (if available)

```bash
# Install dependencies
make install

# Install development dependencies
make install-dev
```

## Verify Installation

```bash
# Test imports
python3 -c "import pandas as pd, numpy as np, sklearn; print('✓ All packages installed successfully')"

# Run tests (if you installed dev requirements)
pytest tests/ -v
```

## Basic Usage

### 1. Correlation Analysis

```python
import pandas as pd
from analysis.correlation_study import analyze_correlations

# Load your data
df = pd.read_csv('data/processed/your_data.csv')

# Run correlation analysis
results = analyze_correlations(df, target_column='target')
```

### 2. Model Training

```python
from models.train_model import ModelTrainer

# Initialize trainer
trainer = ModelTrainer(random_state=42)

# Prepare data
X_train, X_test, y_train, y_test = trainer.prepare_data(
    df,
    target_column='target',
    test_size=0.2
)

# Train model
trainer.train_model(X_train, y_train, model_type='linear')

# Evaluate
results = trainer.evaluate(X_train, y_train, X_test, y_test)

# Save model
trainer.save_model('models/saved_models/my_model.pkl')
```

### 3. Complete Workflow (Recommended)

```python
from analysis.complete_workflow_example import run_complete_workflow

# Run full workflow: baseline → correlation analysis → enhanced model
results = run_complete_workflow(
    df,
    target_column='target',
    model_type='linear',
    test_size=0.2,
    use_interactions=True
)

# View results
print(f"Baseline R²: {results['comparison']['baseline_r2']:.4f}")
print(f"Enhanced R²: {results['comparison']['enhanced_r2']:.4f}")
print(f"Improvement: {results['comparison']['r2_improvement']:+.4f}")
```

## Project Structure

```
.
├── data/
│   ├── raw/          # Place original data here
│   ├── interim/      # Intermediate processing outputs
│   └── processed/    # Final clean data for modeling
├── models/
│   ├── train_model.py        # Model training pipeline
│   └── saved_models/         # Saved trained models
├── analysis/
│   ├── correlation_study.py          # Correlation analysis
│   └── complete_workflow_example.py  # Full workflow demo
├── utils/
│   ├── correlation_analysis.py  # Correlation utilities
│   └── model_evaluation.py      # Evaluation metrics
└── tests/                       # Unit tests
```

## Common Commands

```bash
# Run tests
make test

# Format code
make format

# Lint code
make lint

# Clean generated files
make clean
```

## Next Steps

1. Place your data in `data/raw/` or `data/processed/`
2. Explore the example scripts in `analysis/`
3. Customize the workflow for your specific use case
4. Read `CLAUDE.md` for development guidelines

## Troubleshooting

### Import Errors
If you get import errors, make sure you're in the project root directory and your virtual environment is activated.

### Missing Dependencies
```bash
pip install --upgrade -r requirements.txt
```

### Python Version
This project requires Python 3.8 or higher:
```bash
python3 --version
```
