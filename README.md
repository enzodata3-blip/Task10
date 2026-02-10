# ML Optimization with Interaction Term Analysis

This project focuses on machine learning optimization through human-guided interaction term analysis, translating and enhancing an R-based statistical model in Python.

## Project Structure

```
.
├── data/
│   ├── raw/          # Original, immutable data
│   ├── interim/      # Intermediate transformed data
│   └── processed/    # Final data ready for modeling
├── models/           # Trained models and model scripts
├── analysis/         # Exploratory and statistical analysis scripts
├── utils/            # Utility functions and helpers
├── tests/            # Unit tests
└── CLAUDE.md         # Development guidelines for Claude Code
```

## Philosophy

Machine learning models reach equilibrium on their own, but require human guidance to achieve optimal performance. This project emphasizes:

- Using correlation matrices to identify interaction terms
- Statistical rigor in feature selection
- Robust performance on test data over training accuracy
- Interpretability and explainability of model decisions

## Reference

Original R implementation: https://github.com/bedatadriven/renjin
