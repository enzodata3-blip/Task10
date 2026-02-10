# Reference Materials

This directory contains reference materials from the original R implementation.

## Directory Structure

```
reference/
├── r_scripts/     # Original R scripts to be translated
├── r_outputs/     # Output files from R analysis (for comparison)
└── README.md      # This file
```

## Usage

### Storing R Scripts

Place original R analysis scripts in `r_scripts/`:
- Use descriptive filenames (e.g., `correlation_analysis.R`, `model_training.R`)
- Include comments about the script's purpose
- Note any special R packages required

### Storing R Outputs

Save R analysis outputs in `r_outputs/` for validation:
- Correlation matrices: `correlation_matrix.csv`
- Model summaries: `model_summary.txt`
- Predictions: `predictions.csv`
- Plots: `plot_*.png`

## Comparing R and Python Results

Use the validation utilities to ensure Python implementation matches R:

```python
from utils.validation import compare_results

# Compare correlation matrices
compare_results(
    r_output='reference/r_outputs/correlation_matrix.csv',
    py_output='analysis/results/correlation_matrix.csv',
    tolerance=1e-10
)
```

## Translation Checklist

When translating R scripts to Python:

- [ ] Document R script purpose and approach
- [ ] Identify required R packages and their Python equivalents
- [ ] Note any R-specific functions that need custom implementation
- [ ] Save R outputs for comparison testing
- [ ] Verify Python results match R results within tolerance
- [ ] Document any intentional differences or improvements

## Getting R Outputs

If you have R installed:

```bash
# Run R script and save outputs
Rscript reference/r_scripts/your_script.R
```

## Notes

- Ensure consistent random seeds for reproducibility
- Use the same data preprocessing steps
- Document any differences in algorithm implementations
