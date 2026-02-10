# R Reference Scripts

This directory contains R scripts from the original analysis to be translated to Python.

## Example Scripts

### `example_correlation_analysis.R`

A template R script demonstrating typical patterns for:
- Correlation matrix computation
- Identifying correlations with target variable
- Baseline model training
- Adding interaction terms
- Model comparison

**To run:**
```bash
cd reference/r_scripts
Rscript example_correlation_analysis.R
```

## Adding Your R Scripts

1. **Place original R scripts here**
   - Use descriptive filenames
   - Include comments explaining the analysis

2. **Document R package dependencies**
   - List required R packages at the top of each script
   - Note any special installation requirements

3. **Generate output files**
   - Save analysis outputs to `../r_outputs/` for comparison
   - Use consistent filenames (e.g., `correlation_matrix.csv`)

## Translation Guidelines

When translating these R scripts to Python:

### Data Structures
- R data.frame → pandas DataFrame
- R vector → numpy array or pandas Series
- R list → Python dict or list

### Common Function Mappings
| R | Python |
|---|--------|
| `cor(data)` | `data.corr()` |
| `lm(y ~ x1 + x2)` | `LinearRegression()` |
| `summary(model)` | `statsmodels.OLS().fit().summary()` |
| `predict(model, newdata)` | `model.predict(X)` |
| `read.csv()` | `pd.read_csv()` |
| `write.csv()` | `df.to_csv()` |

### Formula Syntax
R's formula syntax is powerful but requires translation:

```r
# R
model <- lm(y ~ x1 + x2 + x1:x2, data=df)
```

```python
# Python Option 1: Manual
df['x1_x_x2'] = df['x1'] * df['x2']
model = LinearRegression()
model.fit(df[['x1', 'x2', 'x1_x_x2']], df['y'])

# Python Option 2: Using patsy
import patsy
y, X = patsy.dmatrices('y ~ x1 + x2 + x1:x2', data=df)
```

### Statistical Tests
Use `scipy.stats` for statistical tests:

```r
# R
cor.test(x, y)
t.test(x, y)
```

```python
# Python
from scipy.stats import pearsonr, ttest_ind
pearsonr(x, y)
ttest_ind(x, y)
```

## Validation

After translating R scripts to Python:

1. Run both R and Python versions
2. Compare outputs using `utils/validation.py`:

```python
from utils.validation import compare_results

compare_results(
    r_output='reference/r_outputs/correlation_matrix.csv',
    py_output='analysis/results/correlation_matrix.csv',
    tolerance=1e-10
)
```

3. Document any differences in `docs/translation_notes.md`
