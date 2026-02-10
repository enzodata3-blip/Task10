# Renjin Reference Analysis

## Overview

**Renjin** (https://github.com/bedatadriven/renjin) is a JVM-based interpreter for the R programming language. It is not a specific statistical analysis project, but rather an infrastructure that allows R code to run on the Java Virtual Machine.

## What is Renjin?

Renjin is a modern R interpreter that:
- Runs R code on the Java Virtual Machine (JVM)
- Serves as a drop-in replacement for GNU R
- Offers better integration with Java applications
- Provides performance optimization through JVM compilation
- Enables platform-independent execution

## Relevance to This Project

### Why This Reference Matters

The reference to Renjin in our project context likely indicates:

1. **R Script Translation**: We are translating existing R statistical analysis code to Python
2. **Statistical Computing**: The original analysis uses R's statistical capabilities
3. **Reproducibility**: We need to replicate R statistical methods in Python

### Key R Features to Translate

Based on R's statistical computing capabilities and our project goals, the following R features are commonly used in ML optimization and need Python equivalents:

#### 1. Correlation Analysis
```r
# R code
cor(data, method="pearson")  # → pandas.DataFrame.corr()
cor.test(x, y)               # → scipy.stats.pearsonr()
```

#### 2. Linear Models with Interaction Terms
```r
# R code
model <- lm(y ~ x1 + x2 + x1:x2, data=df)
# Python equivalent
from sklearn.linear_model import LinearRegression
# Create interaction term: x1_x_x2 = x1 * x2
```

#### 3. Statistical Tests
```r
# R code
t.test(x, y)          # → scipy.stats.ttest_ind()
summary(model)        # → statsmodels.regression.linear_model.OLS
anova(model)          # → statsmodels.stats.anova
```

#### 4. Data Manipulation
```r
# R code
df %>% select() %>% filter()  # → pandas operations
aggregate()                    # → pandas.groupby()
merge()                        # → pandas.merge()
```

## R-to-Python Translation Guide

### Statistical Functions Mapping

| R Function | Python Equivalent | Library |
|------------|------------------|---------|
| `cor()` | `DataFrame.corr()` | pandas |
| `lm()` | `LinearRegression()` or `OLS()` | sklearn / statsmodels |
| `glm()` | Various GLM classes | statsmodels |
| `summary()` | `.summary()` method | statsmodels |
| `predict()` | `.predict()` | sklearn |
| `anova()` | `anova_lm()` | statsmodels |
| `plot()` | `plt.plot()` | matplotlib |

### Formula Syntax Translation

R uses formula syntax for models:
```r
# R formula syntax
y ~ x1 + x2 + x1:x2
```

Python options:
```python
# Option 1: Manual feature engineering
df['x1_x_x2'] = df['x1'] * df['x2']

# Option 2: Using patsy (R-style formulas)
import patsy
y, X = patsy.dmatrices('y ~ x1 + x2 + x1:x2', data=df)

# Option 3: sklearn PolynomialFeatures
from sklearn.preprocessing import PolynomialFeatures
```

## Common R Analysis Patterns

### Pattern 1: Correlation-Based Feature Selection
```r
# R approach
corr_matrix <- cor(data)
high_corr <- findCorrelation(corr_matrix, cutoff=0.7)
```

**Python implementation**: See `utils/correlation_analysis.py`

### Pattern 2: Model Comparison
```r
# R approach
model1 <- lm(y ~ x1 + x2)
model2 <- lm(y ~ x1 + x2 + x1:x2)
anova(model1, model2)
```

**Python implementation**: See `models/train_model.py` and `utils/model_evaluation.py`

### Pattern 3: Cross-Validation
```r
# R approach (using caret)
train_control <- trainControl(method="cv", number=10)
model <- train(y ~ ., data=df, method="lm", trControl=train_control)
```

**Python implementation**:
```python
from sklearn.model_selection import cross_val_score
scores = cross_val_score(model, X, y, cv=10)
```

## Best Practices for Translation

### 1. Verify Numerical Equivalence
When translating R to Python, verify that results match:
```python
# Compare correlation matrices
r_corr = ...  # from R output
py_corr = df.corr()
np.allclose(r_corr, py_corr, atol=1e-10)
```

### 2. Handle Missing Data Consistently
R and Python handle NA/NaN differently:
```r
# R
na.omit(data)
```
```python
# Python
df.dropna()
```

### 3. Maintain Statistical Rigor
- Use the same significance levels (α = 0.05 typically)
- Apply the same multiple comparison corrections
- Use identical train/test splits (set random seeds)

### 4. Document Differences
If exact replication is not possible, document:
- Algorithm differences
- Default parameter differences
- Numerical precision differences

## Resources

### R Statistical Computing
- R Documentation: https://www.r-project.org/
- R Formulas: https://www.datacamp.com/tutorial/r-formula-tutorial

### Python Statistical Libraries
- pandas: https://pandas.pydata.org/
- scipy.stats: https://docs.scipy.org/doc/scipy/reference/stats.html
- statsmodels: https://www.statsmodels.org/
- scikit-learn: https://scikit-learn.org/

## Next Steps for Translation

1. **Obtain Original R Scripts**: If available, place them in `reference/r_scripts/`
2. **Identify Key Analyses**: Document which R analyses need translation
3. **Create Translation Tests**: Verify Python implementations match R outputs
4. **Document Assumptions**: Note any statistical assumptions or differences

## Notes

Since Renjin is an R interpreter framework rather than a specific analysis, the actual R code being translated may come from:
- R scripts used in the original study
- R packages for statistical analysis
- Custom R functions for correlation/interaction analysis

**Action Required**: Locate the specific R analysis scripts that need to be translated.
