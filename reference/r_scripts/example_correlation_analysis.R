# Example R Correlation Analysis Script
# This is a template showing typical R patterns for correlation analysis
# and interaction term identification

# Load required libraries
library(stats)

# ============================================================================
# 1. Load and Prepare Data
# ============================================================================

# Example: Load CSV data
# data <- read.csv("../../data/raw/your_data.csv")

# For demonstration, create sample data
set.seed(42)
n <- 100
data <- data.frame(
  x1 = rnorm(n),
  x2 = rnorm(n),
  x3 = rnorm(n)
)

# Create target with some relationships
data$target <- 2.5 * data$x1 + 1.8 * data$x2 + 0.5 * data$x1 * data$x2 + rnorm(n)

# ============================================================================
# 2. Correlation Analysis
# ============================================================================

# Compute correlation matrix
corr_matrix <- cor(data, method = "pearson")
print("Correlation Matrix:")
print(corr_matrix)

# Save correlation matrix for Python comparison
write.csv(corr_matrix, "../../reference/r_outputs/correlation_matrix.csv")

# Identify high correlations with target
target_correlations <- corr_matrix[, "target"]
target_correlations <- sort(abs(target_correlations), decreasing = TRUE)
print("\nCorrelations with target:")
print(target_correlations)

# Save target correlations
write.csv(
  as.data.frame(target_correlations),
  "../../reference/r_outputs/target_correlations.csv"
)

# ============================================================================
# 3. Baseline Model (No Interactions)
# ============================================================================

# Split data (simple 80/20 split)
set.seed(42)
train_idx <- sample(1:nrow(data), size = 0.8 * nrow(data))
train_data <- data[train_idx, ]
test_data <- data[-train_idx, ]

# Fit baseline model
baseline_model <- lm(target ~ x1 + x2 + x3, data = train_data)

# Model summary
print("\n=== Baseline Model Summary ===")
print(summary(baseline_model))

# Predictions
train_pred_baseline <- predict(baseline_model, train_data)
test_pred_baseline <- predict(baseline_model, test_data)

# Calculate R-squared
train_r2_baseline <- summary(baseline_model)$r.squared
test_ss_total <- sum((test_data$target - mean(test_data$target))^2)
test_ss_res <- sum((test_data$target - test_pred_baseline)^2)
test_r2_baseline <- 1 - (test_ss_res / test_ss_total)

cat("\nBaseline Model Performance:\n")
cat("Train R²:", train_r2_baseline, "\n")
cat("Test R²:", test_r2_baseline, "\n")

# ============================================================================
# 4. Enhanced Model (With Interactions)
# ============================================================================

# Add interaction terms
train_data$x1_x_x2 <- train_data$x1 * train_data$x2
test_data$x1_x_x2 <- test_data$x1 * test_data$x2

# Or use formula syntax (R's advantage!)
enhanced_model <- lm(target ~ x1 + x2 + x3 + x1:x2, data = train_data)

print("\n=== Enhanced Model Summary ===")
print(summary(enhanced_model))

# Predictions
train_pred_enhanced <- predict(enhanced_model, train_data)
test_pred_enhanced <- predict(enhanced_model, test_data)

# Calculate R-squared
train_r2_enhanced <- summary(enhanced_model)$r.squared
test_ss_res_enhanced <- sum((test_data$target - test_pred_enhanced)^2)
test_r2_enhanced <- 1 - (test_ss_res_enhanced / test_ss_total)

cat("\nEnhanced Model Performance:\n")
cat("Train R²:", train_r2_enhanced, "\n")
cat("Test R²:", test_r2_enhanced, "\n")

# ============================================================================
# 5. Model Comparison
# ============================================================================

cat("\n=== Model Comparison ===\n")
cat("R² Improvement:", test_r2_enhanced - test_r2_baseline, "\n")

# ANOVA comparison
anova_result <- anova(baseline_model, enhanced_model)
print(anova_result)

# ============================================================================
# 6. Save Results for Python Comparison
# ============================================================================

# Save model metrics
metrics <- data.frame(
  Model = c("Baseline", "Enhanced"),
  Train_R2 = c(train_r2_baseline, train_r2_enhanced),
  Test_R2 = c(test_r2_baseline, test_r2_enhanced)
)

write.csv(metrics, "../../reference/r_outputs/model_metrics.csv", row.names = FALSE)

# Save predictions for comparison
predictions <- data.frame(
  Actual = test_data$target,
  Baseline_Pred = test_pred_baseline,
  Enhanced_Pred = test_pred_enhanced
)

write.csv(predictions, "../../reference/r_outputs/predictions.csv", row.names = FALSE)

cat("\n✓ Analysis complete. Results saved to reference/r_outputs/\n")
