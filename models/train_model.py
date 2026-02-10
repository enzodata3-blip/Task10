"""
Model training template with evaluation.

This script provides a template for training models with comprehensive
evaluation of training vs test performance.
"""

import sys
import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.ensemble import RandomForestRegressor
import joblib

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from utils.model_evaluation import (
    evaluate_train_test_performance,
    plot_predictions_vs_actual,
    check_overfitting,
    feature_importance_analysis,
    compare_models
)
from utils.correlation_analysis import create_interaction_features


class ModelTrainer:
    """
    Model training and evaluation pipeline.
    """

    def __init__(self, random_state: int = 42):
        """
        Initialize model trainer.

        Args:
            random_state: Random seed for reproducibility
        """
        self.random_state = random_state
        self.scaler = StandardScaler()
        self.model = None
        self.model_name = None
        self.feature_names = None

    def prepare_data(
        self,
        df: pd.DataFrame,
        target_column: str,
        test_size: float = 0.2,
        interaction_pairs: list = None
    ):
        """
        Prepare data for modeling.

        Args:
            df: Input DataFrame
            target_column: Name of target variable
            test_size: Proportion of data for testing
            interaction_pairs: Optional list of (feat1, feat2) tuples

        Returns:
            X_train, X_test, y_train, y_test
        """
        print("\n" + "="*70)
        print("DATA PREPARATION")
        print("="*70)

        # Create interaction features if specified
        if interaction_pairs:
            print(f"\n[1] Creating {len(interaction_pairs)} interaction features...")
            df = create_interaction_features(df, interaction_pairs)

        # Separate features and target
        if target_column not in df.columns:
            raise ValueError(f"Target column '{target_column}' not found")

        X = df.drop(columns=[target_column])
        y = df[target_column]

        # Store feature names
        self.feature_names = X.columns.tolist()

        print(f"\n[2] Dataset shape: {X.shape}")
        print(f"    Features: {X.shape[1]}")
        print(f"    Samples: {X.shape[0]}")

        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=self.random_state
        )

        print(f"\n[3] Train/Test split:")
        print(f"    Training set: {X_train.shape[0]} samples")
        print(f"    Test set: {X_test.shape[0]} samples")

        # Scale features
        print(f"\n[4] Scaling features using StandardScaler...")
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)

        # Convert back to DataFrame to preserve feature names
        X_train_scaled = pd.DataFrame(
            X_train_scaled, columns=X_train.columns, index=X_train.index
        )
        X_test_scaled = pd.DataFrame(
            X_test_scaled, columns=X_test.columns, index=X_test.index
        )

        print("    ✓ Data preparation complete")
        print("="*70 + "\n")

        return X_train_scaled, X_test_scaled, y_train, y_test

    def train_model(
        self,
        X_train: pd.DataFrame,
        y_train: np.ndarray,
        model_type: str = 'linear'
    ):
        """
        Train a model.

        Args:
            X_train: Training features
            y_train: Training target
            model_type: Type of model ('linear', 'ridge', 'lasso', 'random_forest')

        Returns:
            Trained model
        """
        print("\n" + "="*70)
        print("MODEL TRAINING")
        print("="*70)

        # Select model
        models = {
            'linear': LinearRegression(),
            'ridge': Ridge(alpha=1.0, random_state=self.random_state),
            'lasso': Lasso(alpha=1.0, random_state=self.random_state),
            'random_forest': RandomForestRegressor(
                n_estimators=100,
                random_state=self.random_state,
                n_jobs=-1
            )
        }

        if model_type not in models:
            raise ValueError(f"Unknown model type: {model_type}")

        self.model = models[model_type]
        self.model_name = model_type.replace('_', ' ').title()

        print(f"\n[1] Training {self.model_name}...")
        print(f"    Features: {X_train.shape[1]}")
        print(f"    Training samples: {X_train.shape[0]}")

        # Train model
        self.model.fit(X_train, y_train)

        print(f"    ✓ {self.model_name} trained successfully")
        print("="*70 + "\n")

        return self.model

    def evaluate(
        self,
        X_train: pd.DataFrame,
        y_train: np.ndarray,
        X_test: pd.DataFrame,
        y_test: np.ndarray,
        plot_results: bool = True
    ):
        """
        Evaluate model performance.

        Args:
            X_train: Training features
            y_train: Training target
            X_test: Test features
            y_test: Test target
            plot_results: Whether to generate plots

        Returns:
            Dictionary of evaluation results
        """
        if self.model is None:
            raise ValueError("Model not trained yet")

        # Get comprehensive metrics
        metrics_df = evaluate_train_test_performance(
            self.model, X_train, y_train, X_test, y_test, self.model_name
        )

        # Check for overfitting
        train_r2 = metrics_df[metrics_df['Metric'] == 'R2']['Train'].values[0]
        test_r2 = metrics_df[metrics_df['Metric'] == 'R2']['Test'].values[0]
        overfitting_analysis = check_overfitting(train_r2, test_r2, threshold=0.1)

        # Plot predictions if requested
        if plot_results:
            try:
                y_test_pred = self.model.predict(X_test)
                plot_predictions_vs_actual(y_test, y_test_pred, dataset_name="Test")
            except Exception as e:
                print(f"⚠ Could not generate prediction plots: {e}")

        # Feature importance
        try:
            importance_df = feature_importance_analysis(
                self.model, self.feature_names, top_n=15
            )
        except Exception as e:
            print(f"⚠ Could not analyze feature importance: {e}")
            importance_df = None

        return {
            'metrics': metrics_df,
            'overfitting_analysis': overfitting_analysis,
            'feature_importance': importance_df,
            'model_name': self.model_name
        }

    def save_model(self, filepath: str):
        """
        Save trained model to file.

        Args:
            filepath: Path to save model
        """
        if self.model is None:
            raise ValueError("No model to save")

        Path(filepath).parent.mkdir(parents=True, exist_ok=True)

        # Save model and scaler
        joblib.dump({
            'model': self.model,
            'scaler': self.scaler,
            'feature_names': self.feature_names,
            'model_name': self.model_name
        }, filepath)

        print(f"✓ Model saved to {filepath}")

    @staticmethod
    def load_model(filepath: str):
        """
        Load trained model from file.

        Args:
            filepath: Path to saved model

        Returns:
            ModelTrainer instance with loaded model
        """
        saved_data = joblib.load(filepath)

        trainer = ModelTrainer()
        trainer.model = saved_data['model']
        trainer.scaler = saved_data['scaler']
        trainer.feature_names = saved_data['feature_names']
        trainer.model_name = saved_data['model_name']

        print(f"✓ Model loaded from {filepath}")

        return trainer


def main():
    """
    Example usage of model training pipeline.
    """
    print("Model Training Template")
    print("This script requires a dataset to train on.")
    print("\nUsage Example:")
    print("""
from models.train_model import ModelTrainer

# Load your data
df = pd.read_csv('data/processed/your_data.csv')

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
    """)


if __name__ == "__main__":
    main()
