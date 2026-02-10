"""
Tests for src/model_evaluator.py
"""

import numpy as np
import pandas as pd
import pytest

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.model_evaluator import regression_metrics, overfitting_report


# ------------------------------------------------------------------ #
# regression_metrics                                                  #
# ------------------------------------------------------------------ #

def test_perfect_prediction():
    y = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    m = regression_metrics(y, y, label="Test")
    assert m["R2"] == pytest.approx(1.0, abs=1e-6)
    assert m["RMSE"] == pytest.approx(0.0, abs=1e-6)
    assert m["MAE"] == pytest.approx(0.0, abs=1e-6)


def test_constant_prediction_r2():
    y_true = np.array([1.0, 2.0, 3.0])
    y_pred = np.full(3, y_true.mean())
    m = regression_metrics(y_true, y_pred)
    assert m["R2"] == pytest.approx(0.0, abs=1e-6)


def test_metrics_keys():
    y = np.arange(1, 11, dtype=float)
    m = regression_metrics(y, y + 0.1)
    assert {"R2", "RMSE", "MAE"}.issubset(m.keys())


def test_mape_skipped_when_zero_in_target():
    y_true = np.array([0.0, 1.0, 2.0])
    y_pred = np.array([0.1, 1.0, 2.0])
    m = regression_metrics(y_true, y_pred)
    assert "MAPE_%" not in m


def test_mape_present_when_no_zeros():
    y_true = np.array([1.0, 2.0, 3.0])
    y_pred = np.array([1.1, 2.1, 3.1])
    m = regression_metrics(y_true, y_pred)
    assert "MAPE_%" in m
    assert m["MAPE_%"] > 0


# ------------------------------------------------------------------ #
# overfitting_report                                                  #
# ------------------------------------------------------------------ #

def test_good_fit():
    report = overfitting_report(0.80, 0.79)
    assert report["status"] == "Good Fit"


def test_overfitting_detected():
    report = overfitting_report(0.90, 0.70, threshold=0.05)
    assert report["status"] == "Overfitting"


def test_underfitting_detected():
    # test R² significantly higher than train (unusual but tested for coverage)
    report = overfitting_report(0.60, 0.80, threshold=0.05)
    assert "Underfitting" in report["status"] or "Variance" in report["status"]


def test_report_keys():
    report = overfitting_report(0.85, 0.82)
    assert {"train_r2", "test_r2", "gap", "threshold", "status"}.issubset(report.keys())


def test_gap_calculation():
    report = overfitting_report(0.85, 0.75)
    assert report["gap"] == pytest.approx(0.10, abs=1e-4)
