"""
Entry point for the ML optimization pipeline.

Usage:
    python run_optimization.py
    python run_optimization.py --max-interactions 15
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from analysis.interaction_optimizer import run


def parse_args():
    parser = argparse.ArgumentParser(
        description="Human-guided ML optimization with interaction terms"
    )
    parser.add_argument(
        "--max-interactions",
        type=int,
        default=10,
        help="Maximum number of interaction-term candidates to evaluate (default: 10)",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Suppress verbose step-by-step output",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    summary = run(
        max_interactions=args.max_interactions,
        verbose=not args.quiet,
    )

    accepted = summary["accepted_terms"]
    if accepted:
        print(f"Pipeline complete. {len(accepted)} interaction term(s) accepted.")
        print("Results saved to results/")
    else:
        print("Pipeline complete. No interaction terms improved the model.")
