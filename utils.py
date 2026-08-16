"""Common utility functions used across the experiment."""

import os
import warnings

import matplotlib

from config import RESULTS_DIR


def configure_runtime():
    """Use non-interactive plotting and suppress noisy library warnings."""
    warnings.filterwarnings("ignore")
    matplotlib.use("Agg")


def ensure_results_dir():
    """Create the results directory when it does not already exist."""
    os.makedirs(RESULTS_DIR, exist_ok=True)
    return RESULTS_DIR


def print_section(title):
    """Print a readable console section header."""
    print("\n" + "=" * 70)
    print(title)
    print("=" * 70)
