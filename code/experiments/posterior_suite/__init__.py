"""Posterior-only production experiments. Legacy extrinsic runs remain audit controls."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent
METHODS = ('Full APP', 'D-APP', 'AGP', 'D-AGP')
# LDPC matrix seed, trial stream prefix, alpha x 100, number of blocks per point
DESIGNS = {
    'low': (1, 739856, (60, 80, 90, 100), 12),
    'fig14': (0, 0, (90, 95, 100, 105, 110), 100),
    'waterfall': (0, 481203, (105, 110, 115, 120), 100),
}
