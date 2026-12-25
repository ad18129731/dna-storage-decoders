"""Run the local Figure 14 cohort with all four posterior-feedback methods."""
import argparse
from posterior_suite.run import main, code_for


def init():
    # Compatibility for the historical feedback_replay.py control experiment.
    global code
    code = code_for(0)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('count', type=int, nargs='?', default=100, choices=[100],
                        help='Existing fixed-size Figure 14 cohort')
    parser.add_argument('--workers', type=int, default=5)
    args = parser.parse_args()
    main(('fig14',), args.workers)
