"""Rebuild the posterior comparison, including the two independent seed-zero cohorts."""
import sys
from pathlib import Path

if __name__ == '__main__':
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from posterior_suite.analyze import main
    from posterior_suite.plot import plot
    main()
    plot()
    print('Posterior comparison saved in posterior_suite/figure14.csv and posterior_suite/comparison.png')
