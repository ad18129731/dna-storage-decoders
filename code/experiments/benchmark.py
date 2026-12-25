"""Low-error posterior sweep. This keeps the historical blocks.csv intact."""
from posterior_suite.run import main

if __name__ == '__main__':
    main(('low',))
