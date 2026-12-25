"""Compare new APP depth specializations to the independent NumPy implementation."""
from fig14_all import check_depths as reference
from .model import install,ROOT
from . import NEW
from .pilot import SCALES

if __name__=='__main__':
    install()
    reference.ROOT=ROOT
    reference.DEPTHS=NEW
    reference.PAPER={**SCALES,75:(105,)}
    reference.main()
