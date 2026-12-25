"""Matched posterior-feedback study of the six Figure 14 read depths."""
from pathlib import Path
ROOT = Path(__file__).resolve().parent
DEPTHS = (50,60,70,80,90,100)
PAPER = {r:tuple(range(start, end+1, 5)) for r,start,end in
         [(50,60,95),(60,65,100),(70,70,105),(80,75,110),(90,85,115),(100,90,120)]}
LOW = (20,30,40,50) + tuple(range(60,105,5))
HIGH = tuple(range(105,136,5))
METHODS = ('Full APP','D-APP','AGP','D-AGP')
TRIALS = 100
