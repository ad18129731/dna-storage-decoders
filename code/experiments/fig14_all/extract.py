"""Extract the six plotted series from the published PDF in PDF point coordinates."""
import csv
import re
from pathlib import Path
from pypdf import PdfReader
from . import ROOT, DEPTHS, PAPER


def main():
    filename = next((Path.home()/'Downloads/for_hs').glob('A_Posteriori*Composite*pdf'))
    reader=PdfReader(filename)
    def page(number):
        return ' '.join(reader.pages[number-1].get_contents().get_data().decode('latin1').split())
    paths=re.findall(r'1 0 0 1 (89\.1549) ([\d.]+) cm 0 0 m 15\.043 0 l (.*?) S Q',page(11))
    assert len(paths)==6
    rows=[]
    for r,(x0,y0,line) in zip(DEPTHS,paths):
        pts=re.findall(r'([\d.]+) ([-\d.]+) [ml]',line)
        assert len(pts)==len(PAPER[r])
        for a,(dx,dy) in zip(PAPER[r],pts):
            x,y=float(x0)+float(dx),float(y0)+float(dy)
            # Linear alpha axis 0.2 to 1.4 and five logarithmic decades.
            alpha=.2+1.2*(x-65.8844)/202.204
            bler=10**((y-713.3021)*5/(713.3021-577.8068))
            assert abs(alpha-a/100)<.001 and 1e-5<bler<1
            rows.append([r,a/100,bler,x,y])
    assert len(rows)==46
    with (ROOT.parent/'fig14/paper.csv').open() as f:
        for point,old in zip(rows[-7:],csv.DictReader(f)):
            assert point[1]==float(old['alpha']) and abs(point[2]-float(old['paper_bler_approx']))<1.e-14
    with (ROOT/'reference.csv').open('w',newline='') as f:
        w=csv.writer(f)
        w.writerow(['r','alpha','paper_bler_approx','pdf_x','pdf_y'])
        w.writerows(rows)
    print('Extracted',len(rows),'published points from page 11.')


if __name__=='__main__': main()
