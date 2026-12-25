from pathlib import Path
from pypdf import PdfReader
p=PdfReader(next((Path.home()/'Downloads/for_hs').glob('A_Posteriori*Composite*pdf'))).pages[10]
data=p.get_contents().get_data()
import re,csv
s=' '.join(data.decode('latin1').split())
# Figure 14 uses a translated path per series. The first line segment is the legend.
paths=re.findall(r'1 0 0 1 (89\.1549) ([\d.]+) cm 0 0 m 15\.043 0 l (.*?) S Q',s)
assert len(paths)==6
x0,y0,path=paths[-1]
with Path(__file__).with_name('paper.csv').open('w') as f:
    w=csv.writer(f)
    w.writerow(['alpha','paper_bler_approx','pdf_x','pdf_y'])
    for i,(x,y) in enumerate(re.findall(r'([\d.]+) ([-\d.]+) [ml]',path)):
        X,Y=float(x0)+float(x),float(y0)+float(y)
        alpha=.2+1.2*(X-65.8844)/202.204
        assert abs(alpha-(.9+.05*i))<.001
        bler=10**((Y-713.3021)*5/(713.3021-577.8068))
        w.writerow([round(alpha,2),bler,X,Y])
# Cross-check Figure 13's third solid path (M=768, r=100).
s13=' '.join(PdfReader(next((Path.home()/'Downloads/for_hs').glob('A_Posteriori*Composite*pdf'))).pages[9].get_contents().get_data().decode('latin1').split())
path13=re.search(r'373\.3344 526\.3863 cm 0 0 m 15\.043 0 l (.*?) S Q',s13).group(1)
points=re.findall(r'([\d.]+) ([-\d.]+) [ml]',path13)
with Path(__file__).with_name('paper.csv').open() as f:
    rows=list(csv.DictReader(f))
assert len(rows)==len(points)==7
for (x,y),row in zip(points,rows):
    assert abs((float(x)+373.3344-326.7933)-(float(row['pdf_x'])-65.8844))<.04
    assert abs((float(y)+526.3863-541.9831)-(float(row['pdf_y'])-713.3021))<.04
print('Figure 13 and Figure 14 agree to within 0.04 PDF points.')
