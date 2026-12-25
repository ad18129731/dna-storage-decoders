from pathlib import Path
import csv, math,statistics
from PIL import Image, ImageDraw, ImageFont
base=Path(__file__).parent
def read(name):
    with (base/name).open() as f:return list(csv.DictReader(f))
rows=read('trials.csv')
paper=read('paper.csv')[:5]
def interval(n,k):
    def invert(j,target):
        lo,hi=0.,1.
        for _ in range(58):
            p=(lo+hi)/2
            s=math.fsum(math.comb(n,i)*p**i*(1-p)**(n-i) for i in range(j+1))
            if s>target:lo=p
            else:hi=p
        return (lo+hi)/2
    return invert(k-1,.975) if k else 0.,invert(k,.025) if k<n else 1.
data=[]
for ref in paper:
    a=float(ref['alpha'])
    sub=[r for r in rows if int(r['a100'])==round(a*100)]
    n=len(sub)
    assert n==len({r['index'] for r in sub})
    k=sum(int(r['errors'])>0 for r in sub)
    lo,hi=interval(n,k)
    p=float(ref['paper_bler_approx'])
    data.append((a,n,k,k/n,lo,hi,p,(k/n)/p,statistics.mean(int(r['rounds']) for r in sub)))
    print(a,n,k,round(lo,6),round(hi,6),round(p,6),round(k/n/p,2))
with (base/'comparison.csv').open('w') as f:
    w=csv.writer(f)
    w.writerow('alpha blocks errors local_bler low95 high95 paper_approx ratio_to_paper mean_rounds'.split())
    w.writerows(data)
S=2
im=Image.new('RGB',(1100*S,730*S),'white')
d=ImageDraw.Draw(im)
ink='#142D45'; muted='#51687A'; blue='#1665A8'; orange='#C14517'; grid='#D6E1E9'
def label(x,y,s,size=17,color=ink,bold=False,anchor='lm'):
    font=ImageFont.truetype('/System/Library/Fonts/Supplemental/Arial'+(' Bold' if bold else '')+'.ttf',size*S)
    d.text((x*S,y*S),s,font=font,fill=color,anchor=anchor)
def line(points,c,w=1):
    d.line([(x*S,y*S) for x,y in points],fill=c,width=w*S)
def dot(x,y,c,r=6):
    d.ellipse(((x-r)*S,(y-r)*S,(x+r)*S,(y+r)*S),fill=c,outline='white',width=2*S)
def triangle(x,y):
    d.polygon([(x*S,(y+7)*S),((x-8)*S,(y-6)*S),((x+8)*S,(y-6)*S)],fill=orange)
X=lambda a:155+4300*(a-.9)
Y=lambda p:155-86*math.log10(p)
label(45,42,'Full APP block error rate compared with Figure 14',31,ink,True)
label(45,82,'CH-1   /   r = 100   /   M = 768   /   N = 2,048   /   20 rounds with up to 20 LDPC iterations each',18,muted)
label(45,121,'BLER',17,ink,True)
line([(223,121),(263,121)],blue,3);dot(243,121,blue)
label(275,121,'Kaneko & Shibata',17)
dot(495,121,orange);label(511,121,'Local Full APP',17)
triangle(704,121);label(721,121,'95% upper limit for zero errors',17)
for j in range(6):
    y=Y(10**-j)
    line([(110,y),(1055,y)],grid)
    label(96,y,('1','0.1','0.01','0.001','0.0001','0.00001')[j],16,muted,anchor='rm')
for a,*_ in data:
    x=X(a)
    line([(x,155),(x,585)],grid)
    label(x,607,f'{a:.2f}',17,ink,anchor='mm')
line([(X(a),Y(p)) for a,n,k,b,l,h,p,*_ in data],blue,3)
last=None
for a,n,k,b,l,h,p,*_ in data:
    x=X(a)
    dot(x,Y(p),blue)
    if k:
        y=Y(b)
        if last:line([last,(x,y)],orange,3)
        last=(x,y)
        line([(x,Y(h)),(x,Y(l))],orange,2)
        for v in (l,h):line([(x-8,Y(v)),(x+8,Y(v))],orange,2)
        dot(x,y,orange,7)
    else:
        triangle(x,Y(h));last=None
    label(x,Y(h)-18,f'{k}/{n}',16,orange,True,'mm')
label(580,640,'Error scale α',18,ink,True,'mm')
label(45,682,'Bars show exact pointwise 95% binomial intervals. Labels give failed blocks / tested blocks.',16,muted)
label(45,707,'Published values digitized from Figure 14 of Kaneko & Shibata, IEEE Access (2026), DOI 10.1109/ACCESS.2026.3672396.',15,muted)
im.save(base/'comparison.png')
im.save(base/'comparison.pdf',resolution=180)
im.resize((770,511)).save('/tmp/fig14-preview.png')
