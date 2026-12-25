"""Plot verified posterior results, keeping distinct timing cohorts separate."""
import csv
from math import log10
from PIL import Image,ImageDraw,ImageFont
from . import ROOT,METHODS


def plot():
    def read(file):
        with (ROOT/file).open() as f:return list(csv.DictReader(f))
    rows=read('summary.csv')
    comp=[r for r in read('figure14.csv') if r['method']=='Full APP']
    S=2
    im=Image.new('RGB',(S*1260,S*820),'white')
    d=ImageDraw.Draw(im)
    ink='#17344b';grey='#496174';line='#d7e1e8';blue='#245E9B';teal='#007766';rust='#BC4C1B'
    colors=[blue,'#7C569D',rust,teal]
    def text(x,y,t,size=16,c=ink,b=False,anchor='lm'):
        font=ImageFont.truetype('/System/Library/Fonts/Supplemental/Arial'+(' Bold' if b else '')+'.ttf',S*size)
        d.text((x*S,y*S),str(t),fill=c,font=font,anchor=anchor)
    def path(ps,c=line,w=1):
        d.line([(x*S,y*S) for x,y in ps],fill=c,width=w*S)
    def dot(x,y,c,r=5):
        d.ellipse(((x-r)*S,(y-r)*S,(x+r)*S,(y+r)*S),fill=c)
    def triangle(x,y):
        d.polygon([(x*S,(y+6)*S),((x-7)*S,(y-6)*S),((x+7)*S,(y-6)*S)],fill=blue)
    def bar(x,y,w,h,c):
        d.rectangle((x*S,y*S,(x+w)*S,(y+h)*S),fill=c)
    text(40,42,'Posterior feedback across three local experiments',32,ink,True)
    text(40,81,'948 matched blocks   /   100 reads   /   CH-1   /   N = 2,048   /   M = 768   /   Up to 20 rounds with 20 LDPC iterations each',17,grey)
    text(40,138,'Full APP compared with Figure 14',22,ink,True)
    text(40,174,'Block error rate on the seed-zero matrix',16,grey)
    text(681,138,'Mean decoding time by experiment',22,ink,True)
    text(681,174,'Seconds per block, including all retries and failures',16,grey)
    X=lambda i:130+77*i
    Y=lambda b:268-70*log10(b)
    dot(53,211,rust)
    text(68,211,'Paper',16)
    dot(155,211,blue)
    text(171,211,'Local 95% interval',16)
    triangle(348,211)
    text(365,211,'Upper limit for zero failures',16)
    for j,label in enumerate(['100%','10%','1%','0.1%','0.01%','0.001%']):
        y=Y(10**(-j))
        text(90,y,label,15,grey,False,'rm')
        path([(100,y),(622,y)])
    # Separate the series horizontally within each alpha so close points stay visible.
    path([(X(i)-6,Y(float(r['paper_full_approx']))) for i,r in enumerate(comp)],rust,3)
    for i,r in enumerate(comp):
        x=X(i)+6
        dot(X(i)-6,Y(float(r['paper_full_approx'])),rust)
        local=float(r['bler'])
        h=Y(float(r['hi95']))
        if local:
            l=Y(float(r['lo95']))
            path([(x,h),(x,l)],blue,2)
            for y in (h,l):path([(x-6,y),(x+6,y)],blue,2)
            dot(x,Y(local),blue)
        else:triangle(x,h)
        text(X(i),246,r['failures']+'/'+r['n'],14,blue,True,'mm')
        text(X(i),642,format(float(r['alpha']),'.2f'),15,ink,True,'mm')
    text(361,680,'Error scale α',17,grey,False,'mm')
    means={(r['design'],r['method']):r for r in rows if r['alpha']=='all'}
    scale=271/max(float(r['mean_s']) for r in means.values())
    text(1125,211,'Mean',15,grey,True,'rm');text(1210,211,'BLER',15,grey,True,'rm')
    for j,(name,title) in enumerate([('low','Low error    ·    α = 0.60–1.00    ·    48 blocks'),('fig14','Figure 14 pilot    ·    α = 0.90–1.10    ·    500 blocks'),('waterfall','Waterfall    ·    α = 1.05–1.20    ·    400 blocks')]):
        top=240+154*j
        text(682,top,title,17,ink,True)
        for k,m in enumerate(METHODS):
            y=top+31+27*k
            r=means[name,m];t=float(r['mean_s'])
            text(682,y,m,16,colors[k],True)
            bar(778,y-6,scale*t,12,colors[k])
            text(1125,y,f'{t:.3f} s',15,ink,False,'rm')
            text(1210,y,f"{float(r['bler']):.2%}",15,ink,False,'rm')
    path([(40,715),(1220,715)])
    text(40,740,'Blue labels show local failures / trials. At α = 1.05 and 1.10 the two seed-zero cohorts contribute 100 separate blocks each.',16,grey)
    text(40,767,'Compare times within each experiment. The first two shared round one per decoder family. The waterfall run timed each call separately.',16,grey)
    text(40,794,'Published BLER digitized from Kaneko & Shibata, IEEE Access (2026), Figure 14. Intervals are exact and pointwise.',15,grey)
    im.save(ROOT/'comparison.png')

if __name__=='__main__':plot()
