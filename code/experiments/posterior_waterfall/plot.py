"""Paired BLER and decoding-time plots for the seven-scale posterior study."""
import csv
from html import escape
from functools import lru_cache
from math import ceil
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent
W,H,S = 1440,945,2
INK,GRAY,RULE = '#152F45','#4A6276','#D7E2EA'
METHODS = ['Full APP','D-APP','AGP','D-AGP']
COLORS = ['#225BAC','#8052A2','#C74D16','#007761']
ALPHAS = ['1.05','1.10','1.15','1.20','1.25','1.30','1.35']


@lru_cache(None)
def font(size,bold):
    return ImageFont.truetype('/System/Library/Fonts/Supplemental/Arial'+(' Bold' if bold else '')+'.ttf',size*S)


class Plot:
    def __init__(self):
        self.im = Image.new('RGB',(W*S,H*S),'white')
        self.d = ImageDraw.Draw(self.im)
        self.svg = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}">',
            '<title>Posterior decoding of 700 matched blocks</title>',
            '<desc>Block error rates and total decoder seconds by error scale. Bars on points show pointwise 95% intervals. The table covers the final three scales.</desc>',
            '<rect width="100%" height="100%" fill="white"/>']

    def label(self,x,y,s,size=16,color=INK,bold=False,align='l'):
        self.d.text((S*x,S*y),s,fill=color,font=font(size,bold),anchor=align+'m')
        anchor = {'l':'start','m':'middle','r':'end'}[align]
        self.svg.append(f'<text x="{x}" y="{y}" text-anchor="{anchor}" dominant-baseline="central" font-family="Arial, sans-serif" font-size="{size}" font-weight="{700 if bold else 400}" fill="{color}">{escape(s)}</text>')

    def line(self,pts,color=RULE,width=1):
        self.d.line([(x*S,y*S) for x,y in pts],fill=color,width=round(S*width))
        coords = ' '.join(f'{x:.2f},{y:.2f}' for x,y in pts)
        self.svg.append(f'<polyline points="{coords}" fill="none" stroke="{color}" stroke-width="{width}"/>')

    def rect(self,x,y,w,h,color):
        self.d.rectangle((S*x,S*y,S*(x+w),S*(y+h)),fill=color)
        self.svg.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{color}"/>')

    def mark(self,x,y,j,r=5):
        c = COLORS[j]
        if j==0:
            self.d.ellipse(((x-r)*S,(y-r)*S,(x+r)*S,(y+r)*S),fill=c)
            self.svg.append(f'<circle cx="{x}" cy="{y}" r="{r}" fill="{c}"/>')
            return
        offsets = [None,[(-1,-1),(1,-1),(1,1),(-1,1)],[(0,-1.3),(-1.2,1),(1.2,1)],[(0,-1.35),(1.35,0),(0,1.35),(-1.35,0)]]
        pts = [(x+r*dx,y+r*dy) for dx,dy in offsets[j]]
        self.d.polygon([(xx*S,yy*S) for xx,yy in pts],fill=c)
        coords = ' '.join(f'{xx:.2f},{yy:.2f}' for xx,yy in pts)
        self.svg.append(f'<polygon points="{coords}" fill="{c}"/>')

    def save(self):
        self.im.save(ROOT/'waterfall.png')
        (ROOT/'waterfall.svg').write_text('\n'.join(self.svg+['</svg>'])+'\n')


def render(rows):
    data = {(r['group'],r['method']):r for r in rows}
    p=Plot()
    p.label(48,45,'Posterior feedback across seven error scales',34,INK,True)
    p.label(48,88,'700 matched blocks   /   100 blocks per scale   /   CH-1   /   100 reads   /   N = 2,048   /   M = 768   /   20 rounds × 20 LDPC iterations maximum',18,GRAY)
    for j,m in enumerate(METHODS):
        x=68+j*152
        p.line([(x-18,132),(x+18,132)],COLORS[j],2.5)
        p.mark(x,132,j,5)
        p.label(x+29,132,m,18,INK,True)
    p.label(1390,132,'Whiskers show pointwise 95% intervals',17,GRAY,False,'r')
    p.line([(48,163),(1390,163)])
    max_time = max(float(data[a,m]['mean_s_high95'])*100 for a in ALPHAS for m in METHODS)
    step = next(t for t in (20,50,100,150,200,250,300,400,500,750,1000,1500,2000) if t*5>=max_time)
    for panel,left in enumerate((118,830)):
        p.label(left-68,201,['Block error rate','Total decoder time per 100 blocks'][panel],23,INK,True)
        y_max = (1,5*step)[panel]
        def y(v):
            return 526-285*v/y_max
        for i in range(6):
            val = y_max*i/5
            p.label(left-14,y(val),f'{val:.0%}' if not panel else f'{val:,.0f} s',15,GRAY,False,'r')
            p.line([(left,y(val)),(left+560,y(val))])
        for i,a in enumerate(ALPHAS):
            p.label(left+40+80*i,555,a,16,INK,True,'m')
        p.label(left+280,591,'Error scale α',17,GRAY,False,'m')
        series = []
        for j,m in enumerate(METHODS):
            points = []
            for i,a in enumerate(ALPHAS):
                row=data[a,m]
                if panel:
                    v,lo,hi=float(row['total_s']),100*float(row['mean_s_low95']),100*float(row['mean_s_high95'])
                else:
                    v,lo,hi=[float(row[k]) for k in ('bler','bler_low95','bler_high95')]
                x=left+40+80*i+(j-1.5)*9
                points.append((x,y(v)))
                p.line([(x,y(lo)),(x,y(hi))],COLORS[j],1)
                for edge in (lo,hi):
                    p.line([(x-3,y(edge)),(x+3,y(edge))],COLORS[j],1)
            p.line(points,COLORS[j],2)
            series.append(points)
        for j,points in enumerate(series):
            for x,yy in points:
                p.mark(x,yy,j,4)
    p.rect(44,628,1350,222,'#F0F5F8')
    p.label(65,657,'New measurements',20,INK,True)
    p.label(1365,657,'Each cell gives BLER and total decoder seconds',16,GRAY,False,'r')
    for i,a in enumerate(ALPHAS[4:]+['extension']):
        x=385+i*282
        p.label(x,699,'α = '+a if i<3 else 'All 300 new blocks',17,INK,True,'m')
    p.line([(65,716),(1365,716)],'#C4D6E2')
    for j,m in enumerate(METHODS):
        yy=735+31*j
        p.mark(72,yy,j,5)
        p.label(91,yy,m,17,INK,True)
        for i,a in enumerate(ALPHAS[4:]+['extension']):
            row=data[a,m]
            rate=format(float(row['bler']),'.0%' if i<3 else '.2%')
            value=float(row['total_s'])
            x=385+i*282
            p.label(x,yy,f'{rate}   /   {value:,.1f} s',17,INK,i==3,'m')
    p.label(48,881,'Each method was timed independently. Times include retries and failures. The first four scales come from the earlier run on this Mac.',16,GRAY)
    p.label(48,911,'Intervals use exact binomial limits for BLER and paired bootstrap resampling for time. Markers are offset horizontally for readability.',16,GRAY)
    p.save()


if __name__=='__main__':
    with (ROOT/'summary.csv').open(newline='') as f:
        render(list(csv.DictReader(f)))
