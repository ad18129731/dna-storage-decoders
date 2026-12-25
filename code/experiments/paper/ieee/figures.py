"""Generate the vector figures and the per-condition appendix. No decoder runs."""
from pathlib import Path
from reportlab.pdfgen.canvas import Canvas
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.colors import HexColor
from reportlab import __file__ as rl
from analyze import read,M,D
from math import hypot

ROOT=D.parent
F=ROOT/'figures'
F.mkdir(exist_ok=True)
for tag,fn in [('regular','Vera'),('bold','VeraBd')]:
    pdfmetrics.registerFont(TTFont(tag,str(Path(rl).parent/'fonts'/(fn+'.ttf'))))
ink='#182B38';grey='#40525E';faint='#CED7DB';teal='#007468';blue='#26589E';orange='#B54917'
colors=[blue,'#5A467B',orange,teal]
patterns=[[4,2],[1.4,1.6],[5,1.5,1.5,1.5],[]]
sums={(d['cohort'],d['method']):d for d in read('totals.csv')}
partners={d['cohort']:d for d in read('paired.csv')}
class Chart:
    def __init__(self,name,w,h):
        self.doc=Canvas(str(F/(name+'.pdf')),pagesize=(w,h),invariant=1)
        self.doc.setTitle(name)
        self.doc.setAuthor('Anonymous')
        self.doc.setLineJoin(1)
        self.h=h
    def label(self,x,y,t,size=8,c=ink,b=False,align='L'):
        p=self.doc
        p.setFillColor(HexColor(c))
        p.setFont('bold' if b else 'regular',size)
        {'L':p.drawString,'C':p.drawCentredString,'R':p.drawRightString}[align](x,self.h-y-size*.33,str(t))
    def line(self,points,c=faint,w=.45,pattern=()):
        p=self.doc
        p.setLineWidth(w);p.setStrokeColor(HexColor(c));p.setDash(list(pattern))
        q=p.beginPath()
        for j,(x,y) in enumerate(points):
            (q.moveTo if not j else q.lineTo)(x,self.h-y)
        p.drawPath(q);p.setDash([])
    def rect(self,x,y,w,h,c):
        self.doc.setFillColor(HexColor(c))
        self.doc.rect(x,self.h-y-h,w,h,fill=1,stroke=0)
    def dot(self,x,y,j,r=2.3):
        c=colors[j];p=self.doc;p.setLineWidth(.8)
        p.setFillColor(HexColor(c if j in (0,3) else '#FFFFFF'));p.setStrokeColor(HexColor(c))
        if j==0:p.circle(x,self.h-y,r,fill=1)
        elif j==1:p.rect(x-r,self.h-y-r,2*r,2*r,fill=1)
        else:
            q=p.beginPath()
            points=([(0,-1.2),(-1.2,1),(1.2,1)] if j==2 else [(0,-1.3),(-1.3,0),(0,1.3),(1.3,0)])
            for k,(u,v) in enumerate(points):(q.lineTo if k else q.moveTo)(x+r*u,self.h-y-r*v)
            q.close();p.drawPath(q,fill=1)
    def finish(self):self.doc.showPage();self.doc.save()


def waterfall():
    p=Chart('waterfall',510,174)
    for j,m in enumerate(M):
        x=109+83*j
        p.line([(x,8),(x+21,8)],colors[j],1.2,patterns[j]);p.dot(x+11,8,j)
        p.label(x+26,8,m,8,ink,True)
    for panel in (0,1):
        x0=(30,298)[panel]
        w=204
        p.label(x0,27,['(a)  Block error rate','(b)  Total decoder seconds per 100 blocks'][panel],8.4,ink,True)
        def y(v):return 142-103*v/(1400 if panel else 100)
        ticks=[0,350,700,1050,1400] if panel else [0,25,50,75,100]
        for tick in ticks:
            p.line([(x0,y(tick)),(x0+w,y(tick))])
            p.label(x0-5,y(tick),f'{tick:,}' if panel else f'{tick}%',7.5,grey,False,'R')
        p.line([(x0,39),(x0,142),(x0+w,142)],grey,.6)
        def x(i):return x0+6+i*(w-12)/6
        for i in range(7):p.label(x(i),153,f'{1.05+i*.05:.2f}',7.5,grey,False,'C')
        p.label(x0+w/2,166,'Error scale',8,ink,False,'C')
        for j,m in enumerate(M):
            pts=[]
            for i,a in enumerate(range(105,136,5)):
                row=sums[f'cell-100-{a}',m]
                pts.append((x(i),y(float(row['seconds' if panel else 'failed']))))
            p.line(pts,colors[j],1.4 if j==3 else 1.1,patterns[j])
            for xx,yy in pts:p.dot(xx,yy,j,2.2)
    p.finish()


def depths():
    p=Chart('speed',250,145)
    p.label(0,7,'Reads',7.6,ink,True)
    p.label(113,7,'D-APP time / D-AGP time',7.5,ink,True,'C')
    p.label(249,7,'Ratio',7.6,ink,True,'R')
    def x(v):return 33+(v-.4)*118
    for k in [.5,.75,1,1.25,1.5,1.75]:
        p.line([(x(k),16),(x(k),124)],grey if k==1 else faint,.85 if k==1 else .45)
        p.label(x(k),136,f'{k:g}',7.4,grey,k==1,'C')
    for j,r in enumerate(range(50,101,10)):
        b=partners['depth-'+str(r)]
        yy=25+18*j
        p.label(12,yy,r,8,ink,True,'C')
        l,v,h=[float(b[t]) for t in ('lo95','speedup','hi95')]
        c=teal if v>1 else orange
        p.line([(x(l),yy),(x(h),yy)],c,1.2)
        for z in (l,h):p.line([(x(z),yy-3),(x(z),yy+3)],c,1)
        p.rect(x(v)-2.5,yy-2.5,5,5,c)
        p.label(249,yy,f'{v:.2f}',8,c,True,'R')
    p.finish()


def costs():
    p=Chart('stages',250,145)
    data=read('stages.csv')
    colors2=[blue,teal,'#9BAAB2']
    for x,c,t in zip([31,108,170],colors2,['Inner APP','LDPC','Other']):
        p.rect(x,3,10,6,c);p.label(x+14,6,t,7.8)
    xx=lambda v:67+v*96
    for v in (0,.5,1,1.5):
        p.line([(xx(v),15),(xx(v),117)])
        p.label(xx(v),126,f'{v:g}',7.5,grey,False,'C')
    p.label(152,139,'Mean decoder seconds per block',7.5,ink,False,'C')
    for i,r in enumerate([50,60,90]):
        p.label(0,30+35*i,str(r),8,ink,True)
        for j,m in enumerate(['D-APP','D-AGP']):
            y=24+35*i+j*13
            p.label(60,y,m,7.6,ink,False,'R')
            s=[u for u in data if int(u['r'])==r and u['method']==m]
            t=float(sums[f'depth-{r}',m]['mean_s'])
            a,b=[sum(float(u[k]) for u in s)/len(s) for k in ('app_s','ldpc_s')]
            left=0
            for v,c in zip([a,b,t-a-b],colors2):
                p.rect(xx(left),y-4,96*v,8,c)
                left+=v
    p.finish()


def system():
    p=Chart('decoder',250,111)
    def box(x,y,w,h,line1,line2,c=ink):
        p.rect(x,y,w,h,'#E2F2EE' if c==teal else '#EFF3F7')
        p.line([(x,y),(x+w,y),(x+w,y+h),(x,y+h),(x,y)],c,.55)
        p.label(x+w/2,y+8,line1,7.2,c,True,'C');p.label(x+w/2,y+18,line2,7.1,c,False,'C')
    def arrow(pts,c=grey):
        p.line(pts,c,.85)
        (u,v),(x,y)=pts[-2:];d=hypot(y-v,x-u)
        s,t=(x-u)/d,(y-v)/d
        p.line([(x-3.7*s-2*t,y-3.7*t+2*s),(x,y),(x-3.7*s+2*t,y-3.7*t-2*s)],c,.9)
    box(1,5,65,26,'Length model','Ridge estimate')
    box(90,5,70,26,'Screen','All 256 scores',teal)
    box(184,5,65,26,'Inner APP','Retained set')
    box(184,57,65,26,'LDPC','All 256 entries')
    box(90,57,70,26,'Damping','Geometric mean',teal)
    arrow([(66,18),(90,18)]);arrow([(160,18),(184,18)],teal)
    arrow([(216,31),(216,57)])
    p.label(210,44,'Restore omitted mass',7,grey,False,'R')
    arrow([(184,70),(160,70)]);arrow([(125,57),(125,31)],teal)
    p.label(119,45,'Next prior',7,teal,False,'R')
    arrow([(216,83),(216,97)])
    p.label(216,104,'Decision',7.4,ink,True,'C')
    p.label(1,62,'Once per block',7.3,ink,True)
    p.label(1,73,'Cache read scores',7.1,grey)
    p.label(1,90,'On each retry',7.3,teal,True)
    p.label(1,101,'Rebuild the candidate set',7.1,grey)
    p.finish()


def appendix():
    ref={(int(b['r']),round(float(b['alpha'])*100)):float(b['paper_bler_approx']) for b in read('reference.csv')}
    keys=sorted({tuple(map(int,k.split('-')[1:])) for k,m in sums if k.startswith('cell-')})
    lines=[]
    for j,(r,a) in enumerate(keys):
        if j and keys[j-1][0]!=r:lines.append(r'\midrule')
        values=[str(r) if not j or keys[j-1][0]!=r else '',f'{a/100:.2f}',
                f'{ref[r,a]*100:.4g}' if (r,a) in ref else '--']
        for m in M:
            row=sums[f'cell-{r}-{a:03d}',m]
            assert int(row['n'])==100
            values.extend([row['failed'],f"{float(row['seconds']):.1f}"])
        lines.append(' & '.join(values)+r' \\')
    assert len(keys)==59 and len(ref)==46
    (ROOT/'points.tex').write_text('\n'.join(lines)+'\n')


if __name__=='__main__':waterfall();depths();costs();system();appendix()
