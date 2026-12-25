"""Draw figure panels with vector graphics. The log axes never receive a zero or a pseudocount."""
from math import log10,ceil
from pathlib import Path
from reportlab.pdfgen.canvas import Canvas
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.colors import HexColor
from . import DEPTHS, METHODS, ROOT, PAPER, LOW, HIGH
from .analyze import read

W,H = 1400,1020
INK,GRAY,GRID,LIGHT,ACCENT='#17334A','#50667B','#CFDBE3','#F1F6F9','#006D64'
READ_COLORS=['#7A329F','#047863','#287FC4','#C54813','#B28504','#213D83']
METHOD_COLORS=['#225BAC','#8052A2','#BE4514','#007761']
DOC=ROOT.parent/'output/pdf/figure14-posterior.pdf'
for name,face in [('Regular','Arial'),('Bold','Arial Bold')]:
    pdfmetrics.registerFont(TTFont(name,'/System/Library/Fonts/Supplemental/'+face+'.ttf'))


def text(x,y,s,size=16,color=INK,bold=False,align='l'):
    face='Bold' if bold else 'Regular'
    c.setFillColor(HexColor(color))
    c.setFont(face,size)
    width=pdfmetrics.stringWidth(s,face,size)
    x-={'l':0,'m':width/2,'r':width}[align]
    assert x>=1 and x+width<W-1, (s,x,width)
    c.drawString(x,H-y-size*.34,s)


def rect(x,y,w,h,col):
    c.setFillColor(HexColor(col))
    c.rect(x,H-y-h,w,h,fill=1,stroke=0)


def line(pts,color=GRID,width=1,dash=None):
    c.setLineWidth(width)
    c.setStrokeColor(HexColor(color))
    c.setLineJoin(1)
    if dash: c.setDash(dash)
    path=c.beginPath()
    path.moveTo(pts[0][0],H-pts[0][1])
    for x,y in pts[1:]: path.lineTo(x,H-y)
    c.drawPath(path,stroke=1,fill=0)
    if dash: c.setDash()


def mark(x,y,j,color,r=4.0):
    c.setFillColor(HexColor(color))
    c.setStrokeColor(HexColor('#FFFFFF'))
    c.setLineWidth(.65)
    if j==0:
        c.circle(x,H-y,r,fill=1,stroke=1)
    elif j==1:
        c.rect(x-r,H-y-r,2*r,2*r,fill=1,stroke=1)
    elif j in (2,3,4):
        paths={2:[(0,-1.25),(-1.18,1),(1.18,1)],3:[(0,-1.35),(1.35,0),(0,1.35),(-1.35,0)],
               4:[(0,1.25),(-1.18,-1),(1.18,-1)]}
        v=c.beginPath()
        for q,(xx,yy) in enumerate(paths[j]):
            (v.moveTo if q==0 else v.lineTo)(x+r*xx,H-y-r*yy)
        v.close()
        c.drawPath(v,fill=1,stroke=1)
    else:
        for sy in [-1,1]:
            line([(x-r,y+sy*r),(x+r,y-sy*r)],color,2.3)


def header(page,title,subtitle):
    c.scale(.75,.75)
    text(43,32,'COMPOSITE-SYMBOL DECODING     /     CH-1     /     M = 768',14,ACCENT,True)
    text(1355,32,f'POSTERIOR FEEDBACK     /     {page} OF 3',14,GRAY,True,'r')
    text(42,76,title,34,INK,True)
    text(44,115,subtitle,18,GRAY)


def footer(message):
    line([(43,949),(1356,949)])
    text(44,968,message,15,GRAY)
    text(44,995,'Reference curves digitized from Kaneko & Shibata, IEEE Access 14 (2026), Fig. 14, p. 39071.    doi.org/10.1109/ACCESS.2026.3672396',14,GRAY)
    c.linkURL('https://doi.org/10.1109/ACCESS.2026.3672396',(43,H-1008,1090,H-982),relative=1,thickness=0)
    c.showPage()


def paper_panels():
    header(1,'Figure 14   /   Block error rate by decoder',
           'Each panel compares one local decoder with the six published APP curves. Each local point uses 100 matched blocks.')
    for j,r in enumerate(DEPTHS):
        x=54+j*105
        mark(x,156,j,READ_COLORS[j],5)
        text(x+14,156,f'r = {r}',16,INK,True)
    line([(731,156),(771,156)],INK,2.2)
    mark(751,156,0,INK)
    text(780,156,'Local BLER',16)
    line([(904,156),(947,156)],GRAY,1.65,[5,3])
    text(958,156,'Published APP',16)
    rect(1139,153,13,6,ACCENT)
    text(1161,156,'No failures in 100',16)
    for j,m in enumerate(METHODS):
        left=115+681*(j%2)
        top=222+363*(j//2)
        width,height=553,226
        X=lambda a: left+(a-20)*width/120
        Y=lambda p: top-height*log10(p)/5
        text(left-71,top-30,m,23,INK,True)
        text(left+width,top-28,'BLER   /   logarithmic scale',14,GRAY,False,'r')
        for a in range(20,141,20):
            line([(X(a),top),(X(a),top+height)],GRID,.8)
            text(X(a),top+height+66,f'{a/100:.1f}',14,GRAY,False,'m')
        for k,label in enumerate(['100%','10%','1%','0.1%','0.01%','0.001%']):
            yy=Y(10**(-k))
            line([(left,yy),(left+width,yy)],GRID,1)
            text(left-12,yy,label,14,GRAY,False,'r')
        band=top+height+10
        rect(left,band,width,40,LIGHT)
        text(left-12,band+19,'0 / 100',14,GRAY,True,'r')
        for k,r in enumerate(DEPTHS):
            col=READ_COLORS[k]
            line([(X(a),Y(ref[r,a])) for a in PAPER[r]],col,1.55,[4,3])
        for k,r in enumerate(DEPTHS):
            col=READ_COLORS[k]
            previous=None
            for a in PAPER[r]:
                b=float(data[r,a,m]['bler'])
                if b==0:
                    rect(X(a)-5,band+2+k*6.2,10,5,col)
                    previous=None
                    continue
                # Keep the fitted coordinates of the reference and all observed values.
                here=(X(a),Y(b))
                if previous is not None: line([previous,here],col,2.3)
                previous=here
        for a in range(60,121,5):
            # Separate markers horizontally only when multiple depths hit the same exact value.
            coincident={}
            for k,r in enumerate(DEPTHS):
                if a not in PAPER[r]: continue
                b=float(data[r,a,m]['bler'])
                if b: coincident.setdefault(b,[]).append(k)
            for b,ks in coincident.items():
                for z,k in enumerate(ks):
                    mark(X(a)+(z-(len(ks)-1)/2)*6,Y(b),k,READ_COLORS[k],4)
        text(left+width/2,top+height+91,'Error scale α',16,INK,True,'m')
    text(44,926,'Colored ticks in the separate 0 / 100 strips indicate zero observed errors. The two-sided 95% upper limit is 3.62% at each such point.',16,INK)
    footer('Read depth r counts reads per word. Only the 46 published conditions appear here. Coincident local markers are offset slightly. Exact counts follow.')


def paper_label(b):
    return f'{b*100:.2g}%' if b<.1 else f'{b:.1%}'


def depth_panels():
    header(2,'Matched results at every published point',
           'Local entries are failed blocks out of 100, shown as percentages. The bottom row of each panel gives the approximate published APP rate.')
    for j,r in enumerate(DEPTHS):
        left=43+678*(j%2)
        top=162+263*(j//2)
        mark(left+9,top,j,READ_COLORS[j],5)
        text(left+26,top,f'{r} reads',22,INK,True)
        text(left+631,top,'M = 768',15,GRAY,False,'r')
        line([(left,top+21),(left+632,top+21)],GRID,1)
        rect(left,top+25,632,31,LIGHT)
        text(left+10,top+40,'α',16,GRAY,True)
        cells=PAPER[r]
        width=515/len(cells)
        for i,a in enumerate(cells):
            x=left+114+(i+.5)*width
            text(x,top+40,f'{a/100:.2f}',15,INK,True,'m')
            for k,m in enumerate(METHODS):
                n=int(data[r,a,m]['failures'])
                y=top+75+k*31
                if n>0:
                    rect(x-width/2+1,y-14,width-2,28,'#D7EBE8' if n<10 else '#A8D3CE' if n<30 else '#397671' if n<60 else '#174B4B')
                text(x,y,f'{n}%',16,GRAY if not n else INK if n<30 else '#FFFFFF',bool(n),'m')
            text(x,top+208,paper_label(ref[r,a]),14,GRAY,False,'m')
        for k,m in enumerate(METHODS):
            text(left+10,top+75+k*31,m,16,INK,True)
        line([(left,top+188),(left+632,top+188)])
        text(left+10,top+208,'Paper APP',14,GRAY,True)
    footer('Darker shading indicates a higher observed local error rate. Zero observed failures cannot resolve the published low-error tail.')


def hundred_panel():
    header(3,'100 reads   /   Extended error-scale sweep',
           '2,000 matched blocks at 20 error scales, with four independently timed decoders. Each scale includes 100 blocks per method.')
    for j,m in enumerate(METHODS):
        x=54+j*150
        mark(x,155,j,METHOD_COLORS[j],5)
        text(x+15,155,m,17,INK,True)
    text(1355,155,'Whiskers show pointwise 95% intervals',16,GRAY,False,'r')
    alphas=LOW+HIGH
    for pane,left in enumerate((110,795)):
        width=556
        text(left-66,203,['Observed block error rate','Total decoder time per 100 blocks'][pane],22,INK,True)
        X=lambda a: left+13+(a-20)*(width-26)/115
        max_y=[1,1500][pane]
        Y=lambda v: 471-226*v/max_y
        for tick in range(6):
            v=tick*max_y/5
            text(left-10,Y(v),f'{v:,.0f} s' if pane else f'{v:.0%}',14,GRAY,False,'r')
            line([(left,Y(v)),(left+width,Y(v))])
        for a in (20,40,60,80,100,120,135):
            text(X(a),494,f'{a/100:.2f}',14,GRAY,False,'m')
        text(left+width/2,522,'Error scale α',16,INK,True,'m')
        for j,m in enumerate(METHODS):
            points=[]
            color=METHOD_COLORS[j]
            for a in alphas:
                row=data[100,a,m]
                if pane:
                    val=float(row['total_s'])
                    lo,hi=[float(row[f'mean_s_{q}95'])*100 for q in ['low','high']]
                else:
                    val=float(row['bler'])
                    lo,hi=[float(row[f'{q}95']) for q in ('low','high')]
                x=X(a)+(j-1.5)*3.6
                points.append((x,Y(val)))
                line([(x,Y(lo)),(x,Y(hi))],color,.9)
                for limit in (lo,hi): line([(x-2,Y(limit)),(x+2,Y(limit))],color,.9)
            line(points,color,1.85)
            for x,y in points: mark(x,y,j,color,2.6)
    text(44,565,'The 13 new low-error points',22,INK,True)
    text(1357,565,'BLER  /  mean seconds per block',16,GRAY,False,'r')
    for group,cells in enumerate([LOW[:7],LOW[7:]]):
        top=594+164*group
        rect(44,top,1311,30,LIGHT)
        text(57,top+15,'α',16,INK,True)
        for j,m in enumerate(METHODS):
            text(57,top+49+j*28,m,16,METHOD_COLORS[j],True)
        for i,a in enumerate(cells):
            x=177+(i+.5)*1178/len(cells)
            text(x,top+15,f'{a/100:.2f}',16,INK,True,'m')
            for j,m in enumerate(METHODS):
                b=data[100,a,m]
                text(x,top+49+j*28,f"{float(b['bler']):.0%}  /  {float(b['mean_s']):.3f} s",15,INK,False,'m')
    footer('Times include LDPC and retries. Intervals use exact binomial bounds for BLER and paired bootstrap resampling for time. Markers are offset for visibility.')


def render(filename=DOC):
    global c,data,ref
    data={(int(b['r']),round(float(b['alpha'])*100),b['method']):b for b in read('summary.csv')}
    ref={(int(b['r']),round(float(b['alpha'])*100)):float(b['paper_bler_approx']) for b in read('reference.csv')}
    c=Canvas(str(filename),pagesize=(W*.75,H*.75),invariant=1)
    c.setTitle('Figure 14 | Posterior feedback on composite-symbol DNA storage channels')
    c.setAuthor('Local decoder study')
    paper_panels()
    depth_panels()
    hundred_panel()
    c.save()


if __name__=='__main__': render()
