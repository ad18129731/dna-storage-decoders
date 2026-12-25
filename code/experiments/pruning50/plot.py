"""Figures from the verified, independently timed trials."""
import csv
from html import escape
from xml.etree import ElementTree
from . import ROOT, METHODS
from .analyze import SHARED, DEPTHS, SCALES, PAPER, measured
from posterior_waterfall.plot import Plot, INK, GRAY, RULE

TEAL='#007761'
BLUE='#265995'
ORANGE='#BD4517'
SOFT='#EBF2F6'
TIMING='#497CB0'
LABELS={'D-APP':'D-APP', 'Q97':'Q97 (original)', 'Linear':'Linear cutoff',
        'Q99':'Q99', 'Q99.5':'Q99.5', 'Q99.9':'Q99.9',
        'First99.9':'Q99.9 first only','Retry99.9':'Q99.9 retries only',
        'Adaptive':'Adaptive quantile'}


def source(name):
    with (ROOT/name).open() as f:
        return {(int(d['r']),d['alpha'],d['method']):d for d in csv.DictReader(f)}


def start(title,subtitle):
    p=Plot()
    p.svg[1:3]=['<title>'+escape(title)+'</title>','<desc>'+escape(subtitle)+'</desc>']
    p.label(46,49,title,34,INK,True)
    p.label(47,92,subtitle,19,GRAY)
    p.line([(46,125),(1394,125)])
    return p


def save(p,stem):
    svg='\n'.join(p.svg+['</svg>'])+'\n'
    ElementTree.fromstring(svg)
    p.im.save(ROOT/(stem+'.png'))
    (ROOT/(stem+'.svg')).write_text(svg)


def totals(data):
    p=start('How the pruning cutoff affects decoding at 50 reads',
            '800 matched blocks   /   100 per error scale from α = 0.60 to 0.95   /   posterior feedback   /   N = 2,048   /   M = 768')
    rows=[data[50,'all',m] for m in METHODS]
    p.label(48,166,'Decoder',20,INK,True)
    p.label(265,166,'Block error rate',20,INK,True)
    p.label(669,166,'Total decoder time',20,INK,True)
    p.label(1177,166,'Excluded',19,INK,True,'m')
    p.label(1336,166,'Rounds',19,INK,True,'m')
    p.label(48,201,'Cutoff policy',16,GRAY)
    p.label(265,201,'Failed blocks in parentheses',16,GRAY)
    for x,c,t in [(669,TIMING,'First round'),(831,'#A8C2DB','Retries')]:
        p.rect(x,193,22,15,c)
        p.label(x+32,201,t,16,GRAY)
    p.label(1177,201,'First pass¹',16,GRAY,False,'m')
    p.label(1336,201,'Per block',16,GRAY,False,'m')
    p.line([(46,226),(1394,226)])
    max_bler=max(float(b['bler']) for b in rows)
    max_time=max(float(b['total_s']) for b in rows)
    for i,(m,d) in enumerate(zip(METHODS,rows)):
        y=266+61*i
        if not i%2:p.rect(45,y-28,1350,56,'#F4F7FA')
        col={'D-APP':BLUE,'Q97':ORANGE}.get(m,TEAL)
        p.label(57,y,LABELS[m],19,col,True)
        bler=float(d['bler'])
        w=215*bler/max_bler
        if w>0:p.rect(265,y-10,w,20,col)
        p.label(276+w,y,f"{bler:.3%}  ({d['failures']})",17,INK,True)
        seconds=float(d['total_s'])
        w=295*seconds/max_time
        initial=295*float(d['total_first_s'])/max_time
        p.rect(669,y-10,w,20,'#A8C2DB')
        p.rect(669,y-10,initial,20,TIMING)
        p.label(680+w,y,f'{seconds:,.1f} s',17,INK,True)
        p.label(1177,y,f"{float(d['mean_first_excluded']):.2f}",19,INK,False,'m')
        p.label(1336,y,f"{float(d['mean_rounds']):.2f}",19,INK,False,'m')
    p.line([(46,730),(1394,730)])
    p.label(48,767,'¹ Mean positions per block where pruning removed the transmitted symbol from the first APP calculation.',17,GRAY)
    p.label(48,804,'Q denotes the calibration percentile. Larger values keep more candidates. The linear rule halves the Q97 minimum weight at 50 reads.',17,GRAY)
    p.label(48,841,'The last two rows use Q97 for every round outside the indicated phase. D-APP evaluates all 256 symbols.',17,GRAY)
    p.label(48,897,'Time sums separately timed decodes, including failed attempts and LDPC iterations. The same blocks appear in every row.',17,INK,True)
    save(p,'pruning')


def by_scale(data):
    p=start('Block errors and decoder time at each error scale',
            '50 reads   /   100 matched blocks in each column   /   each cell gives failed blocks out of 100 and total seconds')
    p.label(50,167,'Decoder',20,INK,True)
    for j,a in enumerate(PAPER[50]):
        p.label(325+141*j,167,f'α = {a/100:.2f}',18,INK,True,'m')
    p.line([(48,195),(1393,195)])
    for i,m in enumerate(METHODS):
        y=241+76*i
        p.label(51,y,LABELS[m],19,{'D-APP':BLUE,'Q97':ORANGE}.get(m,TEAL),True)
        for j,a in enumerate(PAPER[50]):
            d=data[50,f'{a/100:.2f}',m]
            x=325+141*j
            k=int(d['failures'])
            c='#F3F6F9' if not k else '#FAE8D7' if k<5 else '#FAC9A6' if k<15 else '#F59F72'
            p.rect(x-68,y-34,136,68,c)
            p.label(x,y-12,f'{k}%',20,INK,True,'m')
            p.label(x,y+15,f"{float(d['total_s']):,.1f} s",17,GRAY,False,'m')
    p.line([(48,823),(1393,823)])
    p.label(48,852,'Shading groups observed BLER into 0%, 1–4%, 5–14% and 15% or more. A zero count in 100 blocks has a 95% upper limit of 3.62%.',17,GRAY)
    p.label(48,896,'Every row uses the same reads within a column. Times include the first calculation, feedback, all retries and failed decodes.',17,GRAY)
    save(p,'scales')


def transfer(data,common):
    p=start('How the pruning rules transfer across read depths',
            'Cells show failures and total decoder seconds. Methods share blocks within each row. Each read depth uses its own simulated inputs.')
    for i,(y0,title) in enumerate([(155,'Same error scales   /   α = 0.90 and 0.95 combined   /   200 blocks per row'),
                                   (485,'Largest Figure 14 error scale at each depth   /   100 blocks per row')]):
        p.label(48,y0,title,21,INK,True)
        p.label(62,y0+47,'Reads',17,GRAY,True)
        p.label(180,y0+47,'α',17,GRAY,True,'m')
        for j,m in enumerate(SHARED):
            p.label(345+232*j,y0+47,LABELS[m],18,{'D-APP':BLUE,'Q97':ORANGE}.get(m,TEAL),True,'m')
        p.line([(48,y0+69),(1392,y0+69)])
        for k,r in enumerate(DEPTHS):
            a=f'{SCALES[r][-1]/100:.2f}' if i else 'common'
            y=y0+95+49*k
            if not k%2:p.rect(46,y-23,1348,46,SOFT)
            p.label(70,y,str(r),19,INK,True)
            p.label(180,y,a if i else 'Both',17,GRAY,False,'m')
            for j,m in enumerate(SHARED):
                if i:
                    d=data[r,a,measured(r,m)]
                else:d=common[r,a,m]
                p.label(345+232*j,y,f"{d['failures']}   /   {float(d['total_s']):,.1f} s",18,INK,False,'m')
        p.line([(48,y0+268),(1392,y0+268)])
    p.label(48,791,'Linear multiplies the Q97 minimum weight by reads / 100. Adaptive interpolates the calibration percentile from Q99.9 at 50 to Q97 at 100.',17,GRAY)
    p.label(48,832,'Identical policies share measurements at the endpoints. The 50-read samples at α = 0.95 occur in both panels.',17,GRAY)
    p.label(48,882,'Small counts give limited precision. The second panel tests each depth near its own upper range, so α varies with depth.',17,INK,True)
    save(p,'depths')


if __name__=='__main__':
    data=source('summary.csv')
    totals(data)
    by_scale(data)
    transfer(data,source('transfer.csv'))
