"""Static SVG and high-resolution PNG figures using the project's existing chart style."""
from html import escape
from xml.etree import ElementTree
import math
from . import ROOT
from .verify import rows
from . import screen as sc, validate as v
from posterior_waterfall.plot import Plot,INK,GRAY,RULE

BLUE='#245A96'
RUST='#AD471C'
TEAL='#007460'
LIGHT='#EFF5F8'
NAMES={'D-APP':'D-APP','Q97':'Original Q97','Retry99.9':'Q97 then Q99.9',
       'Q99.9':'Q99.9 throughout','Adaptive':'Depth interpolation','Selected':'Selected by depth'}


def start(title,description):
    p=Plot()
    p.svg[1:3]=[f'<title>{escape(title)}</title>',f'<desc>{escape(description)}</desc>']
    p.label(47,49,title,34,INK,True)
    p.label(47,91,description,18,GRAY)
    p.line([(46,122),(1394,122)])
    return p


def save(p,filename):
    vector='\n'.join(p.svg+['</svg>'])+'\n'
    ElementTree.fromstring(vector)
    (ROOT/(filename+'.svg')).write_text(vector)
    p.im.save(ROOT/(filename+'.png'))


def figures():
    info={(b['r'],b['group'],b['method']):b for b in rows('summary.csv') if b['group']!='scale'}
    paired={(b['r'],b['group'],b['baseline'],b['method']):b for b in rows('paired.csv') if b['group']!='scale'}
    def get(r,m='Selected',g='all'):return info[str(r),g,m]
    def cost(r,ref='Q97',g='all'):return paired[str(r),g,ref,'Selected']
    def cell(b):
        return f"{b['failures']}   /   {float(b['total_seconds']):,.1f} s"
    p=start('D-AGP pruning at 60 to 100 reads',
            '1,160 fresh blocks   /   each method saw identical reads within a block   /   damped posterior feedback   /   N = 2,048   /   M = 768')
    p.label(47,155,'Failed blocks and total decoder time',23,INK,True)
    p.label(1392,155,'Cutoffs are calibration percentiles for the first round and retries.',17,GRAY,False,'r')
    heads=['Reads','Blocks','First / retry','D-APP','Original Q97','Selected D-AGP','Time vs Q97']
    xs=[100,242,423,668,908,1142,1318]
    for x,h,c in zip(xs,heads,[GRAY,GRAY,GRAY,BLUE,RUST,TEAL,GRAY]):
        p.label(x,201,h,17,c,True,'m')
    p.line([(46,223),(1394,223)])
    for i,r in enumerate((*sc.DEPTHS,'all')):
        y=249+45*i
        if not i%2 or i==5:p.rect(46,y-21,1348,42,'#DFEDEA' if i==5 else LIGHT)
        b=get(r)
        diff=float(cost(r)['time_ratio'])-1
        vals=[str(r) if i<5 else 'All',f"{int(b['blocks']):,}",b['policy'].replace('/',' / '),
              cell(get(r,'D-APP')),cell(get(r,'Q97')),cell(b),f'{diff:+.1%}']
        for x,val,c in zip(xs,vals,[INK,GRAY,INK,BLUE,RUST,TEAL,TEAL if diff<0 else RUST]):
            p.label(x,y,val,18,c,True,'m')
    p.line([(46,506),(1394,506)])
    p.label(47,546,'Time relative to original Q97',22,INK,True)
    p.label(752,546,'Largest error scale at each depth',22,INK,True)
    p.label(48,580,'Values below 1 favor the selected cutoff. Bars show 95% intervals.',16,GRAY)
    p.label(753,580,'Failed blocks out of 100 at the upper endpoint',16,GRAY)
    ticks=[float(cost(r)[k]) for r in sc.DEPTHS for k in ('ratio_low95','ratio_high95')]+[1]
    lo,hi=math.floor(min(ticks)*10)/10,math.ceil(max(ticks)*10)/10
    if hi==1:hi=1.1
    def point(t):return 125+(t-lo)*480/(hi-lo)
    for k in range(round(10*lo),round(10*hi)+1):
        x=point(k/10)
        p.line([(x,632),(x,822)],GRAY if k==10 else RULE,2 if k==10 else 1)
        p.label(x,617,f'{k/10:.1f}',15,GRAY,k==10,'m')
    for x,t,c in zip([790,899,1020,1160,1313],['Reads','α','D-APP','Q97','Selected'],[GRAY,GRAY,BLUE,RUST,TEAL]):
        p.label(x,617,t,16,c,True,'m')
    p.line([(751,635),(1393,635)])
    for i,r in enumerate(sc.DEPTHS):
        y=658+i*38
        b=cost(r)
        p.label(87,y,str(r),17,INK,True,'r')
        left,mid,right=[point(float(b[k])) for k in ('ratio_low95','time_ratio','ratio_high95')]
        p.line([(left,y),(right,y)],TEAL,2)
        for x in (left,right):p.line([(x,y-5),(x,y+5)],TEAL,2)
        p.rect(mid-5,y-5,10,10,TEAL)
        p.label(682,y,f"{float(b['time_ratio']):.3f}",16,TEAL,True,'r')
        if not i%2:p.rect(752,y-17,640,34,LIGHT)
        ep=[str(r),get(r,'Selected','peak')['alpha']]+[get(r,m,'peak')['failures'] for m in ('D-APP','Q97','Selected')]
        for x,val,c in zip([790,899,1020,1160,1313],ep,[INK,GRAY,BLUE,RUST,TEAL]):
            p.label(x,y,val,17,c,True,'m')
    p.line([(46,844),(1394,844)])
    p.label(47,872,'The 38 Figure 14 conditions each contribute 20 blocks, plus 80 extra at the largest α per depth. The two panels use overlapping samples.',16,GRAY)
    p.label(47,908,'Time includes all retries and failures. Intervals use paired bootstrap samples. Small failure counts limit conclusions about BLER.',16,GRAY)
    save(p,'comparison')

    p=start('First-round and retry policies on fresh blocks',
            'Each cell gives failed blocks and total decoder seconds. D-AGP policies differ only in the pruning cutoff. Smaller values are better.')
    p.label(47,160,'All validation blocks',23,INK,True)
    p.label(1390,160,'The largest scale contributes 100 blocks at each depth.',16,GRAY,False,'r')
    for i,r in enumerate(sc.DEPTHS):
        x=397+i*220
        p.label(x,204,f'{r} reads',19,INK,True,'m')
        p.label(x,234,get(r)['blocks']+' blocks',16,GRAY,False,'m')
    p.line([(46,255),(1392,255)])
    for j,m in enumerate(v.LABELS):
        y=298+j*80
        if j%2==0 or m=='Selected':p.rect(46,y-37,1348,74,'#E4F2EF' if m=='Selected' else LIGHT)
        col={'D-APP':BLUE,'Q97':RUST,'Selected':TEAL}.get(m,INK)
        p.label(63,y,NAMES[m],19,col,True)
        for i,r in enumerate(sc.DEPTHS):
            b=get(r,m)
            x=397+i*220
            p.label(x,y-13,cell(b),18,col,True,'m')
            p.label(x,y+15,b['policy'].replace('/','  /  ') if m!='D-APP' else 'All symbols',16,GRAY,False,'m')
    p.line([(46,747),(1392,747)])
    p.label(48,786,'The smaller line in each cell gives the first and retry percentiles. The interpolation runs from Q99.9 at 50 reads to Q97 at 100.',17,GRAY)
    p.label(48,832,'Selection used separate tuning blocks. Identical cutoff pairs share one timing and one outcome per block.',17,GRAY)
    p.label(48,889,'The number of blocks and range of error scales differ between depths. Compare policies within a column.',17,INK,True)
    save(p,'policies')


if __name__=='__main__':figures()
