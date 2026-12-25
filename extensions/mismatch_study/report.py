"""Typeset the research note with vector figures. Run after analyze.py."""
from pathlib import Path
from reportlab.pdfgen.canvas import Canvas
from reportlab.pdfbase import pdfmetrics as fm
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.colors import HexColor
from reportlab.lib.utils import simpleSplit
import os,csv
ROOT=Path(__file__).resolve().parent
font=Path(os.environ.get('LEV_FONT_DIR','/System/Library/Fonts/Supplemental'))
for n,f in [('R','Arial'),('B','Arial Bold'),('G','Georgia'),('H','Georgia Bold')]:fm.registerFont(TTFont(n,str(font/(f+'.ttf'))))
def data(file,base=ROOT):
    with (base/file).open() as f:return list(csv.DictReader(f))
sm={(int(u['reads']),u['profile'],u['method']):u for u in data('summary.csv')}
sen={(int(u['reads']),u['profile'],u['method']):u for u in data('sensitivity.csv')}
bt={(u['phase'],int(u['reads']),u['profile'],u['method']):u for u in data('beta.csv')}
tr={(int(u['reads']),u['profile'],u['method'],int(u['step'])):u for u in data('trajectories.csv')}
com={(int(u['reads']),u['profile'],u['method']):u for u in data('components.csv')}
cases=['matched','low20','high20','equal_indels','symmetric_sub']
names=['Matched','All rates −20%','All rates +20%','Even indel split','Symmetric substitutions']
AG='D-AGP'; AP='D-APP'; methods=[AG,AP]
W,H=612,792;L=42;R=570;A=528
navy='#142E42';slate='#40596B';grey='#52697A';line='#CFDCE0';paper='#F1F6F7';teal='#00796F';blue='#3655A0';red='#B63F23';sea='#E7F4F0';ros='#FBECE4';white='#FFFFFF'
out=ROOT/'DAGP_DAPP_error_mismatch.pdf'
c=Canvas(str(out),pagesize=(W,H),pageCompression=1)
c.setTitle('Error mismatch in D-AGP and D-APP');c.setAuthor('Decoder research project')
def box(x,y,w,h,col):
    c.setFillColor(HexColor(col));c.rect(x,H-y-h,w,h,stroke=0,fill=1)
def rule(x,y,x2,y2,col=line,w=.6):
    c.setStrokeColor(HexColor(col));c.setLineWidth(w);c.line(x,H-y,x2,H-y2)
def tx(x,y,t,size=10,face='R',col=navy,align='left',maxw=None):
    t=str(t);w=fm.stringWidth(t,face,size)
    if maxw is not None and w>maxw:
        assert w/maxw<1.23,(c.getPageNumber(),t,w,maxw)
        size*=maxw/w;w=maxw
    a=x-({'left':0,'right':w,'center':w/2}[align])
    assert a>=0 and a+w<612.05 and y<=780,(t,a,w,y)
    c.setFillColor(HexColor(col));c.setFont(face,size);c.drawString(a,H-y,t)
def para(y,t,x=L,w=A,size=10.5,lead=15,face='R',col=slate,bottom=None):
    lines=simpleSplit(t,face,size,w)
    for j,s in enumerate(lines):tx(x,y+lead*j,s,size,face,col)
    end=y+(len(lines)-1)*lead
    if bottom and end>bottom:raise AssertionError((c.getPageNumber(),t,end,bottom))
    return end
def title(tag,heading,sub):
    tx(L,34,'DECODER RESEARCH    /    CH-1',8.5,'B',teal)
    tx(R,34,tag.upper(),8.5,'B',grey,'right')
    rule(L,46,R,46,navy,1.1)
    tx(L,84,heading,24,'H',navy,maxw=A)
    para(109,sub,size=11.3,lead=16,bottom=142)
def end(note=''):
    if note:para(713,note,size=8.7,lead=11.3,col=grey,bottom=740)
    rule(L,752,R,752);tx(L,770,'D-AGP  /  D-APP     •     24 DECEMBER 2026',8,'B',grey)
    tx(R,770,f'{c.getPageNumber():02}    /    08',8.5,'B',grey,'right');c.showPage()
def h2(y,t,x=L):tx(x,y,t,13.2,'B')
def table(y,headers,widths,rows,high=None,rh=23,size=9.8,x=L,lefts=(0,),colors=None):
    assert sum(widths)<=A+.1
    for i,items in enumerate([headers]+rows):
        top=y+rh*i;fc=navy
        if not i:box(x,top,sum(widths),rh,navy);fc=white
        elif high and i-1 in high:box(x,top,sum(widths),rh,high[i-1])
        elif i%2==0:box(x,top,sum(widths),rh,paper)
        assert len(items)==len(headers)==len(widths)
        xx=x
        for j,(w,v) in enumerate(zip(widths,items)):
            isleft=j in lefts
            ink=colors.get(j,fc) if colors and i else fc
            tx(xx+7 if isleft else xx+w-7,top+rh/2+3.2,v,size if i else min(9.1,size),'B' if i==0 or j==0 else 'R',ink,'left' if isleft else 'right',w-13)
            xx+=w
    yy=y+rh*(len(rows)+1);rule(x,yy,x+sum(widths),yy);return yy
def mark(x,y,col,square=False,rad=2.65):
    if square:box(x-rad,y-rad,2*rad,2*rad,col)
    else:
        c.setFillColor(HexColor(col));c.circle(x,H-y,rad,stroke=0,fill=1)
def legend(x,y,labels=(AG,AP),cols=(teal,blue),gap=72):
    for i,(v,col) in enumerate(zip(labels,cols)):
        xx=x+i*gap
        rule(xx,y-3,xx+16,y-3,col,1.6);mark(xx+8,y-3,col,i==1)
        tx(xx+22,y,v,9,'B',col)
def plot(x,y,w,h,xs,series,ticks,lab,yfmt=str,cols=(teal,blue),guide=None):
    a=x+27;b=x+w-8;top=y;bot=y+h-20
    X=lambda v:a+(b-a)*(v-xs[0])/(xs[-1]-xs[0])
    Y=lambda v:bot-(bot-top)*(v-ticks[0])/(ticks[-1]-ticks[0])
    for u in ticks:
        rule(a,Y(u),b,Y(u),line,.65)
        tx(a-7,Y(u)+3,yfmt(u),8.4,'R',grey,'right')
    if guide is not None:
        c.setDash(2.5,2.5);rule(X(guide),top,X(guide),bot,grey,.8);c.setDash()
    for v,t in zip(xs,lab):
        if t:tx(X(v),bot+14,t,8.5,'R',grey,'center')
    for j,(ser,col) in enumerate(zip(series,cols)):
        pts=[(X(v),Y(e)) for v,e in zip(xs,ser)]
        assert len(ser)==len(xs) and all(top-.01<=t<=bot+.01 for s,t in pts)
        if j==1:c.setDash(4,2)
        for p1,p2 in zip(pts,pts[1:]):rule(*p1,*p2,col,1.7)
        c.setDash()
        for s,t in pts:mark(s,t,col,j==1,2.4 if j else 2.85)
def s(r,p,m,k):return float(sm[r,p,m][k])
def val(r,p,m,k):return float(sen[r,p,m][k])
def pr(v):return f'{v*100:.2f}%'
def fmt(x):return f'{x:.2f}'
def note(y,head,body,h=74):
    box(L,y,A,h,sea);box(L,y,3,h,teal);tx(L+14,y+20,head,10.8,'B',teal)
    para(y+38,body,L+14,A-28,10.1,13.4,bottom=y+h-7)

# 1
title('01   /   Main result','Error mismatch in D-AGP and D-APP',
      'At 100 reads and α = 1.30, both decoders failed every block when the receiver overestimated all three error rates by 20%. Changing only the assumed insertion share recovered every block.')
h2(161,'Same 20 blocks, same inflated error budget')
para(181,'The simulated channel stayed fixed. A block failed if it contained even one wrong symbol after decoding. The counts at right show the failures for each decoder.',size=10.2,bottom=199)
for j,(label,p) in enumerate([('Original split','high20'),('Even split','even120')]):
    yy=229+j*81
    tx(L,yy,label,11,'B');tx(L,yy+16,'β = 0.298' if not j else 'β = 0.500',9.8,'R',slate)
    for k,m in enumerate(methods):
        y=yy+k*23
        tx(174,y,m,9,'B',(teal,blue)[k])
        for i in range(20):
            box(220+i*14,y-10,11.4,12,red if i<s(100,p,m,'failures') else '#B0DED4')
        tx(R,y,f"{int(s(100,p,m,'failures'))} / 20",12,'B',red if not j else teal,'right')
    if j==0:rule(L,278,R,278)
rule(L,356,R,356)
tx(L,375,'Each square represents one block.',9,'B',slate)
box(234,366,10,10,red);tx(250,375,'Failed',9,'R',grey);box(305,366,10,10,'#B0DED4');tx(321,375,'Correct',9,'R',grey)
h2(410,'What changed inside the receiver')
table(425,['At α = 1.30','Insertion','Deletion','Indel total','Substitution'],[166,79,79,101,103],[
    ['True channel','2.21%','5.20%','7.41%','5.59%'],
    ['+20%, original split','2.652%','6.240%','8.892%','6.708%'],
    ['+20%, even split','4.446%','4.446%','8.892%','6.708%']],{1:ros,2:sea},rh=24)
para(548,'With the original split, both methods exhausted 20 rounds on every block. With the even split, D-AGP averaged 1.35 rounds and D-APP averaged 1.30. The exact paired test gives p = 0.00000191 for each decoder. A result of 0/20 still allows a true failure rate as high as 16.8% at the 95% confidence level.',bottom=597)
note(616,'What to tune first','Keep the asymmetric substitution model and test an even insertion–deletion split as a receiver setting. At 50 reads, also test a wider D-AGP shortlist if the estimated error rates may be too low.',h=75)
end('These are paired CH-1 simulations with known drift limits. β is the receiver’s insertion share among insertions and deletions. Changing β also recalibrates D-AGP’s cutoff. The physical channel never changes within a comparison.')
# 2
title('02   /   Paired block results','The direction of the error matters',
      'Underestimating the rates helped both decoders at 100 reads. At 50 reads it made D-AGP slower and less reliable in this sample, while D-APP finished faster.')
h2(159,'Failures, mean rounds and mean decoding seconds')
para(178,'Each row uses the same 20 blocks within its setting. AGP and APP here denote the two damped decoders, D-AGP and D-APP. Times include retries and failed attempts.',size=10.1,bottom=199)
for j,r in enumerate((50,100)):
    y=215+j*183
    tx(L,y,('50 reads   /   α = 0.90' if j==0 else '100 reads   /   α = 1.30'),10.7,'B',teal)
    rows=[]
    for p,nm in zip(cases,names):
        rows.append([nm]+[str(int(s(r,p,m,'failures')))+' / 20' for m in methods]+[fmt(s(r,p,m,k)) for k in ['rounds','pilot_sec_per_block'] for m in methods])
    table(y+10,['Receiver model','AGP fail','APP fail','AGP rnd','APP rnd','AGP sec','APP sec'],[156,62,62,62,62,62,62],rows,{2:ros,3:sea},rh=23,size=9.5,colors={1:teal,2:blue})
h2(582,'Which method is more robust?')
para(603,'At 50 reads, the −20% case added 10 percentage points of block error for D-AGP and removed 5 for D-APP. The difference in changes was 15 points, with a paired bootstrap interval of −10 to +45 points. None of the ten direct decoder comparisons reached p < 0.05.',bottom=650)
para(663,'At 100 reads and +20%, D-AGP took about half as long because it scored fewer candidates. It still failed on every block. The higher priority here is fixing alignment.',bottom=694)
end('“All rates” multiplies the three nominal rates together. The even split preserves the true total indel rate. Symmetric substitutions divide the correct substitution rate equally over the three wrong bases. Times are from the original four-worker pilot only.')

# 3
title('03   /   Where mismatch enters','Deletion errors drive the largest shift',
      'On 32 new words per setting, increasing the assumed deletion rate alone caused the largest deterioration in first-pass evidence among the individual rate changes tested.')
h2(161,'First-pass log loss as all rates change')
legend(438,161)
para(180,'Lower is better. The horizontal axis shows the percentage error in the assumed rates. Vertical scales differ.',size=9.8)
for j,r in enumerate([50,100]):
    x=L+273*j
    tx(x,208,['50 reads   /   α = 0.90','100 reads   /   α = 1.30'][j],10.3,'B')
    xs=[-20,-10,-5,0,5,10,20]
    plot(x,226,249,145,xs,[[val(r,'all'+str(t+100),m,'nll') for t in xs] for m in methods],
         [2,2.5,3,3.5,4] if not j else [0,3,6,9,12,15],['−20','−10','−5','0','+5','+10','+20'],guide=0)
para(388,'At 100 reads, even a 5% overestimate raised mean loss by 0.98 nats for D-AGP (95% interval 0.32 to 1.75) and 1.90 for D-APP (0.76 to 3.22). The corresponding changes at 50 reads were 0.003 and 0.047.',size=10.1,lead=14,bottom=420)
h2(446,'Change in log loss when one rate is 20% too high')
def signed(v):return ('+' if v>0 else '−')+f'{abs(v):.2f}'
table(461,['Rate changed','50  /  AGP','50  /  APP','100  /  AGP','100  /  APP'],[148,95,95,95,95],
    [[name]+[signed(val(r,p,m,'nll_delta')) for r in [50,100] for m in methods] for name,p in [('Insertion','ins120'),('Deletion','del120'),('Substitution','sub120'),('All three','all120')]],{1:ros},rh=22.5)
para(599,'These are equal relative changes. At α = 1.30 they add 0.442, 1.040 and 1.118 percentage points to insertion, deletion and substitution respectively. For deletion alone, the 95% intervals are +3.73 to +6.27 nats for D-AGP and +7.01 to +10.83 for D-APP at 100 reads.',bottom=646)
para(668,'At 100 reads with an even split, a 20% scale overestimate raised loss by only 0.009 nats for D-AGP and 0.033 for D-APP, measured against the correct scale with that same split.',size=10.3,bottom=690)
end('Log loss is the mean of −ln(max(gamma on the transmitted symbol, 10^(-12))), in nats per symbol. Paired intervals resample whole 128-symbol words. The curves join tested points before LDPC correction. No intermediate block failure rates were inferred.')
# 4
title('04   /   Rates and insertion share','An even split reduces sensitivity',
      'Holding the total assumed indel rate fixed, assigning half to insertions and half to deletions made both algorithms much less sensitive to errors in the estimated scale.')
h2(161,'Block failures across the six receiver settings')
para(180,'Each entry gives failures out of 20, followed by mean rounds in parentheses. All six settings use the same underlying blocks at each read depth. D-AGP uses Q97.',size=10.2,bottom=198)
rows=[]
for b,ps in [('0.298',['low20','matched','high20']),('0.500',['even80','equal_indels','even120'])]:
    for tag,p in zip(['−20%','Correct','+20%'],ps):
        rows.append([b,tag]+[f"{int(s(r,p,m,'failures'))}   ({s(r,p,m,'rounds'):.2f})" for r in [50,100] for m in methods])
table(212,['Share β','Scale','50  /  AGP','50  /  APP','100  /  AGP','100  /  APP'],[60,68,100,100,100,100],rows,{2:ros,5:sea},rh=22.6,lefts=(0,1))
para(395,'At +20% and 50 reads, the even split recovered 10 D-AGP blocks and five D-APP blocks, with no losses (paired p = 0.002 and 0.063). At 100 reads both recovered all 20. Compared with the fully matched receiver, the smaller differences remain uncertain.',size=10.3,lead=14.5,bottom=439)
h2(464,'Which part of the +20% error caused the failures?')
para(483,'The first eight blocks per setting were decoded with one component changed at a time. All four columns below use precisely that subset, including the controls.',size=10.2,bottom=504)
rows=[]
for p,lbl in [('matched','Matched'),('indel120','Indel rates +20%'),('sub120','Substitution rate +20%'),('high20','All rates +20%')]:
    rows.append([lbl]+[com[r,p,m]['failures']+' / 8' for r in [50,100] for m in methods])
table(514,['Original split','50  /  AGP','50  /  APP','100  /  AGP','100  /  APP'],[168,90,90,90,90],rows,{1:ros},rh=21)
para(646,'At 100 reads, inflating just the indel rates reproduced all eight failures for each decoder. Compared with increasing only substitutions, this cost seven blocks for D-AGP and eight for D-APP (p = 0.016 and 0.0078). The 50-read comparison is less decisive.',bottom=691)
end('In the even-split rows, “scale” refers to the total indel rate and the substitution rate. Individual insertion and deletion probabilities change with β. A cell of 8/8 has an exact two-sided 95% lower bound of 63.1%.')
# 5
title('05   /   D-AGP screening','A wider shortlist helps at low estimates',
      'At 50 reads and α = 0.90, a receiver that assumed rates 20% too low pruned more true symbols. Relaxing the cutoff reduced the number of retries.')
h2(159,'How many of the 20 blocks finished correctly?')
legend(421,159,('Q97','Q99'),gap=69)
xs=[1,2,3,4,5,6,8,10,12,15,20]
plot(L,185,A-4,157,xs,[[int(tr[50,p,AG,j]['solved']) for j in xs] for p in ['low20','low20wide']],[0,5,10,15,20],list(map(str,xs)))
tx(306,359,'Completed decoding rounds, with rates underestimated by 20%',9.2,'B',grey,'center')
h2(393,'The cost of keeping more candidates')
qrows=[]
for name,p in [('Matched, Q97','matched'),('Matched, Q99','matchedwide'),('−20%, Q97','low20'),('−20%, Q99','low20wide')]:
    qrows.append([name,f"{s(50,p,AG,'k'):.1f}",pr(s(50,p,AG,'miss')),fmt(s(50,p,AG,'rounds')),f"{s(50,p,AG,'iterations'):.1f}",f"{int(s(50,p,AG,'failures'))} / 20"])
table(408,['D-AGP setup','Candidates','Truth missed','Rounds','LDPC steps','Failures'],[121,88,91,69,85,74],qrows,{2:ros,3:sea},rh=22.5)
para(544,'Under −20% mismatch, Q99 kept 24 more candidates per position on average. It recovered five blocks and lost none (p = 0.0625). The mean reduction was 5.75 rounds, with a paired 95% interval of 3.05 to 8.90. The matched control also improved, so part of the gain is independent of mismatch.',size=10.3,lead=14.8,bottom=591)
note(610,'When the alignment fails, widening can hurt','At 100 reads and +20%, Q97 missed fewer true symbols than under the matched model (2.58% versus 3.09%), yet every block failed. On fresh words, Q99 raised first-pass loss from 7.87 to 8.96 nats in that setting. Full Q99 block results there remain untested.',h=88)
end('Q97 and Q99 are percentiles of true-symbol scores on training words generated under the assumed model. The same cutoff is applied on retries. Candidate count and truth missed are first-pass means. Rounds and LDPC steps include failures.')
# 6
title('06   /   Evidence across error scales','How far should the split move?',
      'The broader sweep supports β = 0.50 as a starting point. At a harder 100-read setting, both 0.55 and 0.60 improved the outcome for D-AGP.')
h2(160,'Initial sweep • failed blocks out of 24')
legend(438,160)
xs=[17/57,.35,.40,.45,.50,.55,.60,.70]
labels=['.298','.35','.40','.45','.50','.55','.60','.70']
for j,r in enumerate([50,100]):
    x=L+273*j
    tx(x,186,['50 reads   /   α = 0.90, 0.95, 1.05','100 reads   /   α = 1.30, 1.50, 1.65'][j],10,'B')
    plot(x,205,250,148,xs,[[int(bt['sweep',r,p,m]['failures']) for p in ['matched']+['0'+v for v in labels[1:]]] for m in methods],[0,5,10,15,20],labels,guide=.50)
tx(306,369,'Assumed insertion share β, with eight paired blocks per α',9.2,'B',grey,'center')
para(394,'At 100 reads, failures fell from 16 and 17 at the physical share to zero for both at 0.50. In a separate 36-block check per depth, 50-read failures changed from six to five for both at 0.55. The 100-read alternatives tied 0.50 at zero failures.',size=10.2,lead=14.5,bottom=442)
h2(464,'Independent repeat • 100 reads at α = 1.80')
rep=[]
for p in ['0.50','0.55','0.60']:
    row=[p]
    for k in ['failures','rounds','seconds_per_block']:
        for m in methods:
            v=bt['repeat',100,p,m][k]
            row.append(v+' / 24' if k=='failures' else fmt(float(v)))
    rep.append(row)
table(480,['β','AGP fail','APP fail','AGP rnd','APP rnd','AGP sec','APP sec'],[48,80,80,80,80,80,80],rep,{2:sea},rh=23)
para(597,'At 0.60 versus 0.50, D-AGP recovered nine blocks with no losses (p = 0.0039). D-APP recovered seven and lost one (p = 0.0703). Mean decoding time fell 71% and 63%, respectively. The difference between 0.55 and 0.60 was just one net block for each method.',size=10.5,lead=15,bottom=649)
para(668,'The two read depths cover different noise ranges. Within each depth, compare β values on paired blocks. A unique optimum cannot be inferred from this grid.',bottom=693)
end('The confirmation compared 0.50 against 0.55 for both 50-read methods and against 0.55 for D-AGP and 0.60 for D-APP at 100 reads. A 12-block high-noise pilot preceded the independent 24-block repeat. Seconds are means within that repeat.')

# 7
title('07   /   Mechanism test','Why does reversing the split matter?',
      'Swapping the insertion and deletion rates should leave an idealized length-conditioned calculation unchanged. The project’s first pass breaks that symmetry when reads influence one another’s alignment.')
h2(163,'A symmetry test with β = 0.40 and 0.60')
para(184,'For a path with I insertions, D deletions and S stays, let i and d denote the two assumed rates. With an interior stay probability of 1 − i − d everywhere, the path prior is proportional to the first expression below. Swapping i and d gives the ratio on the right.',bottom=224)
box(L,239,A,46,paper)
parts=[('i',0),('I',1),(' d',0),('D',1),(' (1 − i − d)',0),('S',1),('      →      ratio = (i / d)',0),('I − D',1),('  =  (i / d)',0),('length − 128',1)]
widths=[fm.stringWidth(t,'B',9 if e else 13) for t,e in parts]
pos=306-sum(widths)/2
for (t,e),ww in zip(parts,widths):
    tx(pos,268-6*e,t,9 if e else 13,'B');pos+=ww
para(305,'All paths reaching the same length share that ratio, so it cancels on normalization. In the actual model, forbidden boundary moves become stays. In addition, intermediate messages use other reads before both endpoints have been combined. We disabled each feature separately.',size=10.2,bottom=349)
h2(378,'How much the output moved after the swap')
para(397,'Mean total variation between the two 256-symbol output distributions, averaged over positions and 24 new words at 100 reads and α = 1.65. Zero means identical evidence. One is the largest possible shift.',size=10,lead=14,bottom=418)
table(430,['Other reads guide drift','Boundary rule','Full alphabet','Fixed Q97 mask'],[159,133,112,124],[
    ['Yes','Redirect','0.540730','0.478625'],['Yes','Discard','0.535738','0.482278'],
    ['No','Redirect','0.000224','0.000183'],['No','Discard','< 0.000001','< 0.000001']],{0:ros,2:sea,3:sea},rh=22,lefts=(0,1))
para(564,'With ordinary messages, switching to 0.60 cut full-alphabet log loss from 8.36 to 1.68 nats. The paired reduction was 6.68 nats (95% interval 4.81 to 8.51). With a fixed Q97 mask, the reduction was 5.04 (3.46 to 6.63). These changes occur before any LDPC feedback.',bottom=610)
para(634,'The large change persisted with boundary redirection disabled. It nearly vanished when drift updates stopped using other reads. That control also made full-alphabet symbol error reach 96.9%. Turning off those messages would sacrifice essential information.',bottom=689)
end('The fixed mask was computed from the matched model once per word. “Discard” drops the forbidden transition mass and conditions on the endpoint. This diagnostic isolates first-pass sensitivity for a complementary swap. It does not explain every mismatch.')
# 8
title('08   /   Interpretation and methods','What the evidence supports',
      'For this CH-1 implementation, tune the assumed insertion share separately from the total error scale. Keep the asymmetric substitution matrix. Check block recovery and decoder work together.')
h2(159,'Two distinct failure mechanisms')
para(181,'Alignment. In the archived 48-word test at 100 reads, the fraction of internal drift states estimated correctly fell from 83.4% to 70.2% for D-AGP and from 80.7% to 57.8% for D-APP under +20% mismatch. Even after 20 rounds, the median error count was about 1,209 symbols out of 2,048 for each method.',bottom=224)
para(248,'Substitution structure. Making the three wrong bases equally likely left those alignment scores within 0.3 percentage points of matched. Yet failures rose from 1 to 9 for D-AGP and from 2 to 6 for D-APP. Preserving the overall substitution rate alone loses information about which symbols best explain a read.',bottom=296)
h2(329,'Design and verification')
para(350,'The CH-1 error scale α sets insertion, deletion and substitution rates to 0.017α, 0.040α and 0.043α. We held the true drift intervals fixed at [−10, 4] and [−14, 6] in the two main settings. Each pair reused the same codeword and reads. A failure means any wrong final symbol.',size=10.2,lead=14.3,bottom=395)
para(414,'Both decoders use the w41 alphabet, 16 words of 128 symbols, a GF(256) LDPC code with 1,280 information symbols and matrix seed 0, posterior feedback, geometric damping of 0.5 and up to 20 rounds of 20 iterations. D-APP evaluates all 256 symbols. D-AGP uses ridge penalty 4, a cutoff trained on 48 independent words per model and a 1% probability tail for omitted symbols.',size=10.2,lead=14.3,bottom=471)
para(492,'The analysis covers 196 distinct block inputs, 1,936 decodes and 10,494 rounds. This includes 244 new decodes on existing inputs. No wrong block passed parity. Thirty new first-pass comparisons agreed with the NumPy reference on every hard choice. The largest absolute probability difference was below 1.3 × 10^(-12).',size=10.2,lead=14.3,bottom=553)
h2(576,'How much to trust the differences')
para(597,'We used exact binomial intervals, two-sided exact tests on discordant pairs and 10,000 paired bootstrap draws of blocks or words. Only the two +20% results at 100 reads passed Holm correction across the 16 original comparisons with matched rates. Follow-up tests are exploratory.',size=10.2,lead=14.3,bottom=643)
para(661,'The results cover one simulated channel and code. The strongest validation would use fresh blocks, a second LDPC matrix and uncertain drift limits, with β and cutoff choices fixed in advance.',size=10.2,lead=14.3,bottom=691)
end('Project evidence comes from channel_mismatch, beta_sweep, the paired Q99 control in pruning50, and new mismatch_study simulations. The accompanying archive contains the source histories, comparisons and figures as reproducible code.')
c.save()

