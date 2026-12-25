"""Vector figures and report. Run from the project root after analyze and verify."""
from pathlib import Path
from reportlab.pdfgen import canvas
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.colors import HexColor
from reportlab.lib.utils import simpleSplit
from statistics import mean
import json,csv,math,os
P=Path(__file__).resolve().parent
fontpath=Path(os.environ.get('AGP_FONTS','/System/Library/Fonts/Supplemental'))
for face,filename in [('Book','Arial.ttf'),('Heavy','Arial Bold.ttf')]:
    pdfmetrics.registerFont(TTFont(face,str(fontpath/filename)))
W,H=630,826
ink='#152f45';blue='#2669a5';jade='#007565';red='#b04423';slate='#526a7d';gold='#966426';fog='#f0f5f7';line='#d3e0e5';ice='#dcf3ee';white='#ffffff'
def rect(x,y,w,h,color):
    c.setFillColor(HexColor(color));c.rect(x,H-y-h,w,h,fill=1,stroke=0)
def rule(x,y,x1,y1,col=line,lw=.6):
    c.setStrokeColor(HexColor(col));c.setLineWidth(lw);c.line(x,H-y,x1,H-y1)
def dot(x,y,size,col):
    c.setFillColor(HexColor(col));c.circle(x,H-y,size,fill=1,stroke=0)
def t(x,y,text,size=10,col=ink,b=False,align='l'):
    face='Heavy' if b else 'Book';v=str(text)
    w=pdfmetrics.stringWidth(v,face,size)
    left=x if align=='l' else x-w if align=='r' else x-w/2
    assert left>=18 and left+w<W-17,(v,left,w)
    c.setFont(face,size);c.setFillColor(HexColor(col));c.drawString(left,H-y,v)
def para(y,text,size=10.6,x=38,w=554,col=ink,leading=15.2,b=False):
    for s in simpleSplit(text,'Heavy' if b else 'Book',size,w):
        t(x,y,s,size,col,b);y+=leading
    return y
def page(label,title,desc):
    t(38,35,'DNA STORAGE     /     ADAPTIVE GEOMETRIC PRUNING',9,jade,True)
    t(592,35,label.upper(),9,slate,True,'r');rule(38,46,592,46)
    t(38,81,title,23,ink,True)
    return para(106,desc,11.3,col=slate,leading=16)
def finish():
    rule(38,786,592,786);t(38,804,'CH-1   /   w41   /   GF(256) LDPC                                     Simulation study     •     24 December 2026',8.5,slate)
    t(592,804,'%02d'%c.getPageNumber(),9,jade,True,'r');c.showPage()
def sub(y,title):
    t(38,y,title,13,ink,True)
def tab(y,heads,rows,widths,h=22,size=9.5,highlight=(),left=(0,)):
    assert sum(widths)==554
    for j,vals in enumerate([heads]+rows):
        active=j and vals[0] in highlight
        rect(38,y,554,h,ink if not j else ice if active else white if j%2 else fog)
        x=38
        for k,(v,w) in enumerate(zip(vals,widths)):
            face=('Heavy' if j==0 or active else 'Book')
            fs=min(size,(w-10)/max(.1,pdfmetrics.stringWidth(str(v),face,1)))
            if fs<7.1:print('small',fs,v)
            t(x+6 if k in left else x+w-6,y+h/2+size*.34,v,fs,white if not j else ink,face=='Heavy','l' if k in left else 'r')
            x+=w
        y+=h
    rule(38,y,592,y)
    return y
def note(y,txt):
    n=len(simpleSplit(txt,'Book',10.2,529))
    rect(38,y,554,n*14+16,ice);rect(38,y,3,n*14+16,jade)
    para(y+17,txt,10.2,50,529,ink,14)
    assert y+n*14+16<782,(y,n)
def data(file):
    with (P/file).open() as f:return list(csv.DictReader(f))
def load(file):return json.loads((P/file).read_text())
def num(d,k):return float(d[k])
def fmt(d,k,n=1):return f'{float(d[k]):.{n}f}'
def pct(x):return f'{100*float(x):.1f}%'
def series(x,y,w,h,values,xticks,yticks,title,colors,labels=False):
    t(x,y,title,10.2,ink,True)
    x+=27;w-=33;y+=16;h-=34
    xx=lambda z:x+(z-xticks[0])*w/(xticks[-1]-xticks[0])
    yy=lambda z:y+h-(z-yticks[0])*h/(yticks[-1]-yticks[0])
    for v in yticks:
        rule(x,yy(v),x+w,yy(v));t(x-6,yy(v)+3,f'{v:g}',8.4,slate,False,'r')
    for v in xticks:t(xx(v),y+h+14,f'{v:.2f}',8,slate,False,'c')
    for arr,col in zip(values,colors):
        for (a,p),(b,q) in zip(arr,arr[1:]):rule(xx(a),yy(p),xx(b),yy(q),col,1.7)
        for a,p in arr:dot(xx(a),yy(p),2.5,col)
def legend(y,items):
    x=38
    for label,col in items:
        dot(x+4,y-3,3,col);t(x+13,y,label,9,col,True);x+=pdfmetrics.stringWidth(label,'Heavy',9)+33
def archive():
    page('Prior experiments','Read depth changes the cost of pruning','I rechecked the four shared policies on 1,960 archived blocks across 46 settings. The 50-read and higher-depth experiments used different workloads and timing sessions.')
    rows=data('history_by_depth.csv')
    sub(164,'Time relative to Q97 first and Q99.9 on retries')
    t(38,185,'Q99.9 throughout, with pointwise 95% paired bootstrap intervals',10,slate)
    x=lambda z:145+(z-.75)*760
    for v in [.8,.9,1.,1.1,1.2]:
        rule(x(v),201,x(v),346,slate if v==1 else line,1 if v==1 else .5)
        t(x(v),363,f'{v:.1f}×',8.7,slate,False,'c')
    for i,d in enumerate([v for v in rows if v['method']=='Wide']):
        y=213+i*24;v=num(d,'time_ratio');col=jade if v<1 else red
        t(38,y+3,d['r']+' reads',10,ink,True)
        rule(x(num(d,'ratio_low95')),y,x(num(d,'ratio_high95')),y,col,2)
        dot(x(v),y,3.7,col);t(592,y+3,f'{v:.3f}×',9.6,col,True,'r')
    sub(397,'Observed block failures by depth')
    records=[]
    for r in ['50','60','70','80','90','100']:
        group=[z for z in rows if z['r']==r];records.append([r,group[0]['blocks']]+[v['failures'] for v in group])
    tab(412,['Reads','Blocks','Original','TwoStage','Wide','Full'],records+[['Total','1,960','71','0','4','12']],[76,82,95,101,100,100],21,10,['Total'])
    para(607,'At 50 reads through α = 0.85, Wide took 272.1 s versus 387.4 s for TwoStage, with zero failures for both on 600 blocks. At α = 0.90 and 0.95 together, Wide took 251.0 s and failed four times. TwoStage took 213.2 s with no failures. The split was chosen after inspecting these data.')
    note(679,'A separate 100-read archive tested a fixed first-pass probability of 0.0007. With 20 rounds, the capped exponential retry rule failed 1/600 blocks, logistic failed 4/600 and fixed failed 13/600. One undetected failure was common to all three. These runs motivated the Curve comparator.')
    finish()
def maths():
    page('Calibration','What the cutoff actually controls','A larger negative-log cutoff admits more symbols. Screening changes both alignment and APP evaluation. Restoring a small tail probability does not undo a changed alignment.')
    sub(159,'1    Score each recipe and keep at least one candidate')
    para(181,'At position i, let d be the ridge-based negative log weight and F the damped feedback. Normalize exp(−d) × F over the 256 recipes to obtain w. Use uniform F initially. The mask is',10.6)
    rect(38,215,554,38,fog);t(52,239,'Keep c if  −ln w(c)  ≤  max{ τ,  min over j of [−ln w(j)] }.',13,blue,True)
    para(273,'Q97 sets τ to the 97th percentile of true-symbol scores from 48 simulated words for each depth and scale. Q99.9 uses the same 6,144 positions, leaving only about six observations in the extreme tail. Reusing that cutoff after feedback does not guarantee 99.9% retry coverage.')
    sub(341,'2    Separate the loss of screening from the loss of decoding')
    para(362,'If w is a calibrated posterior and one retained candidate costs 1 while an omission costs λ, the expected loss of a list A is |A| + λ(1 − Σ over A of w). Adding c changes this by 1 − λw(c). This yields the probability threshold 1/λ. Real decoder cost depends on retries and its scores are approximate. The end-to-end tests measure that gap.')
    sub(444,'3    Check the two proposed information and error budgets')
    para(466,'The earlier error budget clips 0.2(0.25 − p)/(1 − p) to [0.001, 0.05], where p is the raw unpruned APP symbol error rate. Calibration gave p between 0.480 and 0.691. Every setting therefore uses Q99.9 first. Paired with wide retries it is exactly the Wide arm.')
    para(530,'The soft score J = 8 + mean log₂ max(g(true), 10⁻¹²) uses the inner APP probability g after tail redistribution. The design rate is 1 − 768/2,048 = 0.625, or five information bits per symbol. J can be negative under miscalibration. It is a log score, not a capacity measurement.')
    para(598,'Info takes the smallest candidate percentile with J ≥ 5.1 and falls back to the highest J. Relative takes the smallest percentile within 0.10 bit of the best. Both use a five-point grid of Q90, Q95, Q97, Q99 and Q99.9. Each setting used six independent calibration blocks.')
    note(671,'Only 3 of 12 settings met the 5.1-bit target. At 50 reads and α = 0.95, the earlier TwoStage run had J ≈ 4.50 yet recovered all 100 blocks. Feedback can recover a weak first pass. A fixed bit target alone would miss that behavior.')
    finish()
def screens():
    page('Candidate lists','Score thresholds beat fixed list sizes','I calibrated four screens to roughly 97% true-symbol coverage and tested them on 1,152 new 128-symbol words. Each setting contributes the same number of positions.')
    stats=data('local_screens.csv')
    methods=['Score','Mass','Gap','Rank'];short=['Normalized score','Cumulative mass','Gap from best','Fixed rank']
    sub(163,'Mean number of retained recipes out of 256')
    for j,(m,label) in enumerate(zip(methods,short)):
        rows=[v for v in stats if v['method']==m]
        v=mean(num(d,'mean_k') for d in rows)
        y=186+j*33
        t(38,y+12,label,10,ink,True)
        rect(162,y,302,16,fog);rect(162,y,302*v/150,16,jade if j==0 else blue)
        t(478,y+12,f'{v:.1f}',10,ink,True);t(592,y+12,f"{100*mean(num(d,'coverage') for d in rows):.2f}% kept true",9.3,slate,False,'r')
    para(331,'A fixed rank used about 32% more candidates than the normalized score for similar observed retention. The mass rule came close. These are initial list measurements only. They exclude sorting, alignment, retries and LDPC time.')
    sub(401,'How the four screens define a candidate')
    text=[
      ('Normalized score','Keep if −ln w(c) is below its calibrated cutoff. Renormalization accounts for the density of nearby recipes.'),
      ('Cumulative mass','Sort by decreasing weight and retain the prefix up to and including the crossing candidate. Calibrate the mass preceding the true symbol.'),
      ('Gap from best','Threshold the difference in negative log weight from the best candidate. This gives a relative likelihood test.'),
      ('Fixed rank','Retain the first k candidates by weight. Set k to the upper empirical 97th percentile of the true rank at each depth and scale.')]
    for j,(m,v) in enumerate(text):
        y=428+j*54;t(38,y,m,10.1,ink,True);para(y,v,10.1,164,425,slate,14)
    note(655,'Calibration and test words were disjoint. The four rules achieved 96.81% to 96.95% observed coverage. Small differences in candidate count at similar coverage do not guarantee a speedup.')
    finish()
def curves():
    page('Thresholds','Feedback changes the score distribution','A first-pass percentile can be too restrictive after feedback. I estimated the 99th percentile of the true-symbol score on the second pass using only calibration blocks that needed a retry.')
    fit=load('fit.json')
    legend(159,[('Q97 first',slate),('Q99.9 first-pass calibration',blue),('Q99 after feedback',red),('Curve retry',jade)])
    for i,r in enumerate([50,80,100]):
        a=sorted(int(k.split('-')[1]) for k in fit if k.startswith(str(r)+'-'))
        vals=[[],[],[],[]]
        for j in a:
            f=fit[f'{r}-{j}'];x=j/100+.005*(100-r)
            for s,v in enumerate([f['cuts']['97'],f['cuts']['99.9'],f['retry'],max(-math.log(.0007),12.15545736+27.47039389*(x-1.2))]):
                vals[s].append((j/100,v))
        series(38+i*188,190,177,183,vals,[j/100 for j in a],[4,8,12,16,20],f'{r} reads   /   τ vs α',[slate,blue,red,jade])
    para(395,'At 100 reads, the round-two Q99 estimate rose from 4.8 at α = 1.05 to 15.3 at α = 1.35. Over that same range the first-pass Q99.9 estimate stayed near 10. A larger τ lowers the probability floor exponentially.')
    sub(462,'The exponential rule and its depth adjustment')
    rect(38,479,554,63,fog)
    t(51,501,'x = α + 0.005(100 − r)                 τ₁ = −ln(0.0007) ≈ 7.2644',12,blue,True)
    t(51,525,'τ for retries = max{ τ₁, 12.15545736 + 27.47039389(x − 1.20) }',12,blue,True)
    para(565,'The slope and intercept come from the earlier 100-read fit in advisor/pruning_curve. I aligned the smaller depths using the old upper test scales, 0.70 + 0.005r. This shift is a heuristic extrapolation. The floor keeps the retry threshold from tightening past the initial probability cutoff.')
    para(643,'Conditional uses the larger of Q99.9 and the estimated second-pass Q99 after a Q97 start. Ramp starts retries at Q99.9 and adds 1.5 per subsequent round up to 20. A step of 1.5 lowers the probability floor by a factor of 4.48.')
    note(704,'Only 3–6 calibration blocks per setting reached round two. The red curve describes selected blocks after Q97. It does not measure later-round coverage or establish an optimal threshold.')
    finish()
def render():
    import pypdfium2 as pdf
    from PIL import Image
    doc=pdf.PdfDocument(str(P/'AGP-cutoffs.pdf'))
    out=Image.new('RGB',(3*315,413*math.ceil(len(doc)/3)),'#999999')
    for j,q in enumerate(doc):
        im=q.render(scale=1.6).to_pil().convert('RGB');out.paste(im.resize((315,413)),(j%3*315,j//3*413))
    out.save(P/'contact.png')
def start():
    global c
    c=canvas.Canvas(str(P/'AGP-cutoffs.pdf'),pagesize=(W,H))
    c.setTitle('AGP cutoffs by error scale and read depth')
    c.setAuthor('Decoder experiment | CH-1')

def split():
    page('Scale-dependent choice','Should the first cutoff rise with noise?','I fitted a one-switch rule at each read depth. The choice was between Q97 and Q99.9 on round one. Both policies always use Q99.9 on retries.')
    sub(153,'A wider first pass helped most at low noise and shallow depth')
    d=data('history.csv')
    for i,r in enumerate([50,60,100]):
        vals=[(num(z,'alpha'),num(z,'time_ratio')) for z in d if z['method']=='Wide' and z['r']==str(r)]
        ticks=[z[0] for z in vals]
        ticks=ticks[::2]+([ticks[-1]] if len(ticks)%2==0 else [])
        series(38+188*i,182,178,150,[[(ticks[0],1),(ticks[-1],1)],vals],ticks,[.4,.7,1,1.3,1.6],f'{r} reads    /    time ratio',[slate,jade])
    para(353,'Each dot is the all-wide time divided by TwoStage time at the same α in the full archive. Below 1.0 favors Wide. The table uses only the reserved portion of the archive.',10,col=slate,leading=14)
    rows=data('split_results.csv')
    names={'Decreasing':'Wide → Q97','Increasing':'Q97 → wide','Either':'Either direction','Constant':'One rule per depth','TwoStage':'Always Q97 first','Wide':'Always wide'}
    tab(401,['Allowed first pass','Failures / 1,560','Seconds','Time ratio','Rounds'],[[names[u['method']],u['failed'],fmt(u,'seconds'),fmt(u,'time_ratio',3),fmt(u,'mean_rounds',2)] for u in sorted(rows,key=lambda v:num(v,'seconds'))],[165,108,96,96,89],21,9.6,['Wide → Q97'])
    para(577,'Fit on 400 archived 50-read blocks and 456 regular higher-depth search blocks. Minimize failures first, then time, allowing no switch. Evaluate on the other 400 at 50 reads plus 1,160 later higher-depth blocks. These data overlap the prior-experiments page and were already known, so the comparison is retrospective.')
    note(668,'The decreasing rule chose Wide through α = 0.85 at 50 reads and through 0.90 at 60. It chose Q97 everywhere at 70–100 reads. Of 56.8 seconds saved, 54.8 came at 50 reads. The timing benefit depends heavily on the mix of workloads.')
    finish()
def pilot():
    f=load('frozen.json')
    page('Pilot','Fifteen policies on identical inputs','Eight new blocks at each of 12 settings. These data selected the finalists. A failure means any wrong symbol at termination, including a parity-valid wrong output.')
    rows=sorted([v for v in data('pilot_summary.csv') if v['group']=='all'],key=lambda v:(int(v['failures']),num(v,'seconds')))
    labels={'Full':'Unpruned D-APP','Original':'Q97 / Q97','TwoStage':'Q97 / Q99.9','Wide':'Q99.9 / Q99.9','Tight':'Q95 / Q99.9','Aggressive':'Q90 / Q99.9','Info':'5.1-bit target / Q99.9','Relative':'Within 0.10 bit / Q99.9','Curve':'0.0007 floor / exponential','Conditional':'Q97 / retry calibration','Ramp':'Q97 / widening by round','Hybrid':'Relative / retry calibration','Scale':'Q97 / exponential','SoftStart':'Q95 / exponential','Gate':'Wide if r = 50, α ≤ .85¹'}
    tab(145,['Policy','First pass / retries','Failed','First K','Rounds','Seconds'],[[u['policy'],labels[u['policy']],u['failures'],fmt(u,'mean_first_k'),fmt(u,'mean_rounds',2),fmt(u,'seconds')] for u in rows],[96,181,55,64,75,83],21,9.5,[f['challenger'],'TwoStage','Curve'],(0,1))
    para(501,'First K is the mean number of candidates per position in round one. Failed attempts count in full. Identical starts were shared and charged to each arm. The host load changed substantially, so pilot seconds are too noisy to rank close alternatives.',10,leading=14)
    para(555,'¹ Gate otherwise uses TwoStage. In this grid it changes just one setting. Hybrid applies a retry calibration learned after Q97, even when its own first pass differs. Several policies share exact paths within individual settings.',10,leading=14)
    sub(614,'What advanced to fresh testing')
    para(636,f"TwoStage and Curve were fixed comparators. The additional global challenger was {f['challenger']}. Among the remaining eligible AGP arms, it had the fewest failures, breaking ties by total decoder seconds. Original was excluded from selection as the legacy control.")
    u=f['choices']
    note(702,f"ByScale applies the same selection separately in each noise band. The pilot picked {u['easy']} for easy, {u['edge']} for edge and {u['stress']} for stress. The exact schedules were saved before confirmation.")
    finish()
def audit():
    page('Design & checks','How to interpret the evidence','All fresh trials use a matched receiver. Only pruning changes. A different receiver model, read process or code matrix can change the ordering.')
    sub(153,'Channel and decoder')
    para(175,'CH-1 uses nominal insertion, deletion and substitution probabilities of 0.017α, 0.040α and 0.043α with the project’s drift bounds and asymmetric substitution matrix. A block has 16 words of 128 w41 symbols. The GF(256) code has 2,048 symbols, 768 checks, variable degree 2 and matrix seed 0.')
    para(247,'The ridge penalty is 4. Damped posterior feedback uses a geometric update with exponent 0.5. Each round can reconsider all 256 candidates. A 1% probability tail is shared across omitted symbols. Stop on valid parity or after 20 rounds of up to 20 LDPC iterations each.')
    sub(314,'Independent streams and matched timing')
    para(337,'Calibration used 48 simulated words per setting, then six coded blocks per setting for policy fitting. Pilot indices are 51000–51007 and confirmation indices are 52000–52023. Every policy at a given index sees exactly the same transmission and reads. Truth enters only offline fitting and diagnostics.')
    para(408,'Four workers timed the decoder from packing through feedback, including unsuccessful attempts. Each distinct confirmation schedule starts with an empty cache. Order rotates and reverses. Identical schedules are evaluated once and charged to both. CPU time also includes per-round diagnostics. Total decoder seconds sum concurrent jobs and are not wall time for the study.')
    sub(494,'Uncertainty and validation')
    para(516,'The paired test counts discordant outcomes and uses the exact two-sided binomial test. Time intervals use 10,000 paired resamples of whole blocks within depth and scale. They describe block variation under this run’s conditions. Comparisons are exploratory and intervals are pointwise. A zero count in 24 blocks still allows a two-sided exact 95% upper bound of 14.25% in that cell.')
    para(602,'The native first pass matched a NumPy APP reference on all top choices in 80 word-by-threshold checks. Maximum probability deviation was 3.4 × 10⁻¹⁴. I also verified every saved schedule, stopping condition, input hash in the frozen manifest and 12 replays through the supplied policy adapter.')
    note(684,'Use the supplied CSV files for exact timings and outcomes. The archive includes source, calibration, fitted schedules, pilot and confirmation trajectories, paired contrasts and reproduction instructions. Earlier runs are supporting evidence and are never pooled into the new test.')
    finish()
ARMS=['TwoStage','Curve','Aggressive','ByScale']
COLORS=[slate,red,blue,jade]
def summary(phase='test'):
    return {(v['group'],v['policy']):v for v in data(phase+'_summary.csv')}
def compare(phase='test'):
    return {(v['group'],v['policy'],v['reference']):v for v in data(phase+'_paired.csv')}
def armrows(v,g='all'):
    return [v[g,m] for m in ARMS]
def mechanism():
    page('Convergence','What happens after the first pass?','The curves count incorrect blocks if decoding stops at the indicated round. They include blocks that passed parity with a wrong answer. Each point truncates the same saved trajectories.')
    caps=data('test_caps.csv')
    legend(151,list(zip(ARMS,COLORS)))
    for j,g in enumerate(['all','stress']):
        curves=[[(int(u['cap']),100*int(u['failed'])/int(u['n'])) for u in caps if u['policy']==m and u['group']==g] for m in ARMS]
        series(38+j*283,182,270,178,curves,[1,5,10,15,20],[0,25,50,75,100],('All settings' if j==0 else 'Stress only')+'   /   % wrong vs round',COLORS)
    s=summary()
    sub(391,'First-round accuracy and recovery cost')
    tab(405,['Policy','First K','Omitted','APP SER','After LDPC','Retried','Round 2 K'],
        [[u['policy'],fmt(u,'mean_first_k'),fmt(u,'mean_first_miss'),pct(u['mean_ser']),fmt(u,'mean_residual',0),u['retries'],fmt(u,'mean_second_k')] for u in armrows(s)],[94,59,72,73,94,78,84],22,9.6)
    para(540,'First K and Round 2 K are mean candidates per position. Omitted counts true symbols excluded per block. APP SER is the raw inner error rate. After LDPC counts wrong symbols per block after the first LDPC pass. Round 2 K is conditional on a retry.',10.2,leading=14)
    sub(609,'Block failures at shorter round limits')
    v={(u['policy'],int(u['cap'])):u['failed'] for u in caps if u['group']=='all'}
    limits=[1,2,3,5,10,15,20]
    tab(624,['Policy']+list(map(str,limits)),[[m]+[v[m,j] for j in limits] for m in ARMS],[106]+[64]*7,22)
    finish()
def cells():
    page('Operating points','Where the finalists failed','Each entry is the number of wrong blocks among 24 matched trials. The first percentile is the ByScale setting. TwoStage always starts at Q97 and Aggressive always starts at Q90.')
    test=summary()
    sch=[u for u in data('schedules.csv') if u['policy']=='ByScale']
    fit=load('fit.json')
    records=[]
    for u in sch:
        a=float(u['alpha']);r=u['r'];z=fit[f'{r}-{round(a*100)}'];q=next(k for k in z['cuts'] if z['cuts'][k]==num(u,'first_tau'))
        records.append([r,f'{a:.2f}',u['band'],'Q'+q]+[v['failures'] for v in armrows(test,f'{r}/{a:.2f}')])
    tab(148,['Reads','α','Band','First','TwoStage','Curve','Aggressive','ByScale'],records,[54,49,65,62,84,64,95,81],21.5,9.6,(),(0,2))
    sub(463,'Decoder cost by noise band')
    legend(487,list(zip(ARMS,COLORS)))
    peak=max(num(test[g,m],'mean_cpu') for g in ['easy','edge','stress'] for m in ARMS)
    for j,g in enumerate(['easy','edge','stress']):
        x=38+j*188
        t(x,514,g.capitalize()+'   /   '+test[g,'Curve']['n']+' blocks',10.2,ink,True)
        for i,m in enumerate(ARMS):
            v=num(test[g,m],'mean_cpu')
            y=526+22*i
            rect(x,y,132,12,fog);rect(x,y,v*132/peak,12,COLORS[i])
            t(x+169,y+10,f'{v:.2f}',9,ink,False,'r')
    para(639,'Bars show mean CPU seconds per block including diagnostics. Bands use d = α − (0.70 + 0.005r). Easy means d ≤ −0.10. Edge means −0.10 < d ≤ 0. Stress means d > 0. The center is the upper scale in the original grid, a convenient reference rather than a proven decoding limit.',10.2,leading=14)
    note(706,'ByScale and Aggressive use identical schedules on all stress blocks. Their differences come entirely from the seven easier settings. A tie in a 24-block cell has little power to rule out rare failures.')
    finish()
