from reportlab.pdfgen.canvas import Canvas
from reportlab.pdfbase import pdfmetrics as fm
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.utils import simpleSplit
from reportlab.lib.colors import HexColor as color
for name,file in [('body','Sans'),('bold','Sans-Bold'),('title','Serif')]:
    fm.registerFont(TTFont(name,'/usr/share/fonts/truetype/dejavu/DejaVu'+file+'.ttf'))
c=Canvas('paper-outline.pdf',pagesize=(612,792))
c.setTitle('Reducing the cost of soft decoding for composite DNA under synchronization errors')
ink='#102E43'
teal='#036D69'
slate='#385367'
def text(x,y,s,font='body',size=11,col=ink):
    c.setFillColor(color(col))
    c.setFont(font,size)
    c.drawString(x,y,s)
def para(y,s,size=11,lead=16,x=48,w=516,col=slate,font='body'):
    for line in simpleSplit(s,font,size,w):
        text(x,y,line,font,size,col)
        y-=lead
    return y
def page(num,label,title,lead,sections,aside):
    c.setFillColor(color(teal))
    c.rect(48,748,21,5,fill=1,stroke=0)
    text(79,747,'MANUSCRIPT OUTLINE     /     '+label,'bold',9,teal)
    text(523,747,f'0{num}   /   04','bold',9)
    y=para(694,title,25,31,col=ink,font='title')-4
    y=para(y,lead,12,18,col=teal)-14
    for name,detail in sections:
        text(48,y,name,'bold',12)
        y=para(y-20,detail,11.5,17.5)-14
    print(num,y)
    assert y>115
    c.setFillColor(color('#E8F4F1'))
    c.roundRect(48,49,516,75,6,fill=1,stroke=0)
    text(62,104,aside[0],'bold',9,teal)
    assert para(86,aside[1],10,14,62,486,ink)>40
    text(48,26,'COMPOSITE DNA    /    GD-64 AND AGP','bold',8,slate)
    text(449,26,'RESEARCH PLAN   •   v1','bold',8,slate)
    c.showPage()
page(1,'RESEARCH QUESTION','Reducing the cost of soft decoding for composite DNA under synchronization errors',
'How much computation can a decoder save while preserving the information a nonbinary LDPC code needs to recover an entire block?',[
('Abstract  /  Planned argument','Introduce the cost of combining many reads across a 256-symbol alphabet. Present two approximations and evaluate time, information loss and decoding failures on identical observations. End with the range of channel conditions supported by the evidence.'),
('1   Introduction and motivation','Explain why estimating drift and distinguishing similar composite symbols place different demands on the receiver. Ask whether a coarse alphabet suffices for drift, and whether geometric uncertainty can guide local pruning.'),
('2   Related work and contribution','Start with Kaneko and Shibata’s multi-read APP decoder. Compare layered decisions, learned composite receivers and reduced-search inference. Identify what each method assumes about alignment, candidate support and the outer code. Verify priority before making novelty claims.'),
('3   Channel and reference receiver','Define the w41 recipes using weights (8, 4, 2, 1)/15. Each of the four layers selects one base. Specify CH-1 deletion, duplication and asymmetric substitution probabilities, bounded drift and the observed read lengths. Describe the reference forward, backward and output calculations.')],
('CENTRAL COMPARISON','GD-64 changes the alphabet used to estimate drift. AGP changes the list of symbols scored at each position. Both feed a GF(256) decoder using the same original recipes.'))
page(2,'METHODS','Two ways to reduce the search',
'Keep the transmitted alphabet and code fixed. Specify where the receiver saves work and where an approximation can lose information.',[
('4.1   Grouped Drift APP (GD-64)','Index the 64 groups by the three heaviest layers. Average the four recipes in each group over the lightest layer. Evaluate the forward and backward messages with these representatives and project the resulting evidence onto all 256 original recipes.'),
('4.2   Adaptive Geometric Pruning (AGP)','Condition the origin of each observed base on read length and the bounded drift model. Aggregate counts by length. Estimate composition by regularized deconvolution, then compare it with the substitution-adjusted recipes. Show how local uncertainty changes the radius.'),
('4.3   From distance to an adaptive list','Define a normalized score proportional to exp(−d), where d is a squared distance scaled by local variance. Keep recipes above a calibrated score threshold and always keep the nearest. Use a uniform prior within the list. Reserve a total of 1% probability for omitted recipes before LDPC.'),
('4.4   Complexity and failure mechanisms','For the read-combining terms, compare three 256-way passes with two 64-way passes and one 256-way output. AGP scales these terms with its local list size. Include drift arithmetic, matrix solves, memory traffic, LDPC iterations and retries in the implementation analysis.')],
('WHY THE METHODS COULD DIFFER','GD-64 can distort synchronization messages while preserving output support. AGP can also omit the true symbol. Measure both consequences after parity decoding.'))
page(3,'EXPERIMENTAL DESIGN','A paired study of speed and reliability',
'Use independent samples for calibration, soft-information screening and coded evaluation. Share each noisy observation across the competing decoders.',[
('5.1   Calibration and generalization','Freeze the neighborhood exponent at 1 and ridge penalty at 4. In each depth and error-scale cell, use 48 independent words to calibrate the true-symbol distance score at the 97th percentile. Record realized exclusion rates separately on unseen words.'),
('5.2   Uncoded soft information','Screen depths of 50, 100 and 150 reads across α = 0.8, 0.9, 1.0, 1.05, 1.1 and 1.2. Report symbol errors and empirical generalized mutual information in bits per symbol. Include the unscaled rate and the maximum mean rate over a shared scale grid.'),
('5.3   Coded comparison','Use 16 words of length 128 per block, a GF(256) code of length 2,048 and dimension 1,280, and 100 reads per word. Rotate method order. Allow 20 LDPC iterations per round and four rounds overall. A failed approximation restarts with full APP. Record first and final outcomes.'),
('5.4   Controls and ablations','Compare 16 and 64 groups, a fixed list of 128 with the same score, exclusion targets of 1%, 3% and 5%, and removal of the tail reserve. Use the earlier hybrid as an exploratory example of interacting approximations. Keep its historical timings separate.')],
('MEASUREMENT CONTRACT','Include online selection, APP, LDPC and retries. Exclude simulation and offline table construction. Check every decoded symbol against the transmitted codeword, even when parity passes.'))
page(4,'RESULTS AND DISCUSSION','What the evidence must establish',
'Organize the results around decisions a receiver designer faces. Report the operating region of each method and the conditions where full APP remains preferable.',[
('6.1   Runtime and information loss','Report ratios of summed paired times with intervals from whole-word or whole-block resampling. Show the contribution of preprocessing, APP and LDPC. Compare the distribution of list sizes with information loss and iteration counts as channel noise increases.'),
('6.2   Reliability and the cost of retries','Report first-attempt errors, final block error rates, exact binomial intervals and paired disagreements. Distinguish errors corrected by LDPC from blocks rescued by fallback. Include correctly recovered payload bits per second with all failed attempts charged.'),
('6.3   Decision rule and sensitivity','Set an acceptable absolute increase in block error probability before confirmatory testing. Use a one-sided upper bound on new failures relative to full APP. Check timing variability, rare retries, sample size, and whether any twofold speed claim holds across conditions.'),
('7   Limitations and conclusion','Separate conclusions for GD-64 and AGP. Discuss a single code construction, known channel parameters, simulated reads and software-specific timings. Identify future tests with mismatched channel estimates and measured reads. Release seeds, decoder settings, scripts and raw trials.')],
('LITERATURE TO ANCHOR THE DRAFT','Kaneko & Shibata, doi.org/10.1109/ACCESS.2026.3672396   •   Shibata & Kaneko, doi.org/10.3390/e28111203   •   Tegin & Duman, arxiv.org/abs/2602.11951'))
c.save()
