from stats import base,read,alphas,methods,paper
from PIL import Image,ImageDraw,ImageFont
import math
rows=read('summary.csv')
data={(round(float(r['alpha'])*100),r['method']):r for r in rows if r['alpha']!='all'}
S=2
im=Image.new('RGB',(1240*S,805*S),'white')
d=ImageDraw.Draw(im)
ink='#162e43';muted='#465e72'; grid='#dce4e9'
colors=['#175CA5','#713A99','#CB511F','#00816B']
def label(x,y,t,sz=17,c=ink,b=False,anc='lm'):
    f=ImageFont.truetype('/System/Library/Fonts/Supplemental/Arial'+(' Bold' if b else '')+'.ttf',sz*S)
    d.text((x*S,y*S),str(t),font=f,fill=c,anchor=anc)
def line(pts,c=grid,w=1):
    d.line([(x*S,y*S) for x,y in pts],fill=c,width=w*S)
def dot(x,y,c,r=5):
    d.ellipse(((x-r)*S,(y-r)*S,(x+r)*S,(y+r)*S),fill=c)
def rect(x,y,x2,y2,c):
    d.rectangle((x*S,y*S,x2*S,y2*S),fill=c)
label(40,42,'Posterior feedback on 400 fresh DNA storage blocks',32,ink,True)
label(40,83,'CH-1   /   100 reads   /   M = 768   /   100 paired blocks per error scale   /   Up to 20 rounds of 20 LDPC iterations',18,muted)
for j,m in enumerate(methods):
    x=43+145*j
    rect(x,112,x+16,128,colors[j])
    label(x+24,120,m,17,ink,True)
label(40,175,'Block error rate',22,ink,True)
label(650,175,'Mean decoding time per block',22,ink,True)
def bars(left,key,top,scale):
    y=lambda v:495-v/top*264
    for i in range(5):
        v=i*top/4
        label(left-10,y(v),f'{100*v:g}%' if key=='bler' else f'{v:g} s',15,muted,False,'rm')
        line([(left,y(v)),(left+505,y(v))])
    for i,a in enumerate(alphas):
        x=left+64+i*126
        label(x,518,f'{a/100:.2f}',17,ink,True,'mm')
        for j,m in enumerate(methods):
            v=float(data[a,m][key])
            xx=x-48+j*25
            rect(xx,min(y(v),493),xx+21,495,colors[j])
            h=f'{v*100:.0f}' if key=='bler' else f'{v:.2f}'
            label(xx+10,y(v)-12,h,12,colors[j],True,'mm')
    label(left+252,550,'Error scale α',16,muted,False,'mm')
def ceiling(key,ticks):
    v=max(float(r[key]) for r in data.values())
    return next(t for t in ticks if t>=v)
bars(89,'bler',ceiling('bler',[.04,.08,.12,.16,.2,.24,.32,.4,.6,.8,1]),1)
bars(695,'mean_s',ceiling('mean_s',[1,1.2,1.6,2,2.4,3,4,5,6,8,10,12,16,20]),1)
rect(38,578,1201,752,'#EFF4F8')
label(60,604,'Full APP vs. Figure 14',19,ink,True)
for i,a in enumerate(alphas):
    x=405+211*i
    label(x,604,f'α = {a/100:.2f}',17,ink,True,'mm')
    r=data[a,'Full APP']
    for j,t in enumerate([f"{int(r['errors'])}%",f"{float(r['lo95'])*100:.2f}–{float(r['hi95'])*100:.2f}%",f'{paper[a]*100:.2f}%']):
        label(x,644+38*j,t,18,colors[0] if j==0 else ink,j==0,'mm')
for j,t in enumerate(['Local BLER','Exact 95% interval','Published BLER (approx.)']):
    label(60,644+38*j,t,17,ink,j==0)
label(40,778,'Intervals are pointwise. Published values were digitized from Kaneko & Shibata, IEEE Access (2026), Figure 14.',16,muted)
im.save(base/'comparison.png')
im.save(base/'comparison.pdf',resolution=180)
im.resize((930,604)).save('/tmp/posterior-check.png')
