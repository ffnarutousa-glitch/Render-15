"""Post for 'دکمه‌ی ۱۳' EXR frames: mist haze, bloom, exposure, AgX (OCIO), warm/cold grade, smoke wisps, rain, vignette -> PNG.
usage: python post_b13.py <shots.json> <ocio_config> <in_dir> <out_dir> [frame ...]
"""
import sys, os, json, numpy as np, OpenEXR, cv2, glob, math
import PyOpenColorIO as OCIO
SH=json.load(open(sys.argv[1])); cfgp=sys.argv[2]; IN=sys.argv[3]; OUT=sys.argv[4]
os.makedirs(OUT,exist_ok=True)
cfg=OCIO.Config.CreateFromFile(cfgp)
t=OCIO.DisplayViewTransform(src='Linear Rec.709', display='sRGB', view='AgX')
vp=OCIO.LegacyViewingPipeline(); vp.setDisplayViewTransform(t); vp.setLooksOverrideEnabled(True); vp.setLooksOverride('AgX - Medium High Contrast')
PROC=vp.getProcessor(cfg).getDefaultCPUProcessor()
# per-shot look parameters
P={
 'S1': dict(exp=1.0, haze=0.04, hc='cold', bloom=1.2, tone='cold'),
 'S2': dict(exp=1.05,haze=0.04, hc='cold', bloom=0.9, tone='cold'),
 'S3': dict(exp=1.0, haze=0.10, hc='warm', bloom=0.9, tone='mix', smoke=0.25),
 'S3b':dict(exp=1.0, haze=0.06, hc='warm', bloom=0.8, tone='warm', smoke=0.18),
 'S4': dict(exp=1.15,haze=0.10, hc='cold', bloom=1.3, tone='flash', rain=1.0),
 'S5': dict(exp=1.0, haze=0.10, hc='warm', bloom=0.9, tone='warm', smoke=0.35),
 'S6': dict(exp=1.0, haze=0.10, hc='warm', bloom=0.9, tone='warm', smoke=0.35),
 'S7': dict(exp=1.0, haze=0.05, hc='warm', bloom=0.9, tone='warm'),
 'S8': dict(exp=1.0, haze=0.08, hc='warm', bloom=0.9, tone='warm', smoke=0.25),
 'S9': dict(exp=1.0, haze=0.04, hc='cold', bloom=1.0, tone='cold'),
 'S9b':dict(exp=1.0, haze=0.12, hc='warm', bloom=1.0, tone='mix', smoke=0.25),
 'S10':dict(exp=0.95,haze=0.14, hc='warm', bloom=1.1, tone='mix', smoke=0.15),
 'S10b':dict(exp=1.0,haze=0.06, hc='cold', bloom=0.9, tone='mix'),
 'S11':dict(exp=1.0, haze=0.06, hc='warm', bloom=1.1, tone='warm'),
}
EXP=float(os.environ.get('EXPX','1'))
def shot_of(f):
    for s in SH['shots']:
        if s['s']<=f<=s['e']: return s
def read_exr(p):
    with OpenEXR.File(p) as fh:
        ch={}
        for part in fh.parts: ch.update(part.channels)
    rgb=None; mist=None
    for k,v in ch.items():
        if k.endswith('Combined') or (('Combined' in k) and v.pixels.ndim==3): rgb=v.pixels.astype(np.float32)[...,:3]
        if 'Mist' in k:
            mist=v.pixels.astype(np.float32); mist=mist[...,0] if mist.ndim==3 else mist
    if rgb is None:
        g=lambda s:[v.pixels for k,v in ch.items() if k.endswith(s)][0].astype(np.float32)
        rgb=np.dstack([g('Combined.R'),g('Combined.G'),g('Combined.B')])
    return rgb,mist
_noise={}
def noise_field(h,w,seed,scale):
    key=(h,w,seed,scale)
    if key not in _noise:
        r=np.random.default_rng(seed); base=r.random((int(h/scale)+3,int(w/scale)+3)).astype(np.float32)
        base=cv2.GaussianBlur(base,(0,0),1.2); _noise[key]=cv2.resize(base,(w*2,h*2),interpolation=cv2.INTER_CUBIC)
    return _noise[key]
def smoke(h,w,f,amt,seed):
    """drifting, rising wisps: two layers of warped noise moving up"""
    n1=noise_field(h,w,seed,w/9); n2=noise_field(h,w,seed+1,w/22)
    oy=int((f*1.6)%h); ox=int((f*0.5)%w)
    a=n1[oy:oy+h, ox:ox+w]; b=n2[(oy*2)%h:(oy*2)%h+h, (ox+w//3)%w:(ox+w//3)%w+w]
    m=np.clip((a*0.7+b*0.5-0.62)*3.0,0,1)
    m=cv2.GaussianBlur(m,(0,0),w/120)
    yy=np.linspace(1.0,0.35,h,dtype=np.float32)[:,None]
    return (m*yy*amt)[...,None]
def rain(h,w,f,amt):
    r=np.random.default_rng(f*7+3); layer=np.zeros((h,w),np.float32)
    n=int(420*amt)
    xs=r.integers(0,w,n); ys=r.integers(-h//10,h,n); ln=r.integers(h//28,h//10,n); br=r.uniform(0.15,0.6,n)
    for x,y,l,b in zip(xs,ys,ln,br):
        cv2.line(layer,(int(x),int(y)),(int(x-l*0.18),int(y+l)),float(b),1,cv2.LINE_AA)
    return cv2.GaussianBlur(layer,(0,0),0.8)[...,None]
def process(f, ip, op):
    s=shot_of(f); p=P[s['id']]
    rgb,mist=read_exr(ip); h,w=rgb.shape[:2]
    rgb=np.clip(np.nan_to_num(rgb,nan=0,posinf=50),0,80)
    warm=np.array([1.0,0.60,0.30],np.float32); cold=np.array([0.42,0.62,0.95],np.float32)
    hcol=warm if p['hc']=='warm' else cold
    if mist is not None and p['haze']>0:
        m=np.clip(mist,0,1)[...,None]
        lum=cv2.GaussianBlur(rgb,(0,0),max(2,w/40))
        amt=np.clip(m*p['haze']*2.2,0,0.6)
        rgb=rgb*(1-amt)+(lum*0.85+hcol*0.02)*amt
    if p.get('smoke'):
        sm=smoke(h,w,f,p['smoke'],hash(s['id'])%997)
        lum=cv2.GaussianBlur(rgb,(0,0),w/30)
        rgb=rgb*(1-sm*0.5)+(lum*1.1+hcol*0.03)*sm*0.7
    # bloom
    l=rgb.max(axis=2,keepdims=True); br=rgb*np.clip((l-0.8)/2.0,0,1)
    bl=np.zeros_like(rgb)
    for sig,wt in ((w/220,0.45),(w/80,0.35),(w/28,0.25)): bl+=cv2.GaussianBlur(br,(0,0),sig)*wt
    rgb=rgb+bl*p['bloom']
    rgb*=p['exp']*EXP
    img=np.ascontiguousarray(rgb.astype(np.float32)); PROC.applyRGB(img); img=np.clip(img,0,1)
    L=img.mean(axis=2,keepdims=True)
    tone=p['tone']
    if tone=='warm':
        img=img*np.array([1.04,0.99,0.90],np.float32); sh=np.clip(1-L*2.5,0,1); img=img+sh*np.array([0.012,0.004,-0.006],np.float32)
        img=L+(img-L)*1.08
    elif tone=='cold':
        img=img*np.array([0.93,1.0,1.06],np.float32); sh=np.clip(1-L*2.5,0,1); img=img+sh*np.array([-0.01,0.004,0.018],np.float32)
        img=L+(img-L)*0.92
    elif tone=='flash':
        img=img*np.array([0.90,0.98,1.08],np.float32); img=L+(img-L)*0.80
    else:  # mix: keep both palettes, gentle contrast
        img=L+(img-L)*1.05
    if p.get('rain'):
        rn=rain(h,w,f,p['rain'])
        lum=cv2.GaussianBlur(img,(0,0),w/20).mean(axis=2,keepdims=True)
        img=img+rn*(0.25+lum*1.2)*np.array([0.8,0.9,1.0],np.float32)
    bp=0.012; img=np.clip((img-bp)/(1-bp),0,1)
    yy,xx=np.mgrid[0:h,0:w].astype(np.float32)
    r=np.sqrt(((xx-w/2)/(w*0.72))**2+((yy-h*0.47)/(h*0.62))**2)
    img=img*np.clip(1-0.55*np.clip(r-0.35,0,1)**1.6,0,1)[...,None]
    out=(np.clip(img,0,1)*255+np.random.default_rng(f).random(img.shape)*0.999).astype(np.uint8)
    cv2.imwrite(op,cv2.cvtColor(out,cv2.COLOR_RGB2BGR))
if __name__=='__main__':
    fr=[int(x) for x in sys.argv[5:]] if len(sys.argv)>5 else sorted(int(os.path.basename(q)[2:6]) for q in glob.glob(IN+'/f_*.exr'))
    for f in fr: process(f,f'{IN}/f_{f:04d}.exr',f'{OUT}/f_{f:04d}.png')
    print('post done',len(fr))
