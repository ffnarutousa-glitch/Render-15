"""v2 post (dreamcore v2 sets) for «صورت من» EXR frames: mist haze, bloom, AgX (OCIO), dreamcore pastel vs cold bus grade,
chromatic fringe, VHS softness, vignette, dream<->bus flash -> PNG.
usage: python post_sm.py <shots.json> <ocio_config> <in_dir> <out_dir> [frame ...]
"""
import sys, os, json, numpy as np, OpenEXR, cv2, glob
import PyOpenColorIO as OCIO
SH=json.load(open(sys.argv[1])); cfgp=sys.argv[2]; IN=sys.argv[3]; OUT=sys.argv[4]
os.makedirs(OUT,exist_ok=True)
cfg=OCIO.Config.CreateFromFile(cfgp)
t=OCIO.DisplayViewTransform(src='Linear Rec.709', display='sRGB', view='AgX')
vp=OCIO.LegacyViewingPipeline(); vp.setDisplayViewTransform(t); vp.setLooksOverrideEnabled(True); vp.setLooksOverride('AgX - Base Contrast')
PROC=vp.getProcessor(cfg).getDefaultCPUProcessor()
D=dict(exp=1.0, haze=0.55, bloom=0.9, tone='dream')
P={'S1':dict(D),'S2':dict(D,haze=0.4),'S3':dict(exp=1.0,haze=0.0,bloom=0.9,tone='bus'),
   'S4a':dict(D),'S4b':dict(D),'S5':dict(D),'S6':dict(D),'S7':dict(D,haze=0.3),
   'S8':dict(D,haze=0.5),'S9':dict(D,haze=0.0,exp=1.0,tone='pool'),'S10':dict(D,haze=0.0,exp=1.0,tone='pool'),
   'S11':dict(D,haze=0.4),'S12':dict(exp=0.95,haze=0.0,bloom=0.9,tone='bus'),'S13':dict(D)}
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
def chroma(img, amt):
    h,w=img.shape[:2]
    if amt<=0: return img
    out=img.copy()
    for c,sgn in ((0,1),(2,-1)):
        s=1+sgn*amt/w
        M=np.float32([[s,0,(1-s)*w/2],[0,s,(1-s)*h/2]])
        out[...,c]=cv2.warpAffine(img[...,c],M,(w,h),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_REFLECT)
    return out
def flash_amt(f):
    """white-pink flash bridging bus->dream (end of S3 / start of S4a)"""
    s3=[s for s in SH['shots'] if s['id']=='S3'][0]; s4=[s for s in SH['shots'] if s['id']=='S4a'][0]
    if s3['e']-8<f<=s3['e']: return ((f-(s3['e']-8))/8.0)**2
    if s4['s']<=f<s4['s']+14: return (1-(f-s4['s'])/14.0)**1.5
    return 0.0
def process(f, ip, op):
    s=shot_of(f); p=P[s['id']]
    rgb,mist=read_exr(ip); h,w=rgb.shape[:2]
    rgb=np.clip(np.nan_to_num(rgb,nan=0,posinf=50),0,60)
    if mist is not None and p['haze']>0:
        m=np.clip(mist,0,1)[...,None]
        hz=np.array([1.0,0.80,0.90],np.float32)*1.05          # pink distance light, not a wall
        amt=np.clip(m**0.9*p['haze'],0,0.6)
        amt=np.where(m>0.995,0.10,amt)                     # keep the sky's colour and clouds
        rgb=rgb*(1-amt)+hz*amt
    l=rgb.max(axis=2,keepdims=True)
    thr=0.85 if p['tone']!='bus' else 1.2
    br=rgb*np.clip((l-thr)/1.2,0,1)
    bl=np.zeros_like(rgb)
    for sig,wt in ((w/260,0.35),(w/80,0.35),(w/25,0.35)): bl+=cv2.GaussianBlur(br,(0,0),sig)*wt
    rgb=rgb+bl*p['bloom']*np.array([1.0,0.86,0.92],np.float32)
    rgb*=p['exp']*EXP
    img=np.ascontiguousarray(rgb.astype(np.float32)); PROC.applyRGB(img); img=np.clip(img,0,1)
    L=img.mean(axis=2,keepdims=True)
    if p['tone'] in ('dream','pool'):
        img=np.clip(L+(img-L)*1.30,0,1)                       # strong pastel colour
        hi=np.clip((L-0.55)*2.2,0,1); lo=np.clip(1-L*2.2,0,1)
        img=img+hi*np.array([0.035,-0.010,0.012],np.float32)+lo*np.array([0.012,-0.004,0.03],np.float32)  # warm-pink highs, lavender lows
        img=np.clip(img,0,1)**0.94                            # slight overexposure
        img=0.025+img*0.975
        img=cv2.GaussianBlur(img,(0,0),max(0.45,w/1900))      # digicam softness
        img=chroma(img,w/500)
    else:
        img=L+(img-L)*0.55                                    # cold, drained
        img=img*np.array([0.90,0.99,1.08],np.float32)
        lo=np.clip(1-L*2.5,0,1); img=img+lo*np.array([-0.01,0.008,0.02],np.float32)
        img=np.clip((img-0.015)/0.985,0,1)
    fa=flash_amt(f)
    if fa>0: img=img*(1-fa)+np.array([1.0,0.92,0.94],np.float32)*fa
    yy,xx=np.mgrid[0:h,0:w].astype(np.float32)
    r=np.sqrt(((xx-w/2)/(w*0.72))**2+((yy-h*0.5)/(h*0.62))**2)
    vig=0.26 if p['tone']!='bus' else 0.55
    img=img*np.clip(1-vig*np.clip(r-0.40,0,1)**1.6,0,1)[...,None]
    out=(np.clip(img,0,1)*255+np.random.default_rng(f).random(img.shape)*0.999).astype(np.uint8)
    cv2.imwrite(op,cv2.cvtColor(out,cv2.COLOR_RGB2BGR))
if __name__=='__main__':
    fr=[int(x) for x in sys.argv[5:]] if len(sys.argv)>5 else sorted(int(os.path.basename(q)[2:6]) for q in glob.glob(IN+'/f_*.exr'))
    for f in fr:
        ip=f'{IN}/f_{f:04d}.exr'
        if os.path.exists(ip): process(f,ip,f'{OUT}/f_{f:04d}.png')
    print('post done',len(fr))
