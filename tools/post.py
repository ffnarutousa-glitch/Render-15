"""Post for EXR frames: mist fog (patchy, drifting), bloom, exposure, AgX (OCIO), grade, vignette -> 8-bit PNG.
usage: python post.py <shots.json> <ocio_config> <in_dir> <out_dir> [frame frame ...]   (files f_####.exr)"""
import sys, os, json, numpy as np, OpenEXR, cv2, glob
import PyOpenColorIO as OCIO
shots=json.load(open(sys.argv[1])); cfgp=sys.argv[2]; IN=sys.argv[3]; OUT=sys.argv[4]
os.makedirs(OUT,exist_ok=True)
cfg=OCIO.Config.CreateFromFile(cfgp)
def proc_for(look):
    t=OCIO.DisplayViewTransform(src='Linear Rec.709', display='sRGB', view='AgX')
    vp=OCIO.LegacyViewingPipeline(); vp.setDisplayViewTransform(t)
    vp.setLooksOverrideEnabled(True); vp.setLooksOverride(look)
    return vp.getProcessor(cfg).getDefaultCPUProcessor()
PROC={}
def shot_of(f):
    for s in shots['shots']:
        if s['s']<=f<=s['e']: return s
    return None
_noise={}
def fog_noise(h,w,f,seed):
    # low-frequency patchy noise drifting sideways, stable across frames
    key=(h,w,seed)
    if key not in _noise:
        rng=np.random.default_rng(seed); base=rng.random((40,24)).astype(np.float32)
        base=cv2.GaussianBlur(base,(0,0),2.0); base=(base-base.min())/(base.max()-base.min()+1e-6)
        _noise[key]=base
    b=_noise[key]
    # drift: roll with sub-pixel shift via warpAffine on upscaled map
    up=cv2.resize(b,(w*2,h),interpolation=cv2.INTER_CUBIC)
    shift=(f*1.2)%(w)
    M=np.float32([[1,0,-shift],[0,1,0]]); n=cv2.warpAffine(up,M,(w*2,h),borderMode=cv2.BORDER_WRAP)[:, :w]
    return n
def read_exr(p):
    with OpenEXR.File(p) as f:
        ch={}
        for p in f.parts: ch.update(p.channels)
        keys=list(ch.keys())
        def get(suffix):
            for k in keys:
                if k.endswith(suffix): return ch[k].pixels.astype(np.float32)
            return None
        rgba=None
        for k in keys:
            if k.endswith('Combined') or ('Combined' in k and k.endswith('RGBA')): rgba=ch[k].pixels.astype(np.float32)
        if rgba is None:
            r=get('Combined.R'); g=get('Combined.G'); b=get('Combined.B'); rgba=np.dstack([r,g,b])
        mist=None
        for k in keys:
            if 'Mist' in k: mist=ch[k].pixels.astype(np.float32); break
        if mist is not None and mist.ndim==3: mist=mist[...,0]
        return rgba[...,:3], mist, keys
def process(f, inpath, outpath):
    s=shot_of(f)
    if s is None or s['id']=='BLACK':
        img=np.zeros((int(os.environ.get('H','1920')),int(os.environ.get('W','1080')),3),np.uint8); cv2.imwrite(outpath,img); return
    rgb,mist,keys=read_exr(inpath)
    h,w=rgb.shape[:2]
    rgb=np.nan_to_num(rgb,nan=0,posinf=50); rgb=np.clip(rgb,0,60)
    # --- fog (scene linear)
    fog=s.get('fog',0)
    if fog>0 and mist is not None:
        n=fog_noise(h,w,f,hash(s['id'])%1000)
        # vertical gradient: denser near ground (lower part of frame) for low-lying mist
        yy=np.linspace(0.75,1.15,h,dtype=np.float32)[:,None]
        m=np.clip(mist,0,1)**1.15
        amt=np.clip(m*fog*(0.6+0.8*n)*yy,0,0.92)[...,None]
        fc=np.array(s['fogc'],np.float32)*s.get('fogk',0.12)
        # fog is lit: brighten fog where scene is bright (light bleeding into mist)
        lum=cv2.GaussianBlur(rgb,(0,0),max(2,w/60))
        rgb=rgb*(1-amt)+(fc+lum*s.get('fogbleed',0.35))*amt
    # --- bloom
    lum=rgb.max(axis=2,keepdims=True)
    br=rgb*np.clip((lum-0.6)/1.5,0,1)
    bloom=np.zeros_like(rgb)
    for sig,wt in ((w/200,0.5),(w/70,0.35),(w/25,0.25)):
        bloom+=cv2.GaussianBlur(br,(0,0),sig)*wt
    rgb=rgb+bloom*s.get('bloom',0.6)
    rgb*=s.get('exp',1.0)*float(os.environ.get('EXPX','1'))
    # --- AgX via OCIO
    look=s.get('look','AgX - Medium High Contrast')
    if look not in PROC: PROC[look]=proc_for(look)
    img=np.ascontiguousarray(rgb.astype(np.float32)); PROC[look].applyRGB(img)
    img=np.clip(img,0,1)
    # --- grade (display space): cool shadows, keep reds, slight teal mids
    l=img.mean(axis=2,keepdims=True)
    sh=np.clip(1-l*2.2,0,1)
    img=img+sh*np.array([-0.012,0.0,0.03],np.float32)
    # selective colour: only saturated reds survive (the bow tie); everything else drains toward cold grey
    r_,g_,b_=img[...,0:1],img[...,1:2],img[...,2:3]
    red=np.clip((r_-np.maximum(g_,b_)*1.5)*8,0,1)
    sat=s.get('sat',0.55); img=l+(img-l)*(sat+(1.25-sat)*red)
    img=img*np.array([0.94,0.99,1.06],np.float32)
    # deep blacks: lift-free toe
    bp=s.get('bp',0.018); img=np.clip((img-bp)/(1-bp),0,1)**s.get('gamma',1.08)
    # --- vignette
    yy,xx=np.mgrid[0:h,0:w].astype(np.float32); cx,cy=w/2,h*0.48
    r=np.sqrt(((xx-cx)/(w*0.75))**2+((yy-cy)/(h*0.62))**2)
    v=np.clip(1-0.75*np.clip(r-0.3,0,1)**1.5,0,1)[...,None]
    img=np.clip(img*v,0,1)
    if os.environ.get('DENOISE'): img=cv2.fastNlMeansDenoisingColored((img*255).astype(np.uint8),None,7,7,5,15).astype(np.float32)/255
    out=(img*255+np.random.default_rng(f).random(img.shape)*0.999).astype(np.uint8)  # dithered
    cv2.imwrite(outpath,cv2.cvtColor(out,cv2.COLOR_RGB2BGR))
if __name__=='__main__':
    frames=[int(x) for x in sys.argv[5:]] if len(sys.argv)>5 else sorted(int(os.path.basename(p)[2:6]) for p in glob.glob(IN+'/f_*.exr'))
    for f in frames:
        process(f, f'{IN}/f_{f:04d}.exr', f'{OUT}/f_{f:04d}.png')
    print('post done',len(frames))
