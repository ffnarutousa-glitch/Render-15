"""v2 post (high-key): Post for the Pride cosmic B&W edit: linear EXR -> bloom/glow -> AgX (OCIO, Punchy) -> B&W high-contrast grade
with ONLY red kept (tail lamps, badge) -> vignette -> 1080x1920 PNG.  (Grain added at encode.)
usage: python post.py <ocio_config> <in_dir> <out_dir> frame [frame ...]
"""
import sys, os, numpy as np, OpenEXR, cv2
import PyOpenColorIO as OCIO
cfgp, IN, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
frames = [int(x) for x in sys.argv[4:]]
os.makedirs(OUT, exist_ok=True)
cfg = OCIO.Config.CreateFromFile(cfgp)
t = OCIO.DisplayViewTransform(src='Linear Rec.709', display='sRGB', view='AgX')
vp = OCIO.LegacyViewingPipeline(); vp.setDisplayViewTransform(t); vp.setLooksOverrideEnabled(True); vp.setLooksOverride('AgX - Punchy')
PROC = vp.getProcessor(cfg).getDefaultCPUProcessor()
EXP = float(os.environ.get('EXPX', '1.0'))
OW, OH = 1080, 1920
RAWD = os.environ.get('RAWD')
if RAWD: os.makedirs(RAWD, exist_ok=True)


def read_exr(p):
    with OpenEXR.File(p) as fh:
        ch = {}
        for part in fh.parts: ch.update(part.channels)
    for k, v in ch.items():
        px = v.pixels
        if px.ndim == 3 and px.shape[2] >= 3: return px[..., :3].astype(np.float32)
    g = lambda s: [v.pixels for k, v in ch.items() if k.endswith(s)][0].astype(np.float32)
    return np.dstack([g('R'), g('G'), g('B')])


def bloom(lin):
    h, w = lin.shape[:2]
    lum = lin.mean(2, keepdims=True)
    hi = lin * np.clip((lum - 0.75) / 1.5, 0, 1)
    acc = np.zeros_like(lin)
    for s, wt in ((0.003, 0.40), (0.010, 0.30), (0.030, 0.22), (0.08, 0.16)):
        k = max(1.0, s * h)
        acc += cv2.GaussianBlur(hi, (0, 0), k) * wt
    return lin + acc * float(os.environ.get('BLOOM', '0.45'))


def process(f):
    p = os.path.join(IN, 'f_%04d.exr' % f)
    lin = read_exr(p) * EXP
    lin = np.nan_to_num(lin, nan=0.0, posinf=60.0); lin = np.clip(lin, 0, 60)
    lin = bloom(lin)
    img = np.ascontiguousarray(lin.copy())
    PROC.applyRGB(img)
    disp = np.clip(img, 0, 1)
    if RAWD:
        rr = cv2.resize(disp, (OW, OH), interpolation=cv2.INTER_LANCZOS4) if disp.shape[:2] != (OH, OW) else disp
        cv2.imwrite(os.path.join(RAWD, 'f_%04d.png' % f), (np.clip(rr, 0, 1)[..., ::-1] * 255 + 0.5).astype(np.uint8))
    # red isolation (hue near red, saturated) measured on linear before AgX desat
    r, g, b = lin[..., 0], lin[..., 1], lin[..., 2]
    mx = np.maximum(np.maximum(r, g), b) + 1e-5
    sat = (mx - np.minimum(np.minimum(r, g), b)) / mx
    redness = np.clip((r - np.maximum(g, b) * 1.6) / mx, 0, 1)
    mask = np.clip((sat - 0.55) / 0.3, 0, 1) * np.clip(redness * 2.0, 0, 1) * np.clip(mx * 4.0, 0, 1)
    mask = cv2.GaussianBlur(mask.astype(np.float32), (0, 0), 1.2)
    # B&W: luminance with a contrast S-curve, deep blacks, bright clean whites
    Y = disp[..., 0] * 0.2126 + disp[..., 1] * 0.7152 + disp[..., 2] * 0.0722
    xs = [0.0, 0.025, 0.10, 0.28, 0.52, 0.78, 1.0]; ys = [0.0, 0.008, 0.085, 0.30, 0.64, 0.92, 1.0]
    Yc = np.interp(Y, xs, ys).astype(np.float32)
    bw = np.dstack([Yc, Yc, Yc])
    # red accent: keep hue, push saturation, keep its luminance relation
    red = disp.copy()
    red[..., 0] = np.clip(np.maximum(red[..., 0], Yc) * 1.08, 0, 1); red[..., 1] *= 0.35; red[..., 2] *= 0.35
    out = bw * (1 - mask[..., None]) + red * mask[..., None]
    # vignette
    h, w = out.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w]; d = np.sqrt(((xx - w / 2) / (w / 2)) ** 2 + ((yy - h / 2) / (h / 2)) ** 2)
    out *= (1 - 0.20 * np.clip(d - 0.60, 0, 1) ** 1.5)[..., None]
    out = cv2.resize(out, (OW, OH), interpolation=cv2.INTER_LANCZOS4) if (w, h) != (OW, OH) else out
    cv2.imwrite(os.path.join(OUT, 'f_%04d.png' % f), (np.clip(out, 0, 1)[..., ::-1] * 255 + 0.5).astype(np.uint8))


for f in frames:
    if os.path.exists(os.path.join(IN, 'f_%04d.exr' % f)):
        process(f)
    else:
        print('missing exr', f)
