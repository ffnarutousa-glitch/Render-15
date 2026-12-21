"""v4 post: linear EXR (or PNG with PNGIN=1) -> bloom -> AgX Punchy (OCIO) -> v4 grade (B/W + red/blue accents, luminance
histogram matched to the same ref frame) -> shot A warp: radial zoom + twist blur (strong f1-10, gone by f30) + black lensed 'eye'
f2-17 -> 1080x1920 PNG.   usage: python post4.py <ocio_config|-> <in_dir> <out_dir> frame [frame ...]"""
import sys, os, numpy as np, cv2, math
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import grade4
cfgp, IN, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
frames = [int(x) for x in sys.argv[4:]]
os.makedirs(OUT, exist_ok=True)
OW, OH = 1080, 1920
PNGIN = os.environ.get('PNGIN') == '1'
if not PNGIN:
    import OpenEXR, PyOpenColorIO as OCIO
    cfg = OCIO.Config.CreateFromFile(cfgp)
    t = OCIO.DisplayViewTransform(src='Linear Rec.709', display='sRGB', view='AgX')
    vp = OCIO.LegacyViewingPipeline(); vp.setDisplayViewTransform(t); vp.setLooksOverrideEnabled(True); vp.setLooksOverride('AgX - Punchy')
    PROC = vp.getProcessor(cfg).getDefaultCPUProcessor()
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
    h = lin.shape[0]; lum = lin.mean(2, keepdims=True)
    hi = lin * np.clip((lum - 1.2) / 2.0, 0, 1); acc = np.zeros_like(lin)
    for s, wt in ((0.003, 0.40), (0.010, 0.30), (0.030, 0.22), (0.08, 0.16)):
        acc += cv2.GaussianBlur(hi, (0, 0), max(1.0, s * h)) * wt
    return lin + acc * float(os.environ.get('BLOOM', '0.40'))
def zoom_strength(f):
    if f <= 9: return 0.36
    if f >= 30: return 0.0
    return 0.36 * (1 - (f - 9) / 21.0) ** 1.6
def zoom_blur(img, s, twist_deg, cx=0.5, cy=0.47, n=28):
    h, w = img.shape[:2]; acc = np.zeros_like(img, dtype=np.float32)
    for k in range(n):
        t = k / (n - 1); sc = 1.0 + s * t; ang = twist_deg * t
        M = cv2.getRotationMatrix2D((cx * w, cy * h), ang, sc)
        acc += cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    return acc / n
EYE = {2: (0.36, 0.06, 0.016, 0.3), 4: (0.30, 0.10, 0.024, 1.0), 8: (0.24, 0.14, 0.035, 1.0), 12: (0.15, 0.19, 0.048, 1.0), 15: (0.06, 0.22, 0.055, 0.8), 17: (-0.04, 0.24, 0.06, 0.0)}
def eye_params(f):
    ks = sorted(EYE)
    if f < ks[0] or f > ks[-1]: return None
    for a, b in zip(ks, ks[1:]):
        if a <= f <= b:
            u = (f - a) / (b - a); return tuple(x + (y - x) * u for x, y in zip(EYE[a], EYE[b]))
def process(f):
    if PNGIN:
        im = cv2.imread(os.path.join(IN, 't_%04d.png' % f))
        if im is None: im = cv2.imread(os.path.join(IN, 'f_%04d.png' % f))
        disp = im[..., ::-1].astype(np.float32) / 255.0
        disp = cv2.resize(disp, (OW, OH), interpolation=cv2.INTER_LANCZOS4)
    else:
        lin = read_exr(os.path.join(IN, 'f_%04d.exr' % f))
        lin = np.clip(np.nan_to_num(lin, nan=0.0, posinf=60.0), 0, 60)
        lin = bloom(lin); img = np.ascontiguousarray(lin.copy()); PROC.applyRGB(img); disp = np.clip(img, 0, 1)
        disp = cv2.resize(disp, (OW, OH), interpolation=cv2.INTER_LANCZOS4) if disp.shape[:2] != (OH, OW) else disp
    s = zoom_strength(f)
    if f <= 26:   # star dots rushing outward (they become the fine radial streaks of the ref warp after the zoom blur)
        rng = np.random.default_rng(5); nst = 3600
        th_ = rng.uniform(0, 2 * np.pi, nst); lr0 = rng.uniform(np.log(0.01), np.log(1.2), nst); br = rng.uniform(0.35, 1.0, nst) ** 2
        span = np.log(1.2) - np.log(0.01)
        lr = (lr0 - np.log(0.01) + 0.10 * f) % span + np.log(0.01); rr = np.exp(lr)
        layer = np.zeros(disp.shape[:2], np.float32); hh, ww = layer.shape
        xs = (0.5 + rr * np.cos(th_) * 0.5) * ww; ys = (0.47 + rr * np.sin(th_) * 0.5 * ww / hh) * hh
        for x_, y_, b_, r_ in zip(xs, ys, br, rr):
            if 0 <= x_ < ww and 0 <= y_ < hh: cv2.circle(layer, (int(x_), int(y_)), 1 + int(2.5 * r_), float(b_), -1, lineType=cv2.LINE_AA)
        fade = 1.0 - min(1.0, max(0.0, (f - 14) / 12.0))
        yy, xx = np.mgrid[0:hh, 0:ww].astype(np.float32); rc = np.sqrt(((xx / ww - 0.5)) ** 2 + ((yy / hh - 0.47) * hh / ww) ** 2)
        dark = 0.45 + 0.55 * np.clip(rc / 0.22, 0, 1)
        disp = disp * (1 - fade * (1 - dark))[..., None]
        disp = np.maximum(disp, (np.clip(layer * fade * 5.0, 0, 6.0))[..., None])
    if s > 0:
        disp = zoom_blur(disp, s, 7.0 * s / 0.36)
        disp = np.clip(disp * (1 + 0.25 * s / 0.36), 0, 1)
    disp = np.clip(disp, 0, 1)
    out = grade4.grade(disp, f - 1)
    e = eye_params(f)
    if e:
        cx, rx, ry, op = e; h, w = out.shape[:2]
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        d = np.sqrt(((xx / w - cx) / rx) ** 2 + ((yy / h - 0.445) / ry) ** 2 * (w / h) ** 0)
        m = np.clip((1.15 - d) / 0.3, 0, 1) * op
        rim = np.exp(-((d - 1.1) / 0.12) ** 2) * op * 0.6
        out = out * (1 - m[..., None]) + rim[..., None] * (1 - m[..., None])
        out = np.clip(out, 0, 1)
    cv2.imwrite(os.path.join(OUT, 'f_%04d.png' % f), (np.clip(out, 0, 1)[..., ::-1] * 255 + 0.5).astype(np.uint8))
for f in frames:
    process(f)
