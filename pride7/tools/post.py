"""v4 post: linear EXR (or PNG with PNGIN=1) -> bloom -> AgX Punchy (OCIO) -> v4 grade (B/W + red/blue accents, luminance
histogram matched to the same ref frame) -> shot A warp: radial zoom + twist blur (strong f1-10, gone by f30) + black lensed 'eye'
f2-17 -> 1080x1920 PNG.   usage: python post4.py <ocio_config|-> <in_dir> <out_dir> frame [frame ...]"""
import sys, os, numpy as np, cv2, math
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import grade5 as grade4
# v6: frames are 60 fps Blender frames g (1..820); all timing logic uses ref time f = (g+1)/2 (30 fps units)
cfgp, IN, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
frames = [int(x) for x in sys.argv[4:]]
os.makedirs(OUT, exist_ok=True)
OW, OH = int(os.environ.get('OW', '1440')), int(os.environ.get('OH', '2560')); PXS = OW / 1080.0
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
REDK = [None]
RED_GAIN = float(os.environ.get('RED_GAIN', '0.7'))
def red_key(lin):
    """v5: saturated red light (tail lamps, their glow + reflections, red cards on the surfer) keyed in SCENE-LINEAR, before AgX
    desaturates bright reds to pink/white. returns (key 0..1, red intensity 0..1)"""
    r, g, b = lin[..., 0], lin[..., 1], lin[..., 2]
    ratio = np.maximum(g, b) / (r + 1e-5)
    k = np.clip((0.42 - ratio) / 0.25, 0, 1) * np.clip((r - 0.015) / 0.08, 0, 1)
    inten = 1.0 - np.exp(-r * 1.6 * RED_GAIN)          # soft-saturating red level
    return k.astype(np.float32), inten.astype(np.float32)
def apply_red(out, f):
    if REDK[0] is None: return out
    k, inten = REDK[0]
    h, w = out.shape[:2]
    if k.shape != (h, w):
        k = cv2.resize(k, (w, h), interpolation=cv2.INTER_LINEAR); inten = cv2.resize(inten, (w, h), interpolation=cv2.INTER_LINEAR)
    # ref lamp colour: median (224, 30, 15), core up to (255, 52, 37), glow (60, 24, x)
    R = np.clip(0.10 + 1.05 * inten, 0, 1); G = np.clip(0.02 + 0.20 * inten ** 3, 0, 1); B = np.clip(0.01 + 0.15 * inten ** 3, 0, 1)
    red = np.dstack([R, G, B]).astype(np.float32)
    kk = k[..., None]
    return np.clip(out * (1 - kk) + red * kk, 0, 1)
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
EYE = {2: (0.33, 0.10, 0.025, 0.3), 4: (0.26, 0.16, 0.040, 1.0), 8: (0.17, 0.22, 0.055, 1.0), 12: (0.11, 0.25, 0.062, 1.0), 15: (0.04, 0.27, 0.066, 0.8), 18: (-0.06, 0.29, 0.07, 0.0)}   # v5: bigger, ref f6-14 eye spans x0-0.38
def eye_params(f):
    ks = sorted(EYE)
    if f < ks[0] or f > ks[-1]: return None
    for a, b in zip(ks, ks[1:]):
        if a <= f <= b:
            u = (f - a) / (b - a); return tuple(x + (y - x) * u for x, y in zip(EYE[a], EYE[b]))
def process(g):
    f = (g + 1) / 2.0
    if PNGIN:
        im = cv2.imread(os.path.join(IN, 't_%04d.png' % g))
        if im is None: im = cv2.imread(os.path.join(IN, 'f_%04d.png' % g))
        disp = im[..., ::-1].astype(np.float32) / 255.0
        disp = cv2.resize(disp, (OW, OH), interpolation=cv2.INTER_LANCZOS4)
    else:
        lin = read_exr(os.path.join(IN, 'f_%04d.exr' % g))
        lin = np.clip(np.nan_to_num(lin, nan=0.0, posinf=60.0), 0, 60)
        lin = bloom(lin); REDK[0] = red_key(lin); img = np.ascontiguousarray(lin.copy()); PROC.applyRGB(img); disp = np.clip(img, 0, 1)
        disp = cv2.resize(disp, (OW, OH), interpolation=cv2.INTER_LANCZOS4) if disp.shape[:2] != (OH, OW) else disp
    s = zoom_strength(f)
    if f <= 26:   # star dots rushing outward (they become the fine radial streaks of the ref warp after the zoom blur)
        rng = np.random.default_rng(5); nst = 9000
        th_ = rng.uniform(0, 2 * np.pi, nst); lr0 = rng.uniform(np.log(0.01), np.log(1.2), nst); br = rng.uniform(0.35, 1.0, nst) ** 2
        span = np.log(1.2) - np.log(0.01)
        lr = (lr0 - np.log(0.01) + 0.10 * f) % span + np.log(0.01); rr = np.exp(lr)
        layer = np.zeros(disp.shape[:2], np.float32); hh, ww = layer.shape
        xs = (0.5 + rr * np.cos(th_) * 0.5) * ww; ys = (0.47 + rr * np.sin(th_) * 0.5 * ww / hh) * hh
        for x_, y_, b_, r_ in zip(xs, ys, br, rr):
            if 0 <= x_ < ww and 0 <= y_ < hh: cv2.circle(layer, (int(x_), int(y_)), max(1, int(round(PXS * (1 + 1.6 * r_)))), float(b_), -1, lineType=cv2.LINE_AA)
        fade = 1.0 - min(1.0, max(0.0, (f - 14) / 12.0))
        yy, xx = np.mgrid[0:hh, 0:ww].astype(np.float32); rc = np.sqrt(((xx / ww - 0.5)) ** 2 + ((yy / hh - 0.47) * hh / ww) ** 2)
        dark = 0.45 + 0.55 * np.clip(rc / 0.22, 0, 1)
        disp = disp * (1 - fade * (1 - dark))[..., None]
        disp = np.maximum(disp, (np.clip(layer * fade * 5.0, 0, 6.0))[..., None])
    if s > 0:
        disp = zoom_blur(disp, s, 7.0 * s / 0.36)
        disp = np.clip(disp * (1 + 0.25 * s / 0.36), 0, 1)
    disp = np.clip(disp, 0, 1)
    grade4.BLUE = 0.0 if f >= 304 else 1.0
    ridx = int(math.floor(f)) - 1
    grade4.MATCH = 0.95 if f <= 22 else float(os.environ.get('MATCH', '0.75'))
    out = grade4.grade(disp, ridx)
    out = apply_red(out, f)
    e = eye_params(f)
    if e:
        # v5: lensed 'eye' = dark STREAKY shape (radial warp streaks run through it) + bright edge-on disk band under it (ref f6-14)
        cx, rx, ry, op = e; h, w = out.shape[:2]
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        _ty = (yy / h - 0.43) - 0.10 * (xx / w - cx) * w / h      # tilt: slants down toward the centre like the ref
        d = np.sqrt(((xx / w - cx) / rx) ** 2 + (_ty / ry) ** 2)
        th = np.arctan2(yy / h - 0.47, (xx / w - 0.5) * w / h)
        rng = np.random.default_rng(9); st = np.zeros_like(th)
        for k_ in rng.integers(30, 260, 14): st += np.sin(th * k_ + rng.uniform(0, 6.28))
        st = np.clip(st / 6.0 * 0.5 + 0.5, 0, 1) ** 2
        rr = np.sqrt((xx / w - 0.5) ** 2 + ((yy / h - 0.47) * h / w) ** 2)
        st2 = np.clip(np.sin(rr * 260.0 + st * 6.0) * 0.5 + 0.5, 0, 1) * st
        core = np.clip((1.05 - d) / 0.45, 0, 1) ** 1.3 * op
        inner = 0.015 + 0.16 * st2 * np.clip(d, 0, 1)
        out = out * (1 - core[..., None]) + (inner * core)[..., None]
        rim = np.exp(-((d - 1.08) / 0.10) ** 2) * op * (0.35 + 0.45 * st) * (_ty < 0)
        yb = 0.43 + ry * 1.05 + 0.10 * (xx / w - cx) * w / h
        band = np.exp(-((yy / h - yb) / (0.010 + 0.012 * np.clip(1 - xx / w / 0.55, 0, 1))) ** 2) * np.clip((0.62 - xx / w) / 0.25, 0, 1) * op
        band = band * (0.65 + 0.35 * np.clip(np.sin(yy / PXS * 0.9 + st * 3) * 0.5 + 0.5, 0, 1))
        out = np.clip(out + (rim + band * 1.1)[..., None], 0, 1)
    # v6: fine film grain (mono, strongest in the mids, a touch of 1 px softening = film-like, not digital) + TPDF dither
    # -> no banding in the dark gradients after 8-bit quantisation / x264
    rng = np.random.default_rng(1000 + g); h, w = out.shape[:2]
    gr = rng.standard_normal((h, w)).astype(np.float32); gr = cv2.GaussianBlur(gr, (0, 0), 0.6) * 1.6
    Yo = out.mean(2); amp = (float(os.environ.get('GRAIN', '2.2')) / 255.0) * (0.35 + 2.6 * Yo * (1 - Yo))
    out = out + (gr * amp)[..., None]
    dith = (rng.random((h, w, 1), dtype=np.float32) - rng.random((h, w, 1), dtype=np.float32)) / 255.0
    q = np.clip((out + dith) * 255.0 + 0.5, 0, 255).astype(np.uint8)
    cv2.imwrite(os.path.join(OUT, 'f_%04d.png' % g), q[..., ::-1])
for g in frames:
    process(g)
