"""Post for the abandoned-car sunset POV: warm mist haze, sun god-rays, bloom, AgX (OCIO), red/teal grade,
lens flare ghosts, subtle chromatic aberration, vignette, upscale to 1080x1920. (Grain is added at encode.)
usage: python post.py <cam_meta.json> <ocio_config> <in_dir> <out_dir> [frame ...]
"""
import sys, os, json, numpy as np, OpenEXR, cv2, glob, math
import PyOpenColorIO as OCIO
META = json.load(open(sys.argv[1])); cfgp = sys.argv[2]; IN = sys.argv[3]; OUT = sys.argv[4]
os.makedirs(OUT, exist_ok=True)
cfg = OCIO.Config.CreateFromFile(cfgp)
t = OCIO.DisplayViewTransform(src='Linear Rec.709', display='sRGB', view='AgX')
vp = OCIO.LegacyViewingPipeline(); vp.setDisplayViewTransform(t); vp.setLooksOverrideEnabled(True); vp.setLooksOverride('AgX - Punchy')
PROC = vp.getProcessor(cfg).getDefaultCPUProcessor()
EXP = float(os.environ.get('EXPX', '1.45'))
OW, OH = 1080, 1920

def read_exr(p):
    with OpenEXR.File(p) as fh:
        ch = {}
        for part in fh.parts: ch.update(part.channels)
    rgb = None; mist = None
    for k, v in ch.items():
        px = v.pixels
        if 'Combined' in k and px.ndim == 3: rgb = px.astype(np.float32)[..., :3]
        if 'Mist' in k:
            mist = px.astype(np.float32); mist = mist[..., 0] if mist.ndim == 3 else mist
    if rgb is None:
        g = lambda s: [v.pixels for k, v in ch.items() if k.endswith(s) and 'Combined' in k][0].astype(np.float32)
        rgb = np.dstack([g('.R'), g('.G'), g('.B')])
    return rgb, mist

def radial_blur(img, cx, cy, n=24, strength=0.35):
    h, w = img.shape[:2]; acc = np.zeros_like(img)
    for i in range(n):
        s = 1.0 - strength * i / n
        M = np.float32([[s, 0, (1 - s) * cx], [0, s, (1 - s) * cy]])
        acc += cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT) * (1 - i / n)
    return acc / (n / 2)

def chroma(img, amt):
    h, w = img.shape[:2]; out = img.copy()
    for c, sgn in ((0, 1), (2, -1)):
        s = 1 + sgn * amt / w
        M = np.float32([[s, 0, (1 - s) * w / 2], [0, s, (1 - s) * h / 2]])
        out[..., c] = cv2.warpAffine(img[..., c], M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    return out

def curve(x, pts):
    xs, ys = zip(*pts); return np.interp(x, xs, ys).astype(np.float32)

def process(f, ip, op):
    fm = META['frames'][str(f)]
    rgb, mist = read_exr(ip); h, w = rgb.shape[:2]
    skym = (np.clip((mist - 0.985) / 0.015, 0, 1)[..., None] if mist is not None else np.zeros((h, w, 1), np.float32))
    skym = cv2.GaussianBlur(skym, (0, 0), 1.5)[..., None] if skym.ndim == 3 else skym
    rgb = np.clip(np.nan_to_num(rgb, nan=0, posinf=80), 0, 120)
    sx, sy, sz = fm['sun']; cx, cy = sx * w, (1 - sy) * h
    infront = sz > 0
    # sun visibility: brightness of the rendered pixels around the sun position (occlusion by buildings / car)
    vis = 0.0
    if infront and -0.3 < sx < 1.3 and -0.3 < sy < 1.3:
        xi, yi = int(np.clip(cx, 0, w - 1)), int(np.clip(cy, 0, h - 1))
        r = max(2, w // 120)
        patch = rgb[max(0, yi - r):yi + r + 1, max(0, xi - r):xi + r + 1]
        vis = float(np.clip((patch.max() - 2.0) / 20.0, 0, 1)) if (0 <= cx < w and 0 <= cy < h) else 0.35 * float(np.exp(-max(abs(sx - 0.5) - 0.5, abs(sy - 0.5) - 0.5) * 6))
    # ---- warm haze from mist pass (stronger towards the sun direction)
    if mist is not None:
        m = np.clip(mist, 0, 1)[..., None]
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        if infront:
            dd = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2) / w
            sunw = np.exp(-dd * 1.8)[..., None]
        else:
            sunw = np.zeros((h, w, 1), np.float32)
        hz = np.array([0.95, 0.36, 0.14], np.float32) * (0.35 + 1.6 * sunw)
        amt = np.clip(m ** 0.9 * 0.12, 0, 0.30) * (1 - skym)
        rgb = rgb * (1 - amt) + hz * amt
    # ---- god rays: radial blur of the bright sky near the sun
    if infront and -3.0 < sx < 4.0 and -2.0 < sy < 3.0:      # v3: also from an off-screen sun (shafts stream in from the frame edge)
        br = np.clip(rgb - 1.2, 0, 30)
        small = cv2.resize(br, (w // 2, h // 2), interpolation=cv2.INTER_AREA)
        rays = radial_blur(small, cx / 2, cy / 2, 32, 0.45 if 0 <= sx <= 1 else 0.30)
        rays = cv2.resize(rays, (w, h), interpolation=cv2.INTER_LINEAR)
        rgb = rgb + rays * np.array([1.0, 0.55, 0.25], np.float32) * 0.22
    # ---- bloom
    l = rgb.max(axis=2, keepdims=True)
    brr = rgb * np.clip((l - 0.9) / 2.0, 0, 1)
    bl = np.zeros_like(rgb)
    for sig, wt in ((w / 300, 0.35), (w / 90, 0.35), (w / 25, 0.35)): bl += cv2.GaussianBlur(brr, (0, 0), sig) * wt
    rgb = rgb + bl * 0.9
    rgb *= EXP
    img = np.ascontiguousarray(rgb.astype(np.float32)); PROC.applyRGB(img); img = np.clip(img, 0, 1)
    # ---- grade: deep red sky, teal-dark shadows, warm highlights, high contrast
    L = (img * np.array([0.2126, 0.7152, 0.0722], np.float32)).sum(axis=2, keepdims=True)
    img = L + (img - L) * 1.15
    # sky: deep crimson with magenta-purple upper clouds (like the reference reel); ground keeps its own colours
    skyc = img * np.array([1.0, 0.70, 0.78], np.float32)
    Ls = (skyc * np.array([0.2126, 0.7152, 0.0722], np.float32)).sum(axis=2, keepdims=True)
    skyc = Ls + (skyc - Ls) * 1.35
    sk = cv2.resize(skym, (img.shape[1], img.shape[0]))[..., None] if skym.shape[:2] != img.shape[:2] else skym
    img = np.clip(img * (1 - sk) + skyc * sk, 0, 1)
    L = (img * np.array([0.2126, 0.7152, 0.0722], np.float32)).sum(axis=2, keepdims=True)
    lo = np.clip(1 - L * 2.6, 0, 1); hi = np.clip((L - 0.45) * 1.8, 0, 1)
    img = img * (1 - lo * 0.25) + lo * np.array([-0.03, 0.012, 0.010], np.float32) + hi * np.array([0.035, 0.0, -0.035], np.float32)
    img = img * np.array([1.0, 0.985, 0.975], np.float32)             # slight warm pull (keeps the car orange)
    # keep foliage green: boost saturation where g dominates
    gmask = np.clip((img[..., 1:2] - np.maximum(img[..., 0:1], img[..., 2:3])) * 12, 0, 1)
    img = img + gmask * (img - L) * 0.6 + gmask * np.array([-0.01, 0.012, -0.004], np.float32)
    sh = np.clip(1 - L * 3.2, 0, 1)
    img = img + sh * np.array([-0.030, 0.018, 0.022], np.float32)     # cool teal-green shadows
    mid = np.clip(1 - np.abs(L - 0.45) * 2.2, 0, 1)
    img = img * (1 - mid * np.array([-0.02, 0.025, 0.03], np.float32))
    img = np.clip(img, 0, 1)
    img = curve(img, [(0, 0.0), (0.06, 0.035), (0.25, 0.20), (0.5, 0.50), (0.75, 0.80), (0.92, 0.94), (1, 1)])
    # ---- lens flare ghosts along the sun->centre axis
    if infront and vis > 0.02:
        ghosts = np.zeros((h, w, 3), np.float32)
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        vx, vy = w / 2 - cx, h / 2 - cy
        for k, (tpos, rad, col, a) in enumerate([(0.6, 0.05, (1.0, 0.5, 0.2), 0.10), (1.25, 0.09, (0.5, 0.8, 0.6), 0.06),
                                                  (1.6, 0.03, (1.0, 0.7, 0.3), 0.12), (2.0, 0.15, (0.6, 0.3, 0.6), 0.04)]):
            gx, gy = cx + vx * tpos, cy + vy * tpos
            dd = np.sqrt((xx - gx) ** 2 + (yy - gy) ** 2) / (rad * w)
            ring = np.clip(1 - dd, 0, 1) ** 1.5
            ghosts += ring[..., None] * np.array(col, np.float32) * a
        # horizontal anamorphic-ish streak (subtle)
        st = np.exp(-((yy - cy) / (h * 0.004)) ** 2) * np.exp(-np.abs(xx - cx) / (w * 0.35))
        ghosts += st[..., None] * np.array([1.0, 0.55, 0.3], np.float32) * 0.18
        img = 1 - (1 - img) * (1 - np.clip(ghosts * vis, 0, 1))
    img = chroma(img, w / 700)
    # ---- vignette
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    r = np.sqrt(((xx - w / 2) / (w * 0.70)) ** 2 + ((yy - h * 0.5) / (h * 0.60)) ** 2)
    img = img * np.clip(1 - 0.45 * np.clip(r - 0.40, 0, 1) ** 1.5, 0, 1)[..., None]
    img = np.clip(img, 0, 1)
    if (w, h) != (OW, OH):
        img = cv2.resize(img, (OW, OH), interpolation=cv2.INTER_LANCZOS4)
        img = np.clip(img, 0, 1)
        # mild unsharp to recover upscale softness
        bl = cv2.GaussianBlur(img, (0, 0), 1.2); img = np.clip(img + (img - bl) * 0.35, 0, 1)
    out = (img * 255 + np.random.default_rng(f).random(img.shape) * 0.999).astype(np.uint8)
    cv2.imwrite(op, cv2.cvtColor(out, cv2.COLOR_RGB2BGR))

if __name__ == '__main__':
    fr = [int(x) for x in sys.argv[5:]] if len(sys.argv) > 5 else sorted(int(os.path.basename(q)[2:6]) for q in glob.glob(IN + '/f_*.exr'))
    for f in fr:
        ip = f'{IN}/f_{f:04d}.exr'
        if os.path.exists(ip): process(f, ip, f'{OUT}/f_{f:04d}.png')
    print('post done', len(fr))
