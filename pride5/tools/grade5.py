"""v4 grade: B/W with only red (tail lamps, surfer accents) and blue-white (LED headlights) kept, luminance histogram-matched to the
SAME frame of the reference (blend MATCH, default 0.75) -> the ref's crushed blacks / clipped whites / contrast per shot.
Library: grade(rgb01 float32 HxWx3, ref_index) -> rgb01.  CLI for PNG tests: python3 grade4.py in_dir out_dir pattern frames..."""
import numpy as np, cv2, os, sys
REFD = os.environ.get('REFD', '/tmp/rf')
MATCH = float(os.environ.get('MATCH', '0.75'))
BLUE = 1.0   # v5: post5 sets 0 in shot E (ref E: red is the only colour)
_cache = {}
_NPY = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'ref_cdf.npy')
_ALL = np.load(_NPY) if os.path.exists(_NPY) else None
def ref_cdf(idx):
    if _ALL is not None:
        return _ALL[min(max(idx, 0), len(_ALL) - 1)].astype(np.float64)
    if idx in _cache: return _cache[idx]
    p = os.path.join(REFD, 'f_%04d.png' % (idx + 1))
    if not os.path.exists(p): _cache[idx] = None; return None
    g = cv2.cvtColor(cv2.imread(p), cv2.COLOR_BGR2GRAY)
    h = np.bincount(g.ravel(), minlength=256).astype(np.float64); c = np.cumsum(h); c /= c[-1]
    _cache[idx] = c; return c
def base_curve(Y):
    xs = [0.0, 0.05, 0.15, 0.32, 0.55, 0.80, 1.0]; ys = [0.0, 0.004, 0.05, 0.22, 0.58, 0.91, 1.0]
    return np.interp(Y, xs, ys).astype(np.float32)
def grade(rgb, ref_index, lut_from=None):
    rgb = np.clip(rgb, 0, 1).astype(np.float32)
    Y = rgb[..., 0] * 0.2126 + rgb[..., 1] * 0.7152 + rgb[..., 2] * 0.0722
    Yb = base_curve(Y)
    c = ref_cdf(ref_index)
    if c is not None and MATCH > 0:
        src = lut_from if lut_from is not None else Yb
        rs = np.random.default_rng(1).normal(0, 0.006, src.shape).astype(np.float32)
        hs = np.bincount(np.clip((src + rs) * 1023, 0, 1023).astype(np.int32).ravel(), minlength=1024).astype(np.float64)
        hs = np.convolve(hs, np.ones(9) / 9, mode='same')
        cs = np.cumsum(hs); cs /= cs[-1]
        lut = np.interp(cs, c, np.arange(256)) / 255.0
        lut = np.convolve(np.pad(lut, 6, mode='edge'), np.ones(13) / 13, mode='valid')
        Ym = np.interp(np.clip(Yb, 0, 1), np.linspace(0, 1, 1024), lut).astype(np.float32)
        Ym = cv2.GaussianBlur(Ym, (0, 0), 0.6) * 0.3 + Ym * 0.7
        Yc = Yb * (1 - MATCH) + Ym * MATCH
    else:
        Yc = Yb
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    mx = np.maximum(np.maximum(r, g), b) + 1e-5; mn = np.minimum(np.minimum(r, g), b)
    sat = (mx - mn) / mx
    red = np.clip((r - np.maximum(g, b) * 1.5) / mx, 0, 1)
    blue = np.clip((b - np.maximum(r, g) * 1.08) / mx, 0, 1)
    mr = np.clip((sat - 0.45) / 0.3, 0, 1) * np.clip(red * 2.0, 0, 1) * np.clip(mx * 4, 0, 1)
    mb = np.clip((sat - 0.12) / 0.2, 0, 1) * np.clip(blue * 6.0, 0, 1) * np.clip((mx - 0.25) * 3, 0, 1)
    mr = cv2.GaussianBlur(mr.astype(np.float32), (0, 0), 1.0); mb = cv2.GaussianBlur(mb.astype(np.float32), (0, 0), 1.0)
    out = np.dstack([Yc, Yc, Yc])
    redc = np.dstack([np.clip(np.maximum(r, Yc) * 1.1, 0, 1), g * 0.3, b * 0.3])
    bluec = np.dstack([Yc * 0.70, Yc * 0.80, np.clip(Yc * 1.15 + 0.08, 0, 1)])
    out = out * (1 - mr[..., None]) + redc * mr[..., None]
    out = out * (1 - 0.8 * mb[..., None]) + bluec * (0.8 * mb[..., None])
    return np.clip(out, 0, 1)
if __name__ == '__main__':
    ind, outd, pat = sys.argv[1:4]; os.makedirs(outd, exist_ok=True)
    for f in [int(x) for x in sys.argv[4:]]:
        im = cv2.imread(os.path.join(ind, pat % f))
        if im is None: continue
        o = grade(im[..., ::-1].astype(np.float32) / 255.0, f - 1)
        cv2.imwrite(os.path.join(outd, pat % f), (o[..., ::-1] * 255 + 0.5).astype(np.uint8))
