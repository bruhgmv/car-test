"""Real terrain and the camera move for a 'mountain' shot.
world.py <project> <shot id>   -> world/<id>.npz (see reference/BLENDER.md for the format)
Heights: Terrarium tiles on AWS Open Data (SRTM, public sources). Needs shot.place {lat, lon}; a small search finds the true summit nearby."""
import io, math, os, sys, time, urllib.request
from concurrent.futures import ThreadPoolExecutor
from util import *
import numpy as np
from PIL import Image

URL = 'https://s3.amazonaws.com/elevation-tiles-prod/terrarium/{}/{}/{}.png'
ss = lambda x, a, b: (lambda t: t * t * (3 - 2 * t))(np.clip((np.asarray(x, float) - a) / (b - a), 0, 1))


def tile(z, x, y):
    c = os.path.join(HOME, 'assets', 'dem', f'{z}_{x}_{y}.png')
    if not os.path.exists(c):
        os.makedirs(os.path.dirname(c), exist_ok=True); err = None
        for k in range(4):
            try:
                b = urllib.request.urlopen(urllib.request.Request(URL.format(z, x, y), headers={'User-Agent': 'hyperreal-3d-skill'}), timeout=25).read(); break
            except Exception as e: err = e; time.sleep(1 + k)
        else: raise RuntimeError(f'could not download terrain heights ({err}). This step needs the internet.')
        with open(c + '.part', 'wb') as f: f.write(b)
        os.replace(c + '.part', c)
    a = np.asarray(Image.open(c).convert('RGB')).astype('f4'); return a[..., 0] * 256 + a[..., 1] + a[..., 2] / 256 - 32768


class Dem:
    """heights around lat/lon at one zoom; h(x east m, y north m)"""
    def __init__(s, lat, lon, z, half):
        n = 2 ** z; s.m = 40075016.7 * math.cos(math.radians(lat)) / n / 256; s.px = (lon + 180) / 360 * n * 256; s.py = (1 - math.asinh(math.tan(math.radians(lat))) / math.pi) / 2 * n * 256; r = half / s.m + 2
        x0, x1 = int((s.px - r) // 256), int((s.px + r) // 256); y0, y1 = max(0, int((s.py - r) // 256)), min(n - 1, int((s.py + r) // 256)); K = [(i, j) for j in range(y0, y1 + 1) for i in range(x0, x1 + 1)]
        with ThreadPoolExecutor(8) as ex: T = list(ex.map(lambda k: tile(z, k[0] % n, k[1]), K))
        s.H = np.zeros(((y1 - y0 + 1) * 256, (x1 - x0 + 1) * 256), 'f4'); s.ox, s.oy = x0 * 256, y0 * 256
        for (i, j), t in zip(K, T): s.H[(j - y0) * 256:(j - y0 + 1) * 256, (i - x0) * 256:(i - x0 + 1) * 256] = t
        s.H = np.maximum(s.H, 0)
    def __call__(s, x, y):
        u = np.clip(s.px - s.ox + np.asarray(x, float) / s.m - .5, 0, s.H.shape[1] - 1.01); v = np.clip(s.py - s.oy - np.asarray(y, float) / s.m - .5, 0, s.H.shape[0] - 1.01); i, j = v.astype(int), u.astype(int); f, g = v - i, u - j
        sm = lambda q: q * q * (3 - 2 * q); f, g = (f + sm(f)) / 2, (g + sm(g)) / 2
        return (s.H[i, j] * (1 - f) + s.H[i + 1, j] * f) * (1 - g) + (s.H[i, j + 1] * (1 - f) + s.H[i + 1, j + 1] * f) * g


def summit(lat, lon, reach):  # highest point near the given place (a click on a map is never exact)
    d = Dem(lat, lon, 11, reach); g = np.arange(-reach, reach + 1, d.m); X, Y = np.meshgrid(g, g); Z = d(X, Y) - 40 * (np.hypot(X, Y) / 1000) ** 1.2; Z[np.hypot(X, Y) > reach] = -9e9; k = np.unravel_index(int(np.argmax(Z)), Z.shape)
    return lat + Y[k] / 111320, lon + X[k] / (111320 * math.cos(math.radians(lat)))


def viewpoint(core, zs, az_want, dist_want):
    """a place on the ground to look from: the summit in sight, high in the view, open ground in front"""
    best = None
    for R in ([dist_want] if dist_want else (3500, 4500, 5500, 7000, 8500)):
        for az in ([az_want] if az_want is not None else range(0, 360, 10)):
            a = math.radians(az); q = np.linspace(0, 1, 160); x, y = math.sin(a) * R, math.cos(a) * R; g = core(x, y); z = float(g) + 90; line = z + (zs - z) * q; h = core(x * (1 - q), y * (1 - q)); clear = float((line - h)[3:-6].min())
            up = math.degrees(math.atan2(zs - z, R)); wide = np.array([float(core(x * .55 + math.cos(a) * w, y * .55 - math.sin(a) * w)) for w in (-1500, -700, 700, 1500)])
            sc = min(up, 24) + .012 * min(clear, 0) + .004 * min(0, z - wide.max()) + (.5 if az in range(130, 235) else 0)
            if best is None or sc > best[0]: best = (sc, az, R, z, up, clear)
    return best


def sharpen(d):   # radar heights are blurred: give ridges and summits their edge back
    import cv2; d.H = cv2.GaussianBlur(d.H, (0, 0), 24 / d.m)   # first take out the grid pattern of the source
    for r, k in ((110, .9), (50, .9)):
        q = d.H - cv2.GaussianBlur(d.H, (0, 0), r / d.m); d.H = d.H + k * np.clip(q, -60, 60)
    return d


def gullies(h, ax, amp=1.0):
    """What water and ice do to a mountain: ribs and gullies that run downhill, finer and finer. Every size follows the slope left by the one before."""
    X, Y = np.meshgrid(ax, ax); D = np.maximum(np.abs(X), np.abs(Y)); keep = 1 - ss(D, 8200, 16000); m = int(np.argmax(ax > -16000)); M = slice(m, len(ax) - m); X, Y, keep = X[M, M], Y[M, M], keep[M, M]; o = h.copy(); a1 = ax[M]
    for k, (L, A) in enumerate(((900, 58), (430, 32), (205, 13), (98, 5), (47, 2))):
        z = o[M, M]; gy, gx = np.gradient(z, a1, a1); g = np.hypot(gx, gy) + 1e-6; cx, cy = -gy / g, gx / g; px, py = X / L + k * 7.7, Y / L + k * 3.1; ix, iy = np.floor(px), np.floor(py); num = 0; den = 0
        T = np.random.default_rng(70 + k).random((128, 128, 3))
        for i in (-1, 0, 1):
            for j in (-1, 0, 1):
                q = T[((iy + j).astype(int)) % 128, ((ix + i).astype(int)) % 128]; dx = px - ix - i - q[..., 0]; dy = py - iy - j - q[..., 1]; w = np.exp(-2.6 * (dx * dx + dy * dy)); num = num + w * np.cos(6.2832 * (1.05 * (dx * cx + dy * cy) + q[..., 2])); den = den + w
        c = num / den; o[M, M] = z + amp * A * (2 * ((1 + c) / 2) ** 1.7 - .75) * ss(g, .22, 1.15) * keep * ss(L / (2.5 * np.gradient(a1)[None, :].repeat(len(a1), 0).clip(np.gradient(a1)[:, None])), .7, 1.5)
    return o


def main():
    P = os.path.abspath(sys.argv[1]); F = film(P); fps = F.get('fps', 24); W, H = F['size']; S = [s for s in F['shots'] if s['id'] == sys.argv[2]]
    if not S: die(f'no shot "{sys.argv[2]}" in film.json')
    S = S[0]; pl = S.get('place') or {}; pr = S.get('params') or {}
    if 'lat' not in pl or 'lon' not in pl: die('this shot needs "place": {"name": "...", "lat": .., "lon": ..}')
    clip = load(os.path.join(P, 'footage', 'clip.json')) if S.get('from_footage') else None
    try:
        lat, lon = summit(float(pl['lat']), float(pl['lon']), float(pr.get('search_m', 2500))); core = sharpen(Dem(lat, lon, 13, 10500)); far = Dem(lat, lon, 9, 150000); mid = Dem(lat, lon, 11, 46000)
    except RuntimeError as e: die(str(e))
    zs = float(core(0, 0)); V = viewpoint(core, zs, pr.get('look_from_deg'), pr.get('distance_m')); _, az, R, z, up, clear = V
    # one mesh: fine around the mountain, coarser outwards, seamless (steps grow with the distance)
    N = int(pr.get('detail', 760)); q = np.linspace(0, 1, N); u = np.minimum(q / .72, 1); r = np.where(q < .72, 8200 * (.42 * u + .58 * u * u), 8200 * (150000 / 8200) ** ((np.maximum(q, .72) - .72) / .28)); ax = np.r_[-r[::-1][:-1], r]; X, Y = np.meshgrid(ax, ax); D = np.maximum(np.abs(X), np.abs(Y)); w = ss(D, 8000, 10000)
    h = np.where(w < 1, core(np.clip(X, -10400, 10400), np.clip(Y, -10400, 10400)), 0) * (1 - w) + far(X, Y) * w
    wm = 1 - ss(D, 30000, 42000); C = lambda q: np.clip(q, -45000, 45000); h = np.where((w > 0) & (wm > 0), h + (mid(C(X), C(Y)) - far(X, Y)) * w * wm, h)   # real ridges between the fine land and the far land
    h = gullies(h, ax, float(pr.get('ruggedness', 1)))
    ca = math.radians(az); dc = np.hypot(X - math.sin(ca) * R, Y - math.cos(ca) * R); w0 = 1 - ss(dc, 1000, 2300); h = h * (1 - w0) + np.minimum(h, z - 170 - .10 * (2300 - np.minimum(dc, 2300))) * w0   # nothing right in front of the lens
    a = math.radians(az); A = np.array([math.sin(a), math.cos(a), 0]); n = max(2, int(round(S['dur'] * fps))) + 2; cam = np.zeros((n, 10), 'f4')
    u, v = (clip['summit'] if clip else pr.get('summit_at', [.5, .34])); lens = float(clip['lens'] if clip else pr.get('lens', 28)); offx = (u - .5) * 36 / lens; offy = (.5 - v) * 36 * H / W / lens
    th0 = math.atan2(z - zs, R); r0 = math.hypot(R, z - zs); hold = float(pr.get('hold', 2.2 if clip else .4)); end = float(pr.get('end_km', 95 if pr.get('to_space', True) else 0)) * 1000; T = S['dur']
    for i in range(n):
        t = i / fps; e = ss(t, hold * .55, T); drift = ss(t, 0, hold + 1.5)
        if end: th = th0 + (math.pi / 2 - .02 - th0) * ss(t, hold + .1, hold + (T - hold) * .88); rr = r0 * (1 - .07 * drift) * math.exp(math.log(end / r0) * float(ss(t, hold, T * 1.12) ** 1.25) * 1.0)
        else: th = th0 + math.radians(float(pr.get('rise_deg', 26))) * float(e); rr = r0 * (1 - float(pr.get('push', .35)) * float(e))
        sw = math.radians(float(pr.get('orbit_deg', 24))) * float(ss(t, hold * .8, T)); A2 = np.array([math.sin(a + sw), math.cos(a + sw), 0]); pos = np.array([0, 0, zs]) + rr * (A2 * math.cos(th) + np.array([0, 0, 1]) * math.sin(th)); g = float(core(pos[0], pos[1])) if max(abs(pos[0]), abs(pos[1])) < 10000 else 0; pos[2] = max(pos[2], g + 70)
        fw = np.array([0, 0, zs]) - pos; fw /= np.linalg.norm(fw); el = math.asin(-fw[2]); upv = np.array([0, 0, 1]) * math.cos(el) + np.array([*(fw[:2] / (np.linalg.norm(fw[:2]) + 1e-9)), 0]) * math.sin(el); rt = np.cross(fw, upv); k = 1 - float(ss(t, hold * .8, hold + (T - hold) * .55))
        f2 = fw - rt * offx * k - upv * offy * k; f2 /= np.linalg.norm(f2); r2 = np.cross(f2, upv); r2 /= np.linalg.norm(r2); u2 = np.cross(r2, f2); cam[i] = np.r_[pos, f2, u2, lens + (26 - lens) * float(ss(t, hold, T))]
    sd = math.radians(float(pr.get('sun_from_deg', (az + 62) % 360))); se = math.radians(float(pr.get('sun_height_deg', 27))); sun = np.array([math.sin(sd) * math.cos(se), math.cos(sd) * math.cos(se), math.sin(se)], 'f4')
    os.makedirs(os.path.join(P, 'world'), exist_ok=True); np.savez_compressed(os.path.join(P, 'world', S['id'] + '.npz'), h=h.astype('f4'), ax=ax.astype('f4'), cam=cam, sun=sun, summit=np.float32(zs), near=np.float32(r0))
    top = cam[-3, 6:9]; save(os.path.join(P, 'world', S['id'] + '.json'), dict(place=pl.get('name', ''), lat=round(lat, 5), lon=round(lon, 5), summit_m=round(zs), camera_from_deg=az, distance_m=R, summit_angle_deg=round(up, 1), sight_clear_m=round(clear), heading_deg=round(math.degrees(math.atan2(top[0], top[1])), 2)))
    print(f"{pl.get('name', 'place')}: summit {zs:.0f} m at {lat:.4f}, {lon:.4f}; camera {R/1000:.1f} km away, looking from {az} degrees, summit {up:.0f} degrees up, {'in clear sight' if clear > 0 else 'PARTLY HIDDEN by a ridge: try look_from_deg / distance_m'}; {h.shape[0]}x{h.shape[1]} points")


if __name__ == '__main__': main()
