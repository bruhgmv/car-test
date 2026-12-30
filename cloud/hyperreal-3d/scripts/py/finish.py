"""Joins the shots, grades, adds glow, lens and grain, puts the sound under it, writes the video.
finish.py <project> <draft|final> [--w 1920]   -> out/draft.mp4 or out/final.mp4"""
import argparse, glob, os, subprocess, sys
from util import *
import numpy as np, cv2
cv2.setNumThreads(4)
S1 = lambda x: (lambda t: t * t * (3 - 2 * t))(min(1, max(0, x)))


class Pics:
    """the pictures of one 3D shot; a draft has every 4th frame, the ones between are blended"""
    def __init__(s, d, w, h):
        s.I = sorted(int(os.path.basename(p)[:4]) for p in glob.glob(os.path.join(d, '[0-9][0-9][0-9][0-9].jpg'))); s.d, s.w, s.h, s.c = d, w, h, {}
    def one(s, k):
        if k not in s.c:
            if len(s.c) > 4: s.c.pop(next(iter(s.c)))
            im = cv2.imread(os.path.join(s.d, f'{k:04d}.jpg'))
            if im is None: die(f'broken picture {k:04d}.jpg in {s.d}: delete it and render again')
            s.c[k] = cv2.resize(im, (s.w, s.h), interpolation=cv2.INTER_LANCZOS4 if im.shape[1] < s.w else cv2.INTER_AREA).astype('f4') / 255 if im.shape[1] != s.w else im.astype('f4') / 255
        return s.c[k]
    def get(s, f, exact):
        i = int(np.searchsorted(s.I, f))
        if i < len(s.I) and s.I[i] == f: return s.one(f)
        if exact: return None
        a = s.I[max(0, i - 1)]; b = s.I[min(i, len(s.I) - 1)]
        if b <= a: return s.one(a)
        k = (f - a) / (b - a); return s.one(a) * (1 - k) + s.one(b) * k


def cloud_noise(w, h, seed=3):
    r = np.random.default_rng(seed); o = np.zeros((h, w), 'f4')
    for k, a in ((3, 1.), (6, .6), (12, .35), (25, .2)): o += a * cv2.resize(r.random((k, int(k * w / h) + 1)).astype('f4'), (w, h), interpolation=cv2.INTER_CUBIC)
    return cv2.normalize(o, None, 0, 1, cv2.NORM_MINMAX)


def look(x, k, n, L, rg, vg):
    """k = 0 leaves the picture alone (filmed parts), 1 = the full film look"""
    if k > 0:
        w, h = x.shape[1], x.shape[0]; c = float(L.get('contrast', .22)); g = x * x * (3 - 2 * x); y = x * (1 - c) + g * c; l = y.mean(-1, keepdims=True); t = float(L.get('warm', .5)); y = y + (l * np.array([-.018, .0, .018], 'f4') + (1 - l) * np.array([.014, .003, -.010], 'f4')) * t; y = np.clip(y, 0, 1)
        sm = cv2.resize(y, (w // 4, h // 4), interpolation=cv2.INTER_AREA); hi = np.clip(sm - .80, 0, 1) * 5; gl = cv2.GaussianBlur(hi, (0, 0), w / 4 * .008) * .10 + cv2.GaussianBlur(hi, (0, 0), w / 4 * .035) * .07; y = 1 - (1 - y) * (1 - cv2.resize(gl, (w, h)) * float(L.get('glow', 1)))
        y = y * vg; x = x * (1 - k) + y * k
    gr = float(L.get('grain', 1)) * (.35 + .65 * k)
    if gr > 0: x = x + cv2.GaussianBlur(rg.normal(0, 1, x.shape[:2]).astype('f4'), (0, 0), .7 * x.shape[1] / 1920 + .2)[..., None] * .011 * gr * (.35 + .65 * (1 - x))
    return x


def main():
    a = argparse.ArgumentParser(); a.add_argument('project'); a.add_argument('quality', choices=['draft', 'final']); a.add_argument('--w', type=int); a = a.parse_args()
    P = os.path.abspath(a.project); F = film(P); fps = F.get('fps', 24); W, H = F['size']; q = a.quality; w = a.w or (960 if q == 'draft' else W); w -= w % 2; h = int(round(w * H / W / 2)) * 2; PL, N = plan(F); L = F.get('look') or {}
    src = []
    for p in PL:
        s = p['shot']
        if s['scene'] == 'footage': src.append(frames_of(os.path.join(P, s['src']), w, h, fps, s.get('from', 0), p['n']))
        else:
            d = Pics(os.path.join(P, 'shots', s['id'], q), w, h); need = p['n'] if q == 'final' else 1
            if len(d.I) < need: die(f"shot {s['id']}: {len(d.I)} of {p['n']} pictures rendered. Run: render {q} first")
            src.append(d)
    os.makedirs(os.path.join(P, 'out'), exist_ok=True); out = os.path.join(P, 'out', q + '.mp4'); wav = os.path.join(P, 'out', 'sound.wav')
    c = [FF, '-v', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-s', f'{w}x{h}', '-r', str(fps), '-i', '-'] + (['-i', wav, '-map', '0:v', '-map', '1:a', '-c:a', 'aac', '-b:a', '256k'] if os.path.exists(wav) else [])
    c += ['-c:v', 'libx264', '-crf', '16' if q == 'final' else '21', '-preset', 'medium' if q == 'final' else 'veryfast', '-pix_fmt', 'yuv420p', '-color_primaries', 'bt709', '-color_trc', 'bt709', '-colorspace', 'bt709', '-movflags', '+faststart', out]
    pr = subprocess.Popen(c, stdin=subprocess.PIPE); yy, xx = np.mgrid[0:h, 0:w].astype('f4'); vg = (1 - .20 * np.clip(np.hypot((xx - w / 2) / (w / 2), (yy - h / 2) / (h / 2)) - .55, 0, 1) ** 1.6)[..., None]; rg = np.random.default_rng(1); CN = cloud_noise(w, h)[..., None]; miss = []
    def pic(i, f):
        p = PL[i]; s = p['shot']; k = f - p['start']
        if s['scene'] == 'footage': return next(src[i]).astype('f4') / 255, 0.
        im = src[i].get(k, q == 'final')
        if im is None: miss.append((s['id'], k)); im = np.zeros((h, w, 3), 'f4')
        lk = 1.
        if s.get('from_footage') and i and PL[i - 1]['shot']['scene'] == 'footage': hold = float((s.get('params') or {}).get('hold', 2.2)); lk = S1((k / fps - hold * .8) / 1.8)   # the film look arrives together with the 3D
        return im, lk
    for f in range(N):
        on = [i for i, p in enumerate(PL) if p['start'] <= f < p['start'] + p['n']]; x, k = pic(on[0], f)
        for i in on[1:]:
            y, k2 = pic(i, f); u = (f - PL[i]['start'] + 1) / (PL[i]['ov'] + 1)
            if PL[i]['join'] == 'cloud':  # fly through a white cloud
                m = np.clip((np.sin(np.pi * u) * 1.9 + (CN - .5) * 1.1 * np.sin(np.pi * u) - .25), 0, 1); e = S1((u - .38) / .24); wh = (.90 + .08 * CN) * np.array(PL[i]['shot'].get('cloud_colour', [1, 1, 1])[::-1], 'f4'); b = x * (1 - e) + y * e; x = b * (1 - m) + wh * m
            else: e = S1(u); x = x * (1 - e) + y * e
            k = k * (1 - S1(u)) + k2 * S1(u)
        x = look(x, k, f, L, rg, vg); t = f / fps; end = float(L.get('fade_out', .8)); x = x * (S1((N / fps - t) / end) if end else 1)
        pr.stdin.write((np.clip(x, 0, 1) * 255 + .5).astype('u1').tobytes())
    pr.stdin.close()
    if pr.wait(): die('ffmpeg could not write the video')
    if miss: die(f'{len(miss)} pictures missing, for example {miss[:4]}: render again (it only makes the missing ones)')
    print(f'{out}  {N / fps:.2f} s, {w}x{h}, {fps} fps, sound {os.path.exists(wav)}')


if __name__ == '__main__': main()
