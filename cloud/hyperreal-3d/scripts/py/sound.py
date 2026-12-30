"""Soundtrack made in code (nothing to license): wind, rumble, whooshes, space air, a soft score, on the film's own cuts.
sound.py <project>   -> out/sound.wav. film.json "sound": {"score": true, "score_level": 1, "effects": 1, "footage": 1, "own": "music.mp3"}"""
import math, os, subprocess, sys
from util import *
import numpy as np
SR = 48000


def noise(n, lo, hi, seed, tilt=.5):
    f = np.fft.rfftfreq(n, 1 / SR); r = np.random.default_rng(seed); X = (r.normal(size=len(f)) + 1j * r.normal(size=len(f))) / np.maximum(f, 20) ** tilt * (1 / (1 + (lo / np.maximum(f, 1)) ** 4)) * (1 / (1 + (f / hi) ** 4)); x = np.fft.irfft(X, n); return x / np.sqrt((x ** 2).mean() + 1e-12)
def env(t, k): return np.interp(t, *zip(*k))
def stereo(a, b, k=.35): return np.stack([a + k * b, a - k * b], 1)


def whoosh(sec, seed, peak=.62):
    n = int(sec * SR); t = np.arange(n) / n; o = np.zeros(n)
    for i, (lo, hi) in enumerate(((90, 400), (300, 1400), (1200, 5200))): c = peak + (i - 1) * .05; o += noise(n, lo, hi, seed + i) * np.exp(-((t - c) / (.20 - .03 * i)) ** 2) * (1, .55, .22)[i]
    p = np.clip((t - peak) * 3, -1, 1); return np.stack([o * (1 - .5 * p), o * (1 + .5 * p)], 1) / (np.abs(o).max() + 1e-9)
def boom(sec=2.6, f0=62):
    n = int(sec * SR); t = np.arange(n) / SR; x = np.sin(2 * np.pi * np.cumsum(f0 * np.exp(-t * 1.3) + 26) / SR) * np.exp(-t * 2.1) + .20 * noise(n, 40, 700, 5) * np.exp(-t * 9); return stereo(x, 0 * x) / np.abs(x).max()


def main():
    P = os.path.abspath(sys.argv[1]); F = film(P); O = F.get('sound') or {}; fps = F.get('fps', 24); PL, N = plan(F); D = N / fps; n = int(round(D * SR)); t = np.arange(n) / SR; mix = np.zeros((n, 2)); fx = float(O.get('effects', 1))
    def put(a, at, g):
        i = int(at * SR); a = a[max(0, -i):]; i = max(0, i); a = a[:max(0, n - i)]; mix[i:i + len(a)] += a * g * fx
    def bed(a, k): mix[:] += a[:, None] * env(t, k)[:, None] * fx if a.ndim == 1 else a * env(t, k)[:, None] * fx
    gust = .6 + .4 * np.interp(t, np.arange(0, D + 2, .7), np.random.default_rng(9).random(len(np.arange(0, D + 2, .7)))); wind = stereo(noise(n, 120, 900, 21), noise(n, 200, 2600, 22), .5) * .040 * gust[:, None]; air = stereo(noise(n, 30, 160, 31, 1.), noise(n, 40, 220, 32, 1.), .6) * .055; run = stereo(noise(n, 200, 1600, 41), noise(n, 300, 3000, 42), .5) * .026
    sea = stereo(noise(n, 60, 700, 51), noise(n, 400, 5200, 52), .5) * .050 * (.45 + .55 * np.sin(np.pi * t / 5.3) ** 2 * (.7 + .3 * np.sin(t * .9)))[:, None]
    KIND = {'mountain': 'wind', 'hand': 'wind', 'eye': 'air', 'stars': 'air', 'earth': 'air', 'runner': 'crowd'}; foot = np.zeros(n)
    for i, p in enumerate(PL):
        s = p['shot']; a, b = p['start'] / fps, (p['start'] + p['n']) / fps; ov = max(.25, p['ov'] / fps); k = [(0, 0)] + ([(max(0, a - .01), 0)] if a > 0 else []) + [(min(a + ov, b), 1), (max(a + ov, b - .5), 1), (b + .01, 0), (D + 1, 0)]; k = sorted(k, key=lambda q: q[0]); kind = s.get('sound', KIND.get(s['scene'], 'none'))
        if s['scene'] == 'footage':
            if s.get('mute'): continue
            r = subprocess.run([FF, '-v', 'error', '-ss', str(s.get('from', 0)), '-i', os.path.join(P, s['src']), '-t', str(b - a), '-vn', '-ac', '2', '-ar', str(SR), '-f', 'f32le', '-'], capture_output=True).stdout
            if len(r) > 8000:
                y = np.frombuffer(r, 'f4').reshape(-1, 2).astype(float); j = int(a * SR); y = y[:n - j]; e = np.clip(np.minimum(np.arange(len(y)) / (.02 * SR), (len(y) - np.arange(len(y))) / (.25 * SR)), 0, 1); mix[j:j + len(y)] += y * e[:, None] * float(O.get('footage', 1))
            continue
        if kind == 'wind': bed(wind, k)
        elif kind == 'air': bed(air, k)
        elif kind == 'crowd': bed(run, k)
        elif kind == 'sea': bed(sea, k)
        if s['scene'] == 'mountain':
            h = a + float((s.get('params') or {}).get('hold', 2.2 if s.get('from_footage') else .4))
            if s.get('from_footage'): put(whoosh(2.2, 60), h - .9, .20); put(boom(), h + .35, .34); put(whoosh(1.6, 70, .3), h + .6, .12)
            put(whoosh(max(2., (b - h) * .8), 80, .8), h + 1.2, .26)
        if s['scene'] == 'hand':
            for q, g in ((.72, .16), (4.38, .24), (4.84, .20), (5.12, .22), (5.42, .16)): put(boom(1.4, 70) if q > 1 else whoosh(1.0, 61), a + q - float(s.get('_t0', 0)), g)
        if i and p['join'] != 'cut': put(whoosh(1.7, 90 + i), a - .55, .24)
        if s['scene'] == 'earth': put(boom(3.4, 48), a + .3, .30)
        if s['scene'] == 'runner':  # soft steps from the real foot plants
            q = os.path.join(P, 'shots', s['id'], 'motion.npz')
            if os.path.exists(q):
                z = np.load(q, allow_pickle=True)
                for x in (z['steps'] if 'steps' in z.files else [])[:200]: put(stereo(noise(4800, 90, 900, 7) * np.exp(-np.arange(4800) / 700), 0) * .3, a + float(x), .10)
    if O.get('own'):
        r = subprocess.run([FF, '-v', 'error', '-i', os.path.join(P, O['own']), '-ac', '2', '-ar', str(SR), '-t', str(D), '-f', 'f32le', '-'], capture_output=True).stdout; y = np.frombuffer(r, 'f4').reshape(-1, 2).astype(float); y = y[:n]
        if not len(y): die(f"cannot read the music file {O['own']}")
        mix[:len(y)] += y * float(O.get('score_level', 1)) * .5
    elif O.get('score', True):
        CH = [(38, 50, 57, 62, 66, 69), (35, 47, 54, 59, 62, 66), (43, 50, 55, 59, 66, 71), (33, 45, 52, 57, 61, 64)]; L = max(3.2, D / max(1, round(D / 4.6))); sc = np.zeros((n, 2)); rg = np.random.default_rng(2)
        for c in range(int(math.ceil(D / L))):
            a, b = c * L, (c + 1) * L; e = np.clip((t - a + .6) / 1.8, 0, 1) * np.clip((b + .9 - t) / 1.6, 0, 1); e = e * e * (3 - 2 * e); k = e > 0; tt = t[k]
            for q, m in enumerate(CH[c % 4]):
                f = 440 * 2 ** ((m - 69) / 12)
                for d in (-.0022, .0019, .0004): ph = rg.uniform(0, 6.28); w = sum(np.sin(2 * np.pi * f * (1 + d) * h * tt + ph * h) / h ** 1.9 for h in range(1, 6)); pn = .5 + .35 * math.sin(q * 2.1 + d * 900); w = w * e[k] * (1 + .18 * np.sin(2 * np.pi * (.11 + .03 * q) * tt + q)) * (.55 if m < 45 else .30); sc[k, 0] += w * (1 - pn); sc[k, 1] += w * pn
        M = n + int(2.6 * SR); ir = np.random.default_rng(5).normal(0, 1, (int(2.6 * SR), 2)) * np.exp(-np.arange(int(2.6 * SR)) / SR * 2.2)[:, None]; wet = np.stack([np.fft.irfft(np.fft.rfft(sc[:, c], M) * np.fft.rfft(ir[:, c], M), M)[:n] for c in (0, 1)], 1); sc = sc / np.abs(sc).max() + .5 * wet / np.abs(wet).max(); first = next((p['start'] / fps for p in PL if p['shot']['scene'] != 'footage'), 0); g = env(t, [(0, .25 if first > .5 else 1), (max(.01, first), .35 if first > .5 else 1), (first + 3, 1), (D + 1, 1)]); mix += sc / np.sqrt((sc ** 2).mean()) * .050 * g[:, None] * float(O.get('score_level', 1))
    mix *= (np.clip(t / .05, 0, 1) * np.clip((D - t) / .7, 0, 1))[:, None]; mix = np.tanh(mix * 1.1); os.makedirs(os.path.join(P, 'out'), exist_ok=True); o = os.path.join(P, 'out', 'sound.wav')
    r = subprocess.run([FF, '-v', 'error', '-y', '-f', 'f64le', '-ar', str(SR), '-ac', '2', '-i', '-', '-af', 'loudnorm=I=-15:TP=-1.5:LRA=11', '-ar', str(SR), o], input=mix.tobytes())
    if r.returncode: die('ffmpeg could not write the sound')
    print(f'{o}  {D:.2f} s')


if __name__ == '__main__': main()
