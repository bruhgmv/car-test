"""Looks at the finished video like a strict viewer. check.py <project> <draft|final>  -> checks/<q>_sheet.jpg, checks/<q>.json"""
import os, re, subprocess, sys
from util import *
import numpy as np, cv2


def main():
    P = os.path.abspath(sys.argv[1]); q = sys.argv[2] if len(sys.argv) > 2 else 'draft'; F = film(P); fps = F.get('fps', 24); PL, N = plan(F); v = os.path.join(P, 'out', q + '.mp4')
    if not os.path.exists(v): die(f'{v} is missing: run finish {q}')
    c = cv2.VideoCapture(v); G = []; keep = []; n = 0; want = set(np.linspace(0, N - 1, 24).round().astype(int).tolist()); small = []
    while True:
        ok, im = c.read()
        if not ok: break
        s = cv2.resize(im, (160, 90), interpolation=cv2.INTER_AREA); small.append(s.astype('i2')); 
        if n in want: t = cv2.resize(im, (480, int(480 * im.shape[0] / im.shape[1])), interpolation=cv2.INTER_AREA); cv2.putText(t, f'{n / fps:.1f}s', (8, 24), 0, .7, (255, 255, 255), 2); keep.append(t)
        n += 1
    os.makedirs(os.path.join(P, 'checks'), exist_ok=True); bad = []; ok_ = []
    (ok_ if n == N else bad).append(f'length: {n} frames, planned {N}')
    M = np.array([s.mean() for s in small]); dk = [i for i in range(int(.3 * fps), n - int(1.0 * fps)) if M[i] < 4]
    J0 = [(p['start'] - fps, p['start'] + p['ov'] + fps) for p in PL[1:]]; dk = [i for i in dk if not any(a <= i <= b for a, b in J0)]   # flying through a pupil or into space may be black
    if dk: bad.append(f'black pictures at {sorted({round(i / fps, 1) for i in dk})[:6]} s')
    df = np.array([np.abs(small[i] - small[i - 1]).mean() for i in range(1, n)]); cuts = {p['start'] for p in PL}
    fl = [i for i in range(2, n - 1) if df[i - 1] > 14 and df[i] > 14 and np.abs(small[i + 1] - small[i - 1]).mean() < .45 * min(df[i - 1], df[i])]
    if fl: bad.append(f'one-picture flashes at {[round(i / fps, 2) for i in fl[:6]]} s')
    if q == 'final':
        run = 0; fz = []
        for i, d in enumerate(df):
            run = run + 1 if d < .02 else 0
            if run == int(.4 * fps): fz.append(round(i / fps, 1))
        if fz: bad.append(f'frozen picture at {fz[:6]} s')
    for a, b in zip(PL, PL[1:]):  # does the 3D start exactly on the filmed picture?
        if a['shot']['scene'] == 'footage' and b['shot'].get('from_footage') and b['ov'] == 0:
            e = float(np.abs(small[b['start']] - small[b['start'] - 1]).mean()); (ok_ if e < 6 else bad).append(f"hand-over from footage to 3D: difference {e:.1f} of 255 (good under 6)")
    LIM = 26 if q == 'final' else 60   # a draft draws every 4th picture: bigger steps are normal
    J = []   # every place where one shot becomes the next: brightness must not jump, and six pictures to look at
    for a, b in zip(PL, PL[1:]):
        s0, ln = b['start'], max(1, b['ov']); mid = s0 + ln // 2; at = [max(0, min(n - 1, int(round(x)))) for x in ((s0 - 6, s0 - 1, s0, s0 + 1, s0 + 6, s0 + 12) if b['ov'] == 0 else (s0 - 3, s0 + ln * .2, mid - 1, mid + 1, s0 + ln * .8, s0 + ln + 3))]; J.append((a['shot']['id'], b['shot']['id'], at)); nm = f"{a['shot']['id']} -> {b['shot']['id']}"
        w = df[max(0, s0 - 2):s0 + ln + 1]; e = float(w.max()) if len(w) else 0
        if b['shot'].get('join', 'cut') != 'cut': (ok_ if e < LIM else bad).append(f'{nm}: biggest step inside the change {e:.0f} of 255 (good under {LIM})')
    if J:
        c = cv2.VideoCapture(v); want = {i for x in J for i in x[2]}; got = {}; i = 0
        while want - set(got):
            r_, im = c.read()
            if not r_: break
            if i in want: got[i] = cv2.resize(im, (400, int(400 * im.shape[0] / im.shape[1])), interpolation=cv2.INTER_AREA)
            i += 1
        z = [np.hstack([got[k] for k in x[2]]) for x in J if all(k in got for k in x[2])]
        if z: cv2.imwrite(os.path.join(P, 'checks', q + '_joins.jpg'), np.vstack(z), [1, 90]); print(f"  LOOK at checks/{q}_joins.jpg: one row per change ({'; '.join(x[0] + ' -> ' + x[1] for x in J)})")
    r = subprocess.run([FF, '-hide_banner', '-i', v, '-af', 'ebur128=peak=true', '-f', 'null', '-'], capture_output=True, text=True, encoding='utf-8', errors='replace').stderr; I = re.findall(r'I:\s+(-?[\d.]+) LUFS', r); K = re.findall(r'Peak:\s+(-?[\d.]+) dBFS', r)
    if I: (ok_ if -20 < float(I[-1]) < -11 and float(K[-1]) < -.3 else bad).append(f'sound {I[-1]} LUFS, peak {K[-1]} dB')
    else: bad.append('no sound')
    os.makedirs(os.path.join(P, 'checks'), exist_ok=True); rows = [np.hstack(keep[i:i + 4]) for i in range(0, len(keep) // 4 * 4, 4)]; sh = os.path.join(P, 'checks', q + '_sheet.jpg'); cv2.imwrite(sh, np.vstack(rows), [1, 88]); save(os.path.join(P, 'checks', q + '.json'), dict(ok=ok_, problems=bad))
    for x in ok_: print('  OK      ', x)
    for x in bad: print('  PROBLEM ', x)
    print(('CHECK OK' if not bad else 'CHECK FOUND PROBLEMS') + f'. Now LOOK at {sh} yourself: numbers cannot see ugly.'); sys.exit(1 if bad else 0)


if __name__ == '__main__': main()
