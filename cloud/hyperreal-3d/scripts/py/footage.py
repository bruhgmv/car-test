"""Reads the user's clip so it can turn into 3D: the frame where 3D takes over, its depth, its sky, its summit.
footage.py <project> <video> [--at seconds] [--lens mm]   -> footage/clip.json, frame.png, land.npz, look.jpg"""
import argparse, os, shutil, subprocess, sys
from util import *
import numpy as np, cv2

MODEL = os.path.join(HOME, 'models', 'depth-anything-v2-small.onnx')


def depth(im):
    """relative closeness, 0 = farthest, 1 = nearest"""
    if not os.path.exists(MODEL): die('the depth model is missing: run setup again')
    import onnxruntime as ort
    h, w = im.shape[:2]; s = 518 / min(h, w); H, W = [int(round(x * s / 14)) * 14 for x in (h, w)]
    x = cv2.cvtColor(cv2.resize(im, (W, H), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB).astype('f4') / 255
    x = ((x - np.array([.485, .456, .406], 'f4')) / np.array([.229, .224, .225], 'f4')).transpose(2, 0, 1)[None]
    o = ort.SessionOptions(); o.intra_op_num_threads = max(1, min(6, (os.cpu_count() or 4) - 2)); se = ort.InferenceSession(MODEL, o, providers=['CPUExecutionProvider'])
    d = np.squeeze(se.run(None, {se.get_inputs()[0].name: x.astype('f4')})[0]).astype('f4')
    return (d - d.min()) / (np.ptp(d) + 1e-6)


def sky_mask(im, d):
    """sky = far, connected to the top of the picture, brighter or bluer and smoother than land"""
    h, w = d.shape; s = cv2.resize(im, (w, h), interpolation=cv2.INTER_AREA).astype('f4') / 255
    far = (d < .035).astype('u1'); n, lab = cv2.connectedComponents(far); top = set(np.unique(lab[:max(2, h // 60)])) - {0}
    m = np.isin(lab, list(top)).astype('u1') if top else np.zeros((h, w), 'u1')
    if .02 < m.mean() < .92:  # let the colours decide the exact edge
        g = np.full((h, w), cv2.GC_PR_BGD, 'u1'); k = np.ones((9, 9), 'u1'); g[cv2.erode(m, k, iterations=2) > 0] = cv2.GC_FGD; g[cv2.dilate(m, k, iterations=3) == 0] = cv2.GC_BGD; g[(m > 0) & (g != cv2.GC_FGD)] = cv2.GC_PR_FGD
        try:
            cv2.grabCut((s * 255).astype('u1'), g, None, np.zeros((1, 65)), np.zeros((1, 65)), 3, cv2.GC_INIT_WITH_MASK); q = np.isin(g, (cv2.GC_FGD, cv2.GC_PR_FGD)).astype('u1')
            if abs(float(q.mean()) - float(m.mean())) < .15: m = q
        except cv2.error: pass
        m = cv2.medianBlur(m, 5)
    return m


def main():
    a = argparse.ArgumentParser(); a.add_argument('project'); a.add_argument('video'); a.add_argument('--at', type=float); a.add_argument('--lens', type=float, default=28); a = a.parse_args()
    P = os.path.abspath(a.project); F = film(P); W, H = F['size']; D = os.path.join(P, 'footage'); os.makedirs(D, exist_ok=True)
    i = probe(a.video); src = os.path.join(D, 'clip' + os.path.splitext(a.video)[1].lower())
    if os.path.abspath(a.video) != src: shutil.copyfile(a.video, src)
    at = a.at if a.at is not None else max(0, i['dur'] - 2 / F.get('fps', 24)); at = min(at, max(0, i['dur'] - 1.5 / max(1, i['fps'])))
    im = next(frames_of(src, W, H, F.get('fps', 24), at, 1)).copy(); cv2.imwrite(os.path.join(D, 'frame.png'), im)
    d = depth(im); sk = sky_mask(im, d); land = 1 - sk; h, w = d.shape
    cols = np.where(land.any(0), land.argmax(0), h); mid = slice(int(w * .08), int(w * .92)); pu = int(np.argmin(cols[mid])) + mid.start; pv = int(cols[pu]); has_sky = bool(.02 < sk.mean() < .92)
    s = cv2.resize(im, (w, h), interpolation=cv2.INTER_AREA).astype('f4') / 255
    skyc = np.median(s[sk > 0], 0)[::-1] if has_sky else np.array([.62, .74, .86]); hz = s[(sk > 0) & (np.arange(h)[:, None] > pv - h * .05)]; hz = np.median(hz, 0)[::-1] if has_sky and len(hz) > 50 else skyc
    np.savez_compressed(os.path.join(D, 'land.npz'), depth=d, sky=sk)
    J = dict(src='footage/' + os.path.basename(src), at=round(at, 4), lens=a.lens, summit=[round(pu / w, 4), round(pv / h, 4)] if has_sky else [.5, .32], sky=has_sky, sky_colour=[round(float(x), 4) for x in skyc], horizon_colour=[round(float(x), 4) for x in hz], info=i)
    save(os.path.join(D, 'clip.json'), J)
    v = np.hstack([s, np.dstack([cv2.applyColorMap((d * 255).astype('u1'), cv2.COLORMAP_INFERNO).astype('f4') / 255]), s * (1 - .75 * sk[..., None])]); cv2.circle(v, (pu, pv), 7, (0, 0, 1), 2); cv2.imwrite(os.path.join(D, 'look.jpg'), (v * 255).astype('u1'))
    print(f"clip {i['w']}x{i['h']} {i['fps']:.2f} fps {i['dur']:.2f} s, sound {i['audio']}; 3D takes over at {at:.2f} s; sky found: {has_sky}; summit at {J['summit']}\nLOOK at footage/look.jpg (frame | depth | land only, red ring = the summit)")


if __name__ == '__main__': main()
