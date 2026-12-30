"""Shared helpers: paths, ffmpeg, film.json. Python 3.9+."""
import json, os, subprocess, sys
sys.dont_write_bytecode = True
FF = os.environ.get('H3D_FFMPEG') or 'ffmpeg'
FP = os.environ.get('H3D_FFPROBE') or ''
SKILL = os.environ.get('H3D_SKILL') or os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
HOME = os.environ.get('H3D_HOME') or os.path.join(os.path.expanduser('~'), '.hyperreal-3d')


def die(msg):
    print('PROBLEM: ' + msg, file=sys.stderr); sys.exit(1)


def load(p):
    with open(p, encoding='utf-8') as f: return json.load(f)


def save(p, o):
    os.makedirs(os.path.dirname(p), exist_ok=True)
    with open(p, 'w', encoding='utf-8') as f: json.dump(o, f, indent=1, ensure_ascii=False); f.write('\n')


def film(P): return load(os.path.join(P, 'film.json'))


def probe(path):
    """width, height (as shown), fps, seconds, has sound: read with OpenCV + ffmpeg, so ffprobe is not needed"""
    import cv2, re
    c = cv2.VideoCapture(path)
    if not c.isOpened(): die(f'cannot open the video {path}')
    ok, im = c.read()
    if not ok: die(f'no picture in {path}')
    fps = c.get(cv2.CAP_PROP_FPS) or 24; n = c.get(cv2.CAP_PROP_FRAME_COUNT); c.release()
    r = subprocess.run([FF, '-hide_banner', '-i', path], capture_output=True, text=True, encoding='utf-8', errors='replace').stderr
    m = re.search(r'Duration: (\d+):(\d+):([\d.]+)', r); dur = int(m[1]) * 3600 + int(m[2]) * 60 + float(m[3]) if m else n / fps
    return dict(w=im.shape[1], h=im.shape[0], fps=fps, dur=dur, audio='Audio:' in r)


def cover(w, h):  # ffmpeg filter: fill the frame, crop the overflow, never stretch
    return f'scale={w}:{h}:force_original_aspect_ratio=increase:flags=lanczos,crop={w}:{h}'


def frames_of(path, w, h, fps, t0, n):
    """yield n BGR frames of a video, resampled to fps, cropped to w x h"""
    import numpy as np
    p = subprocess.Popen([FF, '-v', 'error', '-ss', f'{max(0, t0):.4f}', '-i', path, '-vf', f'fps={fps},{cover(w, h)}', '-frames:v', str(n), '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-'], stdout=subprocess.PIPE)
    last = None
    try:
        for _ in range(n):
            b = p.stdout.read(w * h * 3)
            if len(b) < w * h * 3:
                if last is None: die(f'no picture at {t0:.2f} s in {path}')
                yield last; continue
            last = np.frombuffer(b, 'u1').reshape(h, w, 3); yield last
    finally:
        p.stdout.close(); p.kill(); p.wait()


def plan(F):
    """timing of every shot: film second it starts, frames, and the overlap (frames) with the shot before it"""
    fps = F.get('fps', 24); out = []; t = 0
    for i, s in enumerate(F['shots']):
        d = (s['to'] - s.get('from', 0)) if s['scene'] == 'footage' else s['dur']
        n = max(1, int(round(d * fps))); j = s.get('join', 'cut'); ov = 0 if i == 0 or j == 'cut' else int(round({'fade': .4, 'cloud': .8}.get(j, .4) * fps))
        if j == 'fade' and s.get('fade'): ov = int(round(float(s['fade']) * fps))
        if i: ov = min(ov, n - 1, out[-1]['n'] - 1)
        t -= ov; out.append(dict(shot=s, start=t, n=n, ov=ov, join=j if i else 'cut')); t += n
    return out, t
