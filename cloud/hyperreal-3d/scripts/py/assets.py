"""Downloads once: photo textures (Poly Haven, CC0) and the depth model (Depth Anything V2 Small, Apache 2.0).
assets.py [--check] | --test-clip out.mp4"""
import hashlib, subprocess, sys, time, urllib.request
from concurrent.futures import ThreadPoolExecutor
from util import *
TEXTURES = {'rock_face_03': ['Diffuse', 'Displacement'], 'aerial_rocks_02': ['Diffuse']}
SHORT = {'Diffuse': 'col', 'Displacement': 'dsp', 'Rough': 'rgh', 'nor_gl': 'nor'}
MODEL = ('https://huggingface.co/onnx-community/depth-anything-v2-small/resolve/4472b7362082ad9968fee890ca0f1e5aca36b93d/onnx/model_quantized.onnx', 'fcf51f1b230362b28690bb9d1809bf0431f29cad20534e3f589bd7285547f20d')
UA = {'User-Agent': 'hyperreal-3d-skill'}


def get(u):
    for k in range(4):
        try: return urllib.request.urlopen(urllib.request.Request(u, headers=UA), timeout=60).read()
        except Exception as e:
            err = e; time.sleep(1 + 2 * k)
    die(f'download failed: {u}\n{err}\nCheck the internet connection (sandboxes often block it), then run setup again.')


def put(p, b):
    os.makedirs(os.path.dirname(p), exist_ok=True)
    with open(p + '.part', 'wb') as f: f.write(b)
    os.replace(p + '.part', p)


def main():
    T = [(a, m, os.path.join(HOME, 'assets', 'tex', f'{a}_{SHORT[m]}.jpg')) for a, ms in TEXTURES.items() for m in ms]; mp = os.path.join(HOME, 'models', 'depth-anything-v2-small.onnx')
    todo = [t for t in T if not os.path.exists(t[2])]; nm = not os.path.exists(mp)
    if '--check' in sys.argv: sys.exit(1 if todo or nm else 0)
    def tex(t):
        j = json.loads(get(f'https://api.polyhaven.com/files/{t[0]}')); r = j[t[1]]; k = '2k' if t[1] == 'Diffuse' and '2k' in r else '1k'; f = r[k]['jpg']; b = get(f['url'])
        if hashlib.md5(b).hexdigest() != f['md5']: die(f'{t[0]} arrived damaged: run setup again')
        put(t[2], b); print(f'  texture {os.path.basename(t[2])}  {len(b) / 1e6:.1f} MB', flush=True)
    with ThreadPoolExecutor(4) as ex: list(ex.map(tex, todo))
    if nm:
        b = get(MODEL[0])
        if hashlib.sha256(b).hexdigest() != MODEL[1]: die('the depth model arrived damaged: run setup again')
        put(mp, b); print(f'  depth model  {len(b) / 1e6:.0f} MB')


def clip(out):  # a small invented mountain clip for the self test: sky, a snowy peak, hills, a slow camera drift
    import cv2, numpy as np
    w, h = 960, 540; r = np.random.default_rng(3); x = np.arange(w + 80); f = lambda s, a: np.interp(x, np.linspace(0, w + 80, s), r.normal(0, a, s))
    pk = 150 + np.abs(x - 520) * .62 + f(40, 9) + f(160, 4); hl = 390 + f(9, 22) + f(60, 5); yy = np.arange(h)[:, None]; n = cv2.GaussianBlur(r.normal(0, 1, (h, w + 80)).astype('f4'), (0, 0), 2) * 60
    sky = np.array([225, 190, 140]) * (1 - yy[..., None] / h * .1) + np.array([10, 25, 60]) * (yy[..., None] / h); im = np.broadcast_to(sky, (h, w + 80, 3)).copy(); sn = (yy < pk + 150 + n); im = np.where((yy > pk)[..., None], np.where(sn[..., None], [236, 232, 228], [96, 92, 92]) + n[..., None], im); im = np.where((yy > hl)[..., None], np.array([44, 74, 58]) + n[..., None] * .4, im); im = cv2.GaussianBlur(np.clip(im, 0, 255).astype('u1'), (0, 0), .8)
    p = subprocess.Popen([FF, '-v', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-s', f'{w}x{h}', '-r', '24', '-i', '-', '-c:v', 'libx264', '-crf', '14', '-pix_fmt', 'yuv420p', out], stdin=subprocess.PIPE)
    for i in range(60): p.stdin.write(np.ascontiguousarray(im[:, i // 2:i // 2 + w]).tobytes())
    p.stdin.close(); sys.exit(p.wait())


def one(a, d):  # one Poly Haven texture for a scene of your own
    j = json.loads(get(f'https://api.polyhaven.com/files/{a}'))
    for m, k in SHORT.items():
        if m in j and 'jpg' in j[m].get('2k', {}): b = get(j[m]['2k']['jpg']['url']); put(os.path.join(d, f'{a}_{k}.jpg'), b); print(f'  {os.path.join(d, a + "_" + k + ".jpg")}  {len(b) / 1e6:.1f} MB', flush=True)


if __name__ == '__main__':
    if '--tex' in sys.argv: i = sys.argv.index('--tex'); one(sys.argv[i + 1], sys.argv[i + 2]); sys.exit(0)
    clip(sys.argv[sys.argv.index('--test-clip') + 1]) if '--test-clip' in sys.argv else main()
