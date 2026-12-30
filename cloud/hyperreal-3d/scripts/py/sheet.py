"""Test pictures side by side. sheet.py <folder> <out.jpg>"""
import glob, os, sys
from util import *
import numpy as np, cv2
I = sorted(glob.glob(os.path.join(sys.argv[1], '[0-9][0-9][0-9][0-9].jpg')))
if not I: die('no pictures to show')
T = []
for p in I:
    im = cv2.imread(p); im = cv2.resize(im, (800, int(800 * im.shape[0] / im.shape[1])), interpolation=cv2.INTER_AREA); cv2.putText(im, 'frame ' + str(int(os.path.basename(p)[:4])), (10, 30), 0, .8, (255, 255, 255), 2); T.append(im)
n = 1 if len(T) == 1 else 2; T += [np.zeros_like(T[0])] * (-len(T) % n); cv2.imwrite(sys.argv[2], np.vstack([np.hstack(T[i:i + n]) for i in range(0, len(T), n)]), [1, 90])
