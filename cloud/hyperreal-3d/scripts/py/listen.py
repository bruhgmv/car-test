"""A voice note as text, on this computer. listen.py <audio or video>"""
import subprocess, sys
from util import *
import numpy as np
from faster_whisper import WhisperModel
b = subprocess.run([FF, '-v', 'error', '-i', sys.argv[1], '-vn', '-ac', '1', '-ar', '16000', '-f', 'f32le', '-'], capture_output=True).stdout
if len(b) < 6400: die('no sound in that file')
S, i = WhisperModel('small', device='cpu', compute_type='int8', download_root=os.path.join(HOME, 'models')).transcribe(np.frombuffer(b, 'f4').copy(), vad_filter=True)
print(f'[language {i.language}]'); print(' '.join(s.text.strip() for s in S))
