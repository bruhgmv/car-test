#!/usr/bin/env node
// Hyperreal 3D CLI: one entry point, the same on Windows, macOS and Linux (no shell scripts).
//   node h3d.mjs install --app <claude|codex|antigravity|gemini|opencode|cursor|agents>
//   node h3d.mjs setup [--engine blender|bloodshot]   private Python, depth model, photo textures; checks Blender or installs Bloodshot. Prints "All set"
//   node h3d.mjs doctor | selftest [--engine ..]
//   node h3d.mjs new <project> [--template footage-to-space|mountain-to-space|hand-to-stars|runner|empty] [--engine ..] [--size 1920x1080]
//   node h3d.mjs listen <voice note>            what was said, as text (runs on this computer)
//   node h3d.mjs footage <project> <video> [--at s] [--lens mm]     reads a filmed clip so it can turn into 3D
//   node h3d.mjs world <project>                real heights + camera move for every mountain shot
//   node h3d.mjs still <project> <shot> <1.5,3,7> [--w 960] [--spp 24] [--blur]   test pictures -> checks/still_<shot>.jpg
//   node h3d.mjs make <project> draft|final [--shot id] [--w 1600] [--spp 48] [--fresh]   render + sound + finish + check
//   node h3d.mjs render|sound|finish|check <project> [draft|final]       the same steps one by one (render resumes where it stopped)
//   node h3d.mjs texture <project> <asset name>  a free photo texture from polyhaven.com/textures -> <project>/tex/
//   node h3d.mjs feet <project> [shot]          every frame of a running shot: do the feet slide?
// Tools live in ~/.hyperreal-3d (H3D_HOME). Overrides: H3D_PY, H3D_FFMPEG_DIR, H3D_BLENDER, H3D_CPU=1 (no graphics card).
import { spawn, spawnSync } from 'node:child_process';
import { existsSync, mkdirSync, readFileSync, rmSync, readdirSync, statSync, statfsSync, writeFileSync, cpSync, renameSync, realpathSync } from 'node:fs';
import { join, resolve, dirname, basename, delimiter } from 'node:path';
import { homedir, platform } from 'node:os';
import { createHash } from 'node:crypto';
import { fileURLToPath } from 'node:url';

const HERE = dirname(fileURLToPath(import.meta.url));
const SKILL = dirname(HERE);
const NAME = 'hyperreal-3d';
const WIN = platform() === 'win32', MAC = platform() === 'darwin';
const HOME = homedir();
const ROOT = !WIN && typeof process.getuid === 'function' && process.getuid() === 0;
const DATA = process.env.H3D_HOME || join(HOME, '.hyperreal-3d');
const VENV = join(DATA, 'venv');
const PY_PACKAGES = ['numpy', 'pillow', 'opencv-python-headless', 'onnxruntime'];
const exe = (n) => n + (WIN ? '.exe' : '');
const say = (...a) => console.log(...a);
const die = (m, code = 1) => { console.error(m); process.exit(code); };

// ------------------------------------------------------------------ finding tools
function which(name) {
  for (const d of (process.env.PATH || '').split(delimiter)) {
    if (!d) continue;
    for (const n of WIN ? [name + '.exe', name + '.cmd', name] : [name]) {
      const p = join(d.replace(/^"|"$/g, ''), n);
      try { if (statSync(p).isFile()) return p; } catch { /* not here */ }
    }
  }
  return null;
}
function subdirs(dir) { try { return readdirSync(dir).map((n) => join(dir, n)).filter((p) => statSync(p).isDirectory()); } catch { return []; } }
function ffDirs() {
  const d = [];
  if (process.env.H3D_FFMPEG_DIR) d.push(process.env.H3D_FFMPEG_DIR);
  d.push(join(DATA, 'bin'));
  if (WIN) {
    const la = process.env.LOCALAPPDATA || join(HOME, 'AppData', 'Local');
    d.push(join(la, 'Microsoft', 'WinGet', 'Links'));
    for (const pkg of subdirs(join(la, 'Microsoft', 'WinGet', 'Packages')).filter((p) => /ffmpeg/i.test(basename(p))))
      for (const b of subdirs(pkg)) d.push(join(b, 'bin'));
    d.push('C:\\ffmpeg\\bin', join(process.env.ProgramFiles || 'C:\\Program Files', 'ffmpeg', 'bin'),
      join(process.env.ProgramData || 'C:\\ProgramData', 'chocolatey', 'bin'), join(HOME, 'scoop', 'shims'));
  } else d.push('/opt/homebrew/bin', '/usr/local/bin', '/usr/bin', '/snap/bin', join(HOME, '.local', 'bin'));
  return d;
}
function ffbin(name, quiet = false) {
  const onPath = which(name);
  if (onPath) return onPath;
  for (const d of ffDirs()) { const p = join(d, exe(name)); if (existsSync(p)) return p; }
  if (quiet) return null;
  die(`${name} not found. Install it: ${hint('ffmpeg')}  (then open a NEW terminal), or run setup (it falls back to a private copy)`);
}
function hint(what) {
  return {
    ffmpeg: WIN ? 'winget install Gyan.FFmpeg' : MAC ? 'brew install ffmpeg' : `${ROOT ? '' : 'sudo '}apt-get install -y ffmpeg`,
    python: WIN ? 'winget install Python.Python.3.12' : MAC ? 'brew install python@3.12  (or the installer from python.org)' : `${ROOT ? '' : 'sudo '}apt-get install -y python3 python3-venv`,
    node: WIN ? 'winget install OpenJS.NodeJS.LTS' : MAC ? 'brew install node' : `${ROOT ? '' : 'sudo '}apt-get install -y nodejs`,
    blender: WIN ? 'winget install BlenderFoundation.Blender   (or blender.org/download)' : MAC ? 'brew install --cask blender   (or download it from blender.org and drag it into Applications)' : 'sudo snap install blender --classic   (or blender.org/download)',
  }[what];
}
const venvPython = () => join(VENV, WIN ? 'Scripts' : 'bin', exe('python'));
function python(quiet = false) {
  if (process.env.H3D_PY && existsSync(process.env.H3D_PY)) return process.env.H3D_PY;
  if (existsSync(venvPython())) return venvPython();
  if (quiet) return null;
  die(`No Hyperreal 3D Python yet: run  node "${join(HERE, 'h3d.mjs')}" setup`);
}
function basePython() {
  const cands = WIN
    ? [['py', '-3.12'], ['py', '-3.11'], ['py', '-3.13'], ['py', '-3.10'], ['py', '-3'], ['python'], ['python3']]
    : [['python3.12'], ['python3.11'], ['python3.13'], ['python3.10'], ['python3'], ['/usr/bin/python3'], ['python'], ['python3.9']];
  if (WIN) { const la = process.env.LOCALAPPDATA || join(HOME, 'AppData', 'Local'); for (const v of ['312', '311', '313', '310']) for (const b of [join(la, 'Programs', 'Python'), process.env.ProgramFiles || 'C:\\Program Files']) cands.push([join(b, `Python${v}`, 'python.exe')]); }
  else for (const b of ['/opt/homebrew/bin', '/usr/local/bin', join(HOME, '.local', 'bin')]) for (const v of ['3.12', '3.11', '3.13', '3.10']) cands.push([`${b}/python${v}`]);
  for (const c of cands) {
    const r = spawnSync(c[0], [...c.slice(1), '-c', 'import sys, venv; print(sys.version_info[0], sys.version_info[1])'], { encoding: 'utf8' });
    if (r.error || r.status !== 0) continue;
    const [maj, min] = (r.stdout || '').trim().split(' ').map(Number);
    if (maj === 3 && min >= 9 && min <= 14) return c;
  }
  return null;
}
function findBlender() {
  const c = [process.env.H3D_BLENDER, '/Applications/Blender.app/Contents/MacOS/Blender', join(HOME, 'Applications', 'Blender.app', 'Contents', 'MacOS', 'Blender'),
    which('blender'), '/snap/bin/blender'];
  if (WIN) for (const pf of [process.env.ProgramFiles, process.env['ProgramFiles(x86)']].filter(Boolean)) {
    const root = join(pf, 'Blender Foundation');
    if (existsSync(root)) for (const d of readdirSync(root).sort().reverse()) c.push(join(root, d, 'blender.exe'));
  }
  if (WIN) { const la = process.env.LOCALAPPDATA || join(HOME, 'AppData', 'Local'); const st = join(la, 'Microsoft', 'WindowsApps', 'blender.exe'); c.push(st); }
  for (const p of c) if (p && existsSync(p)) return p;
  return null;
}
function blenderVersion(bl) {
  const r = spawnSync(bl, ['-b', '--factory-startup', '--version'], { encoding: 'utf8', timeout: 120e3 });
  const m = (r.stdout || '').match(/Blender (\d+)\.(\d+)/); return m ? [Number(m[1]), Number(m[2])] : null;
}

// ------------------------------------------------------------------ running things
function toolEnv(extra = {}) {
  const env = { ...process.env, PYTHONUTF8: '1', PYTHONIOENCODING: 'utf-8', H3D_SKILL: SKILL, H3D_HOME: DATA, H3D_COMMON: join(SKILL, 'scenes', 'common.py'), PYTHONDONTWRITEBYTECODE: '1', ...extra };
  const ffm = ffbin('ffmpeg', true), ffp = ffbin('ffprobe', true);
  if (ffm) env.H3D_FFMPEG = ffm; if (ffp) env.H3D_FFPROBE = ffp;
  const dirs = [ffm, ffp].filter(Boolean).map((p) => dirname(p)).filter((d, i, a) => a.indexOf(d) === i);
  const keys = Object.keys(env).filter((k) => k.toUpperCase() === 'PATH');
  const key = keys[0] || 'PATH'; const old = keys.length ? env[key] : '';
  for (const k of keys) delete env[k];
  env[key] = [...dirs, old].filter(Boolean).join(delimiter);
  return env;
}
function killTree(pid) {
  if (!pid) return;
  if (WIN) spawnSync('taskkill', ['/PID', String(pid), '/T', '/F'], { stdio: 'ignore' });
  else { try { process.kill(pid, 'SIGKILL'); } catch { /* gone */ } }
}
function run(cmd, args, opts = {}) {
  const r = spawnSync(cmd, args, { stdio: opts.capture ? ['ignore', 'pipe', 'pipe'] : 'inherit', shell: false, encoding: 'utf8', maxBuffer: 1 << 28, ...opts });
  if (r.error && r.error.code === 'ETIMEDOUT') { killTree(r.pid); if (!opts.allowFail) die(`${basename(cmd)} took too long and was stopped`); return r; }
  if (r.error) { if (opts.allowFail) return r; die(`could not start ${cmd}: ${r.error.message}`); }
  if (r.status !== 0 && !opts.allowFail) {
    console.error(`${basename(cmd)} failed (exit ${r.status})`); if (opts.capture) console.error((r.stderr || '') + (r.stdout || ''));
    process.exit(r.status || 1);
  }
  return r;
}
function py(script, args, opts = {}) { return run(python(), ['-X', 'utf8', join(HERE, 'py', script), ...args], { env: toolEnv(), ...opts }); }
function opt(name, def) { const i = process.argv.indexOf(`--${name}`); return i > 0 && process.argv[i + 1] !== undefined ? process.argv[i + 1] : def; }
const flag = (name) => process.argv.includes(`--${name}`);
function positional() {
  const a = process.argv.slice(3), out = [], valued = new Set(['--app', '--engine', '--template', '--size', '--at', '--lens', '--shot', '--w', '--spp']);
  for (let i = 0; i < a.length; i++) { if (valued.has(a[i])) { i++; continue; } if (a[i].startsWith('--')) continue; out.push(a[i]); }
  return out;
}
const readJSON = (f) => JSON.parse(readFileSync(f, 'utf8'));
const writeJSON = (f, o) => { mkdirSync(dirname(f), { recursive: true }); writeFileSync(f, JSON.stringify(o, null, 1) + '\n', 'utf8'); };
const bloodshot = () => import('./bloodshot.mjs');
const TEMPLATES = readdirSync(join(SKILL, 'templates')).filter((f) => f.endsWith('.json')).map((f) => f.slice(0, -5));
const SCENES = () => readdirSync(join(SKILL, 'scenes')).filter((f) => /^(mountain|earth|stars|hand|eye|runner)\.py$/.test(f)).map((f) => f.slice(0, -3));

function project(p) {
  if (!p) die('which project? Give the project folder.');
  const P = resolve(p); if (!existsSync(join(P, 'film.json'))) die(`${P} has no film.json: make a project first with  node h3d.mjs new "${P}"`);
  let F; try { F = readJSON(join(P, 'film.json')); } catch (e) { die(`film.json is not valid JSON: ${e.message}`); }
  validate(P, F); return [P, F];
}
function validate(P, F) {
  const bad = []; const ids = new Set();
  if (!Array.isArray(F.shots) || !F.shots.length) die('film.json has no shots');
  if (!Array.isArray(F.size) || F.size.some((n) => !(n > 0) || n % 2)) bad.push('"size" must be two even numbers, like [1920,1080]');
  if (!['blender', 'bloodshot'].includes(F.engine || 'blender')) bad.push('"engine" is blender or bloodshot');
  F.shots.forEach((s, i) => {
    const w = `shot ${i + 1} (${s.id || 'no id'})`;
    if (!/^[A-Za-z0-9_-]{1,40}$/.test(s.id || '')) bad.push(`${w}: "id" must be letters, numbers, - or _`); else if (ids.has(s.id)) bad.push(`${w}: id used twice`); ids.add(s.id);
    if (s.join && !['cut', 'fade', 'cloud'].includes(s.join)) bad.push(`${w}: "join" is cut, fade or cloud`);
    if (s.scene === 'footage') { if (!s.src) bad.push(`${w}: needs "src" (run footage first)`); else if (!(s.to > (s.from || 0))) bad.push(`${w}: "to" must be later than "from"`); return; }
    if (!/^[a-z0-9_]+$/.test(s.scene || '')) bad.push(`${w}: "scene" is missing`); else if (!scenePath(P, s.scene) && !bloodFile(P, s)) bad.push(`${w}: no scene "${s.scene}". Ready: ${SCENES().join(', ')}. Your own go in ${join(P, 'scenes')}`);
    if (!(s.dur > 0 && s.dur < 120)) bad.push(`${w}: "dur" (seconds) is missing`);
    if (s.scene === 'mountain' && !(s.place && Number.isFinite(s.place.lat) && Number.isFinite(s.place.lon))) bad.push(`${w}: needs "place": {"name","lat","lon"}`);
  });
  if (bad.length) die('film.json needs fixing:\n  ' + bad.join('\n  '));
}
function scenePath(P, n) { for (const p of [join(P, 'scenes', n + '.py'), join(SKILL, 'scenes', n + '.py')]) if (existsSync(p)) return p; return null; }
function lock() {   // one heavy render at a time keeps the computer usable
  const f = join(DATA, 'render.lock'); mkdirSync(DATA, { recursive: true });
  for (let k = 0; ; k++) {
    try { writeFileSync(f, String(process.pid), { flag: 'wx' }); break; } catch {
      let pid = 0, alive = false; try { pid = Number(readFileSync(f, 'utf8')); process.kill(pid, 0); alive = true; } catch (e) { alive = e.code === 'EPERM'; }
      if (!alive || !pid) { rmSync(f, { force: true }); continue; }
      if (k === 0) say(`  another render is running (process ${pid}): waiting for it`);
      Atomics.wait(new Int32Array(new SharedArrayBuffer(4)), 0, 0, 2000);
    }
  }
  const off = () => { try { if (readFileSync(f, 'utf8') === String(process.pid)) rmSync(f, { force: true }); } catch { /* gone */ } };
  process.on('exit', off); for (const s of ['SIGINT', 'SIGTERM']) process.on(s, () => { off(); process.exit(130); });
}

// ------------------------------------------------------------------ setup / doctor
const assetsOk = () => { const r = spawnSync(python(true) || 'none', ['-X', 'utf8', join(HERE, 'py', 'assets.py'), '--check'], { encoding: 'utf8', env: toolEnv() }); return r.status === 0; };
async function rows(engine) {
  const R = []; R.push(['node 18+', parseInt(process.versions.node, 10) >= 18, process.version, hint('node')]);
  const ff = ffbin('ffmpeg', true); R.push(['ffmpeg', !!ff, ff || '', hint('ffmpeg')]);
  const p = python(true); let ok = false; if (p) ok = spawnSync(p, ['-X', 'utf8', '-c', 'import numpy, PIL, cv2, onnxruntime'], { encoding: 'utf8' }).status === 0;
  R.push(['private Python', ok, ok ? p : '', 'node h3d.mjs setup']); R.push(['depth model + photo textures', ok && assetsOk(), join(DATA, 'assets'), 'node h3d.mjs setup  (needs the internet once)']);
  const bl = findBlender(), v = bl ? blenderVersion(bl) : null, bok = !!v && (v[0] >= 5 || (v[0] === 4 && v[1] >= 5));
  R.push(['Blender 4.5+ (5.2 best)', bok, bl ? `${bl} ${v ? v.join('.') : '(does not start)'}` : 'not installed', hint('blender'), engine === 'bloodshot']);
  try { const b = await bloodshot(); const s = b.supported(); const f = s.ok && b.find(DATA); R.push(['Bloodshot', !!f, s.ok ? (f || 'not installed') : `not for this computer: ${s.why}`, s.ok ? 'node h3d.mjs setup --engine bloodshot' : '', engine !== 'bloodshot']); } catch (e) { R.push(['Bloodshot', false, e.message, '', engine !== 'bloodshot']); }
  return R;
}
function show(R) { for (const [n, ok, i, fix, optional] of R) say(`  ${ok ? 'OK     ' : optional ? 'OPTION ' : 'MISSING'} ${n}${i ? '  ' + i : ''}${ok || !fix ? '' : `\n          fix: ${fix}`}`); return R.every((r) => r[1] || r[4]); }
async function setup() {
  const engine = (opt('engine') || 'blender').toLowerCase(); if (!['blender', 'bloodshot'].includes(engine)) die('--engine is blender or bloodshot');
  say(`Hyperreal 3D setup (${platform()}, engine ${engine}, tools in ${DATA})`); mkdirSync(DATA, { recursive: true });
  if (engine === 'bloodshot') { const s = (await bloodshot()).supported(); if (!s.ok) die(`Bloodshot does not run on this computer: ${s.why}\nUse Blender:  node h3d.mjs setup --engine blender`); }
  const p = python(true); const have = p && spawnSync(p, ['-X', 'utf8', '-c', 'import numpy, PIL, cv2, onnxruntime']).status === 0;
  if (!have) {
    if (!existsSync(venvPython())) { const b = basePython(); if (!b) die(`  MISSING Python 3.9-3.14\n          fix: ${hint('python')}`); say(`  making a private Python (from ${b.join(' ')})`); run(b[0], [...b.slice(1), '-m', 'venv', VENV]); }
    say(`  installing ${PY_PACKAGES.join(', ')} (about 100 MB)`); run(venvPython(), ['-m', 'pip', 'install', '--disable-pip-version-check', '-q', '--upgrade', 'pip'], { allowFail: true }); run(venvPython(), ['-m', 'pip', 'install', '--disable-pip-version-check', '-q', ...PY_PACKAGES]);
  }
  if (!ffbin('ffmpeg', true)) {
    say('  no ffmpeg found: installing a private copy (about 30 MB)'); run(venvPython(), ['-m', 'pip', 'install', '--disable-pip-version-check', '-q', 'imageio-ffmpeg']);
    const src = run(venvPython(), ['-X', 'utf8', '-c', 'import imageio_ffmpeg; print(imageio_ffmpeg.get_ffmpeg_exe())'], { capture: true }).stdout.trim().split('\n').pop(); mkdirSync(join(DATA, 'bin'), { recursive: true }); cpSync(src, join(DATA, 'bin', exe('ffmpeg'))); if (!WIN) spawnSync('chmod', ['+x', join(DATA, 'bin', 'ffmpeg')]);
  }
  py('assets.py', []);
  if (engine === 'bloodshot') await (await bloodshot()).setup(DATA, { log: (m) => say('  ' + m) });
  const ok = show(await rows(engine)); if (ok) writeJSON(join(DATA, 'config.json'), { engine });
  say(ok ? 'All set' : 'Fix the MISSING lines, then run setup again.'); process.exit(ok ? 0 : 1);
}
const defaultEngine = () => { try { return readJSON(join(DATA, 'config.json')).engine; } catch { return 'blender'; } };

// ------------------------------------------------------------------ projects
function newProject(dir, tpl, o = {}) {
  const P = resolve(dir); if (existsSync(P) && readdirSync(P).some((f) => !/^(brief\.md|\.DS_Store|.*\.(txt|m4a|mp3|wav|mp4|mov|jpe?g|png))$/i.test(f))) die(`${P} already holds a project or other files: choose another name`);
  if (!TEMPLATES.includes(tpl)) die(`--template is one of: ${TEMPLATES.join(', ')}`);
  const F = readJSON(join(SKILL, 'templates', tpl + '.json')); F.engine = o.engine || defaultEngine(); if (o.size) { const m = /^(\d+)x(\d+)$/.exec(o.size); if (!m) die('--size looks like 1920x1080'); F.size = [Number(m[1]), Number(m[2])]; }
  writeJSON(join(P, 'film.json'), F); return P;
}
function footage() {
  const [p, v] = positional(); const [P, F] = [resolve(p || ''), null]; if (!v) die('usage: node h3d.mjs footage <project> <video> [--at s]'); if (!existsSync(join(P, 'film.json'))) die(`no project in ${P}`); if (!existsSync(resolve(v))) die(`no video at ${resolve(v)}`);
  py('footage.py', [P, resolve(v), ...(opt('at') ? ['--at', opt('at')] : []), ...(opt('lens') ? ['--lens', opt('lens')] : [])]);
  const film = readJSON(join(P, 'film.json')), c = readJSON(join(P, 'footage', 'clip.json')); const s = film.shots.find((q) => q.scene === 'footage');
  if (s) { s.src = c.src; const keep = Math.max(.5, (s.to || 3) - (s.from || 0)); s.to = Number((c.at + 1 / (film.fps || 24)).toFixed(4)); s.from = Number(Math.max(0, s.to - keep).toFixed(4)); if (s.to - s.from < .1) s.to = s.from + .1; writeJSON(join(P, 'film.json'), film); say(`film.json: shot ${s.id} now plays ${s.from}-${s.to} s of the clip`); }
}
function world(P, F, force) {
  for (const s of F.shots.filter((q) => q.scene === 'mountain')) {
    const key = JSON.stringify([createHash('sha256').update(readFileSync(join(SKILL, 'scripts', 'py', 'world.py'))).digest('hex'), s.place, s.params || {}, s.dur, F.size, F.fps, s.from_footage && existsSync(join(P, 'footage', 'clip.json')) ? readFileSync(join(P, 'footage', 'clip.json'), 'utf8') : 0]); const k = join(P, 'world', s.id + '.key');
    if (s.from_footage && !existsSync(join(P, 'footage', 'clip.json'))) die(`shot ${s.id} starts from footage: run  node h3d.mjs footage "${P}" <video>  first`);
    if (!force && existsSync(join(P, 'world', s.id + '.npz')) && existsSync(k) && readFileSync(k, 'utf8') === key) continue;
    py('world.py', [P, s.id]); writeFileSync(k, key, 'utf8');
  }
}

// ------------------------------------------------------------------ rendering
function jobs(P, F, q) {
  const fps = F.fps || 24; let prev = null; const out = [];
  for (const s of F.shots) {
    if (s.scene !== 'footage') { const n = Math.max(1, Math.round(s.dur * fps)); out.push({ s: { ...s, ...(prev && prev.scene === 'mountain' ? { _after: prev.id } : {}) }, n, dir: join(P, 'shots', s.id, q) }); }
    prev = s;
  }
  return out;
}
const done = (dir) => { try { return new Set(readdirSync(dir).filter((f) => /^\d{4}\.jpg$/.test(f) && statSync(join(dir, f)).size > 0).map((f) => Number(f.slice(0, 4)))); } catch { return new Set(); } };
const bloodFile = (P, s) => [join(P, 'bloodshot', s.scene + '.blood'), join(SKILL, 'bloodshot', s.scene + '.blood')].find(existsSync);
const BLOOD_FOOTAGE = existsSync(join(SKILL, 'scripts', 'py', 'bs_footage.py'));
function engineOf(P, F, s) {
  const e = s.engine || F.engine || 'blender'; if (e !== 'bloodshot') return e;
  const why = !bloodFile(P, s) ? `there is no Blood version of "${s.scene}"` : s.from_footage && !BLOOD_FOOTAGE ? 'turning filmed footage into 3D needs Blender' : ''; if (!why) return e;
  if (!findBlender()) die(`shot ${s.id}: ${why}, and Blender is not installed. ${hint('blender')}`); return 'blender*' + why;
}
async function draw(P, F, j, frames, w, spp, dir) {
  let engine = engineOf(P, F, j.s); if (engine.startsWith('blender*')) { say(`  ${j.s.id}: drawn with Blender, because ${engine.slice(8)}`); engine = 'blender'; } const h = Math.round(w * F.size[1] / F.size[0] / 2) * 2; mkdirSync(dir, { recursive: true });
  const need = () => { const d = done(dir); return frames.filter((f) => !d.has(f)); }; let todo = need(); if (!todo.length) return;
  const job = { skill: SKILL, home: DATA, project: P, out: dir, w, h, spp, fps: F.fps || 24, dur: j.s.dur, shot: j.s, python: python(), blur: /[\\/]final$/.test(dir) || flag('blur') }; const t0 = Date.now(), total = todo.length;
  let last = 0, first = 0, n0 = 0; const tick = () => { const n = total - need().length; if (n && !first) { first = Date.now(); n0 = n; } if (n > n0 && Date.now() - last > 15000) { last = Date.now(); const each = (Date.now() - first) / (n - n0) / 1000; say(`  ${j.s.id}: ${n}/${total} pictures, ${each.toFixed(1)} s each, about ${Math.max(1, Math.ceil(each * (total - n) / 60))} min left`); } };
  if (engine === 'bloodshot') {
    const b = await bloodshot(); const film = bloodFile(P, j.s);
    if (!film) die(`shot ${j.s.id}: the scene "${j.s.scene}" has no Bloodshot version. Add "engine": "blender" to that shot in film.json, or write ${join(P, 'bloodshot', j.s.scene + '.blood')} (see reference/BLOODSHOT.md)`);
    await b.render(DATA, { ...job, frames: todo, film }, { log: (m) => { say('  ' + m); tick(); }, env: toolEnv() });
  } else {
    const bl = findBlender(); if (!bl) die(`Blender not found. ${hint('blender')}`);
    for (let k = 0; todo.length && k < 3; k++) {   // a crash or a stop only costs the picture it was on
      const jf = join(dir, 'job.json'), log = []; const slow = setTimeout(() => { if (need().length === todo.length) say(`  ${j.s.id}: no picture yet. Normal: Blender is preparing the graphics card (longest the very first time and after material changes). It is not stuck.`); }, 45000); writeJSON(jf, { ...job, frames: todo }); const before = todo.length;
      const code = await new Promise((ok) => {
        const c = spawn(bl, ['-b', '--factory-startup', '--python-exit-code', '1', '-P', scenePath(P, j.s.scene), '--', jf], { env: { ...toolEnv(), XDG_CACHE_HOME: join(DATA, 'cache', job.blur ? 'blur' : 'sharp') },   /* Blender saves the shaders with and without motion blur under one name: keep them apart, or every start takes minutes */ stdio: ['ignore', 'pipe', 'pipe'] });
        const eat = (d) => { const s = String(d); log.push(s); if (log.length > 400) log.shift(); if (/^FRAME/m.test(s)) tick(); }; c.stdout.on('data', eat); c.stderr.on('data', eat); c.on('error', (e) => { log.push(e.message); ok(1); }); c.on('close', ok); process.once('exit', () => killTree(c.exitCode === null ? c.pid : 0));
      });
      clearTimeout(slow); try { writeFileSync(join(dir, 'render.log'), log.join(''), 'utf8'); } catch { /* disk full: checked below */ } todo = need();
      if (todo.length && freeMB(P) < 200) die(`The disk is full. Free 2 GB or more, then run the same command again: finished pictures are kept.`);
      if (todo.length && code && todo.length === before) die(`shot ${j.s.id} could not be drawn. The end of ${join(dir, 'render.log')}:\n` + log.join('').split('\n').filter((l) => !/^(FRAME|STEP|Saved|Time)/.test(l)).slice(-14).join('\n'));
    }
  }
  todo = need(); if (todo.length) die(`shot ${j.s.id}: ${todo.length} pictures are still missing. Run the same command again: it continues where it stopped.`);
  say(`  ${j.s.id}: ${total} pictures in ${((Date.now() - t0) / 60000).toFixed(1)} min`);
}
function lookOf(P, F, s) {   // a changed scene file (or the files it is built on) means: draw again
  const h = createHash('sha256'), add = (f) => existsSync(f) && h.update(readFileSync(f));
  if (engineOf(P, F, s) === 'bloodshot') { add(bloodFile(P, s)); if (['hand', 'eye', 'stars'].includes(s.scene)) add(join(SKILL, 'bloodshot', 'hand.blood')); const d = join(SKILL, 'scripts', 'py'); readdirSync(d).filter((f) => f.startsWith('bs_')).sort().forEach((f) => add(join(d, f))); }
  else { add(scenePath(P, s.scene)); add(join(SKILL, 'scenes', 'common.py')); }
  return h.digest('hex');
}
const freeMB = (d) => { try { const s = statfsSync(d); return Math.round(s.bavail * s.bsize / 1e6); } catch { return 1e6; } };
async function render(P, F, q) {
  if (freeMB(P) < 400) die(`The disk is almost full (${freeMB(P)} MB left). Free 2 GB or more, then run the same command again: finished pictures are kept.`);
  const w = Number(opt('w') || (q === 'draft' ? 640 : Math.min(1600, F.size[0]))), spp = Number(opt('spp') || (q === 'draft' ? 10 : 48)); lock(); world(P, F, false);
  for (const j of jobs(P, F, q)) {
    if (opt('shot') && opt('shot') !== j.s.id) continue;
    const sig = JSON.stringify([w, spp, j.s, F.size, existsSync(join(P, 'world', j.s.id + '.key')) ? readFileSync(join(P, 'world', j.s.id + '.key'), 'utf8') : 0, lookOf(P, F, j.s), engineOf(P, F, j.s)]), sf = join(j.dir, 'settings.txt');
    if (flag('fresh') || (existsSync(sf) && readFileSync(sf, 'utf8') !== sig)) { for (const f of done(j.dir)) rmSync(join(j.dir, String(f).padStart(4, '0') + '.jpg'), { force: true }); }   // changed shot: its old pictures no longer count
    mkdirSync(j.dir, { recursive: true }); writeFileSync(sf, sig, 'utf8'); const fr = []; for (let f = 0; f < j.n; f++) if (q === 'final' || f % 4 === 0 || f === j.n - 1) fr.push(f);
    await draw(P, F, j, fr, w, spp, j.dir);
  }
}
async function still() {
  const [p, id, times] = positional(); const [P, F] = project(p); const j = jobs(P, F, 'still').find((q) => q.s.id === id); if (!j || !times) die('usage: node h3d.mjs still <project> <shot> <1.5,3,7>');
  const fr = [...new Set(times.split(',').map((t) => Math.min(j.n - 1, Math.max(0, Math.round(Number(t) * (F.fps || 24))))))]; if (fr.some((f) => !Number.isFinite(f))) die('times are seconds, like 1.5,3,7');
  lock(); world(P, F, false); rmSync(j.dir, { recursive: true, force: true }); rmSync(join(P, 'checks', `still_${id}.jpg`), { force: true }); await draw(P, F, j, fr.sort((a, b) => a - b), Number(opt('w') || 960), Number(opt('spp') || 24), j.dir); const o = join(P, 'checks', `still_${id}.jpg`); mkdirSync(dirname(o), { recursive: true }); py('sheet.py', [j.dir, o]); say(`LOOK at ${o}`);
}
async function make(P, F, q) { await render(P, F, q); py('sound.py', [P]); py('finish.py', [P, q]); const r = py('check.py', [P, q], { allowFail: true }); say(join(P, 'out', q + '.mp4')); process.exit(r.status || 0); }

async function selftest() {
  const engine = (opt('engine') || defaultEngine()).toLowerCase(), P = join(DATA, 'selftest'); rmSync(P, { recursive: true, force: true });
  if (!show(await rows(engine))) die('Run setup first.'); say('  a filmed mountain (made here) turns into 3D, then space: small and rough, a few minutes');
  newProject(P, 'footage-to-space', { engine }); { py('assets.py', ['--test-clip', join(P, 'test.mp4')]);
  run(process.execPath, [fileURLToPath(import.meta.url), 'footage', P, join(P, 'test.mp4')]); }
  const F = readJSON(join(P, 'film.json')); for (const s of F.shots) if (s.dur) s.dur = Math.min(s.dur, 5); writeJSON(join(P, 'film.json'), F);
  const r = run(process.execPath, [fileURLToPath(import.meta.url), 'make', P, 'draft', '--w', '384', '--spp', '4'], { allowFail: true });
  if (r.status) die('SELFTEST FAILED: read the lines above'); say(`SELFTEST OK   ${join(P, 'out', 'draft.mp4')}`);
}

// ------------------------------------------------------------------ install into an agent's personal skills folder
const APPS = {
  claude: ['.claude', 'skills'], codex: ['.agents', 'skills'], antigravity: ['.agents', 'skills'], agents: ['.agents', 'skills'],
  gemini: ['.gemini', 'skills'], opencode: ['.config', 'opencode', 'skills'], cursor: ['.cursor', 'skills'],
};
function install() {
  const app = (opt('app') || '').toLowerCase();
  if (!APPS[app]) {
    say(`usage: node h3d.mjs install --app <app>   (copies this skill folder into that app's personal skills folder)`);
    for (const [k, v] of Object.entries(APPS)) say(`  ${k.padEnd(12)} ${join(HOME, ...v, NAME)}`);
    say('  (codex, antigravity and agents share ~/.agents/skills, which Codex, Antigravity, Gemini CLI, OpenCode and Cursor all read)');
    process.exit(1);
  }
  const target = join(HOME, ...APPS[app], NAME);
  const real = (p) => { try { return realpathSync(p); } catch { return resolve(p); } };
  if (existsSync(target) && real(target) === real(SKILL)) { say(`${target}\nInstalled (already running from there)`); return; }
  const d = new Date(), z = (n) => String(n).padStart(2, '0');
  const stamp = `${d.getFullYear()}-${z(d.getMonth() + 1)}-${z(d.getDate())}-${z(d.getHours())}${z(d.getMinutes())}`;
  if (existsSync(target)) {   // an old copy goes OUT of every skills folder (a copy left inside one loads as a second skill)
    const bdir = join(HOME, 'skill-backups'); mkdirSync(bdir, { recursive: true });
    let b = join(bdir, `${NAME}-${stamp}`); for (let k = 2; existsSync(b); k++) b = join(bdir, `${NAME}-${stamp}-${k}`);
    try { renameSync(target, b); } catch { cpSync(target, b, { recursive: true }); rmSync(target, { recursive: true, force: true }); }
    say(`old copy moved to ${b}`);
  }
  mkdirSync(dirname(target), { recursive: true });
  cpSync(SKILL, target, { recursive: true, filter: (s) => !/(__pycache__|\.DS_Store|\.pyc$)/.test(s) });
  if (!existsSync(join(target, 'SKILL.md'))) die('copy failed: no SKILL.md in ' + target);
  say(`${target}\nInstalled. Next: node "${join(target, 'scripts', 'h3d.mjs')}" setup   then   selftest. Start a new ${app} session so the skill loads.`);
}

const cmd = process.argv[2]; const quality = (a) => { const q = a || 'draft'; if (!['draft', 'final'].includes(q)) die('draft or final?'); return q; };
switch (cmd) {
  case 'install': install(); break;
  case 'setup': await setup(); break;
  case 'doctor': process.exit(show(await rows(opt('engine') || defaultEngine())) ? 0 : 1); break;
  case 'selftest': await selftest(); break;
  case 'new': { const d = positional()[0]; if (!d) die(`usage: node h3d.mjs new <project> --template <${TEMPLATES.join('|')}>`); const P = newProject(d, opt('template') || 'footage-to-space', { engine: opt('engine'), size: opt('size') }); say(`${P}\nNext: write BRIEF.md and film.json (reference/DIRECTOR.md), then  make "${P}" draft`); break; }
  case 'listen': { const f = positional()[0]; if (!f || !existsSync(resolve(f))) die('usage: node h3d.mjs listen <voice note>'); if (spawnSync(python(), ['-c', 'import faster_whisper']).status !== 0) { say('  installing the speech model tool (once)'); run(python(), ['-m', 'pip', 'install', '--disable-pip-version-check', '-q', 'faster-whisper']); } py('listen.py', [resolve(f)]); break; }
  case 'footage': footage(); break;
  case 'world': { const [P, F] = project(positional()[0]); world(P, F, true); break; }
  case 'still': await still(); break;
  case 'render': case 'make': { const [p, q] = positional(); const [P, F] = project(p); if (cmd === 'make') await make(P, F, quality(q)); else await render(P, F, quality(q)); break; }
  case 'sound': { const [P] = project(positional()[0]); py('sound.py', [P]); break; }
  case 'finish': case 'check': { const [p, q] = positional(); const [P] = project(p); py(cmd + '.py', [P, quality(q)]); break; }
  case 'texture': { const [p, a] = positional(); const [P] = project(p); if (!a) die('which texture? A name from polyhaven.com/textures, like wood_table_worn'); py('assets.py', ['--tex', a, join(P, 'tex')]); break; }
  case 'feet': { const [p, id] = positional(); const [P] = project(p); py('feet.py', [P, ...(id ? [id] : [])]); break; }
  default: say(readFileSync(fileURLToPath(import.meta.url), 'utf8').split('\n').slice(1, 20).map((l) => l.replace(/^\/\/ ?/, '')).join('\n')); process.exit(cmd ? 1 : 0);
}
