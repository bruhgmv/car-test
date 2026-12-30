// Bloodshot engine for Hyperreal 3D (Apple Silicon Macs and Linux x86_64). Node 18+, no dependencies.
//   node bloodshot.mjs check | setup | build <film.blood> [name] | render <job.json>
// Everything lands inside H3D_HOME (default ~/.hyperreal-3d): bloodshot/ and bloodshot-oidn/. Delete those two folders to uninstall.
//
// What setup downloads, all from GitHub over HTTPS:
//  1. github.com/anomalyco/bloodshot at one fixed commit (MIT, about 15 MB; git checks the commit hash).
//  2. Then the repository's own scripts/bloodshot setup, a file inside that checkout, not a script piped from the web:
//       Blood 0.0.23 compiler release (about 130 MB) and its pinned package source, both checked by SHA-256;
//       on a Mac also Intel Open Image Denoise 2.5.1 with Metal (about 51 MB, checked by SHA-256).
//  Nothing goes in system folders and no admin rights are used.
import { spawn, spawnSync } from 'node:child_process';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const COMMIT = 'dec5773b290b42b55f097c703e7cc4fdd0b55b7e';
const REPO = 'https://github.com/anomalyco/bloodshot';
const SK = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const OIDN = '2.5.1';
const NEED_MB = 1200;
const say = (s) => console.log(s);
const ok = (cmd, args) => { const r = spawnSync(cmd, args, { encoding: 'utf8' }); return r.status === 0 ? (r.stdout || '').trim() || 'yes' : ''; };
const repoOf = (home) => path.join(home, 'bloodshot');
const oidnOf = (home) => path.join(home, 'bloodshot-oidn');

export function supported() {
  const blender = 'use Blender for now (engine "blender")';
  if (process.platform === 'win32') return { ok: false, why: `Bloodshot on Windows is still experimental: ${blender}.` };
  if (process.platform === 'darwin') {
    const arm = process.arch === 'arm64' || ok('sysctl', ['-n', 'hw.optional.arm64']) === '1';
    if (!arm) return { ok: false, why: `Bloodshot needs an Apple Silicon Mac (M1 or newer): ${blender}.` };
    if (process.arch !== 'arm64') return { ok: false, why: `This Node runs under Rosetta. Install the Apple Silicon version of Node, or ${blender}.` };
    const v = ok('sw_vers', ['-productVersion']);
    if (parseInt(v, 10) < 15) return { ok: false, why: `Bloodshot needs macOS 15 or newer (this is ${v}): update macOS or ${blender}.` };
    if (!ok('xcode-select', ['-p']) || !ok('xcrun', ['--find', 'clang'])) return { ok: false, why: `Bloodshot needs Apple's free Command Line Tools: run  xcode-select --install  , click Install, then try again, or ${blender}.` };
    return { ok: true, why: '' };
  }
  if (process.platform === 'linux') {
    if (process.arch !== 'x64') return { ok: false, why: `Bloodshot on Linux needs an x86_64 computer: ${blender}.` };
    return { ok: true, why: '' };
  }
  return { ok: false, why: `Bloodshot does not run on ${process.platform}: ${blender}.` };
}

function compiler(repo) {
  const dir = path.join(repo, '.toolchain');
  if (!fs.existsSync(dir)) return null;
  const d = fs.readdirSync(dir).find((n) => /^blood-/.test(n) && fs.existsSync(path.join(dir, n, 'bin', 'blood')) && fs.existsSync(path.join(dir, n, '.sha256')));
  return d ? path.join(dir, d, 'bin', 'blood') : null;
}
const oidnLib = (home) => path.join(oidnOf(home), `oidn-${OIDN}`, 'lib', 'libOpenImageDenoise.dylib');
const stamp = (repo) => path.join(repo, '.h3d-commit');

export function find(home) {
  const r = repoOf(home);
  const good = fs.existsSync(path.join(r, 'scripts', 'bloodshot')) && fs.existsSync(stamp(r)) && fs.readFileSync(stamp(r), 'utf8').trim() === COMMIT
    && compiler(r) && fs.existsSync(path.join(r, 'pkg', 'ui')) && (process.platform !== 'darwin' || fs.existsSync(oidnLib(home)));
  return good ? r : null;
}

function run(cmd, args, { cwd, env, log = say, file } = {}) {
  return new Promise((res, rej) => {
    const c = spawn(cmd, args, { cwd, env: { ...process.env, ...env }, stdio: ['ignore', 'pipe', 'pipe'] });
    const tail = []; let all = '';
    const eat = (d) => { all += d; const l = String(d).split(/\r?\n/).filter(Boolean); tail.push(...l); tail.splice(0, Math.max(0, tail.length - 30)); if (log) l.forEach((x) => log('  ' + x.slice(0, 300))); };
    c.stdout.on('data', eat); c.stderr.on('data', eat);
    c.on('error', (e) => rej(new Error(`${cmd} did not start: ${e.message}`)));
    c.on('close', (code, sig) => { if (file) fs.writeFileSync(file, all); if (code === 0) res(all); else rej(new Error(`${path.basename(cmd)} ${args.slice(0, 3).join(' ')} stopped (${sig || code})${log ? ", see the lines above" : ":\n" + tail.join("\n")}`)); });
  });
}
const envFor = (home) => ({ BLOODSHOT_OIDN_PREFIX: oidnOf(home), ...(fs.existsSync(oidnLib(home)) ? { BLOODSHOT_OIDN_LIB: oidnLib(home) } : {}) });

export async function setup(home, { log = say } = {}) {
  const s = supported(); if (!s.ok) throw new Error(s.why);
  if (find(home)) { log('Bloodshot is already installed.'); return repoOf(home); }
  fs.mkdirSync(home, { recursive: true });
  const repo = repoOf(home);
  try {
    const st = fs.statfsSync(home); const free = Math.round(st.bavail * st.bsize / 1e6);
    if (free < NEED_MB) throw new Error(`Bloodshot needs about ${NEED_MB} MB free while installing, this disk has ${free} MB. Free some space and run setup again.`);
  } catch (e) { if (/needs about/.test(e.message)) throw e; }
  const have = fs.existsSync(stamp(repo)) ? fs.readFileSync(stamp(repo), 'utf8').trim() : '';
  if (have !== COMMIT) {
    if (fs.existsSync(repo)) {
      const old = `${repo}.old-${Date.now()}`; fs.renameSync(repo, old); log(`An unfinished or different copy was moved to ${old}`);
    }
    const tmp = path.join(home, '.bloodshot-download'); fs.rmSync(tmp, { recursive: true, force: true }); fs.mkdirSync(tmp);
    log('Downloading Bloodshot (about 15 MB)...');
    // On a Mac without the Command Line Tools "git" is only a stub, supported() has already ruled that out.
    let got = false;
    if (ok('git', ['--version'])) {
      try {
        await run('git', ['init', '-q'], { cwd: tmp, log: null });
        await run('git', ['fetch', '-q', '--depth', '1', REPO + '.git', COMMIT], { cwd: tmp, log: null, env: { GIT_TERMINAL_PROMPT: '0' } });
        await run('git', ['-c', 'advice.detachedHead=false', 'checkout', '-q', '--detach', 'FETCH_HEAD'], { cwd: tmp, log: null });
        got = ok('git', ['-C', tmp, 'rev-parse', 'HEAD']) === COMMIT;
      } catch (e) { log('  git could not fetch it, trying the archive: ' + e.message.split('\n').pop()); }
    }
    if (!got) {
      fs.rmSync(tmp, { recursive: true, force: true }); fs.mkdirSync(tmp);
      const r = await fetch(`${REPO}/archive/${COMMIT}.tar.gz`).catch((e) => { throw new Error('No connection to GitHub: ' + e.message); });
      if (!r.ok) throw new Error(`GitHub answered ${r.status} for Bloodshot. Try again later.`);
      const tar = path.join(home, '.bloodshot.tar.gz'); fs.writeFileSync(tar, Buffer.from(await r.arrayBuffer()));
      await run('tar', ['-xzf', tar, '-C', tmp, '--strip-components', '1'], { log: null }); fs.rmSync(tar);
    }
    if (!fs.existsSync(path.join(tmp, 'scripts', 'bloodshot'))) throw new Error('The Bloodshot download is incomplete. Run setup again.');
    fs.renameSync(tmp, repo); fs.writeFileSync(stamp(repo), COMMIT + '\n');
  }
  // A setup that was stopped by force can leave its lock folders: they belong to our own copy, and only one h3d setup runs at a time.
  const locks = [oidnOf(home), path.join(repo, '.toolchain')].filter((d) => fs.existsSync(d)).flatMap((d) => fs.readdirSync(d).filter((n) => n.startsWith('.install-')).map((n) => path.join(d, n)));
  for (const l of locks) if (Date.now() - fs.statSync(l).mtimeMs > 20 * 60e3) fs.rmSync(l, { recursive: true, force: true });
    else throw new Error(`Another Bloodshot setup seems to be running. If not, delete ${l} and run setup again.`);
  log('Installing the Blood compiler and the denoiser (about 200 MB)...');
  await run('bash', ['scripts/bloodshot', 'setup'], { cwd: repo, env: envFor(home), log });
  if (!find(home)) throw new Error('Bloodshot setup finished but parts are missing. Delete ' + repo + ' and run setup again.');
  log('Bloodshot is ready: ' + repo);
  return repo;
}

// Copies the film into the checkout and compiles it. Returns the path of the program. Nothing happens when it is up to date.
export async function build(home, filmPath, name, { log = say } = {}) {
  const repo = find(home); if (!repo) throw new Error('Bloodshot is not installed. Run setup first.');
  let src = fs.readFileSync(filmPath, 'utf8');
  const same = src.match(/^\/\/@same-as (\w+)/m);   // a scene that shares the program of another one
  if (same) { filmPath = path.join(path.dirname(filmPath), same[1] + '.blood'); name = same[1]; src = fs.readFileSync(filmPath, 'utf8'); }
  if (!/^namespace\s+[\w.]+/m.test(src)) throw new Error(`${filmPath} has no "namespace" line.`);
  name = 'h3d_' + String(name || path.basename(filmPath, '.blood')).replace(/\W/g, '_');
  // The checker allows one film per namespace, so each copy gets its own.
  const text = src.replace(/^namespace\s+[\w.]+/m, `namespace bloodshot.${name}`);
  const dst = path.join(repo, 'src', 'examples', 'studies', name + '.blood'), bin = path.join(repo, 'target', name);
  fs.mkdirSync(path.dirname(dst), { recursive: true }); fs.mkdirSync(path.join(repo, 'target'), { recursive: true });
  if (!fs.existsSync(dst) || fs.readFileSync(dst, 'utf8') !== text) fs.writeFileSync(dst, text);
  if (fs.existsSync(bin) && fs.statSync(bin).mtimeMs >= fs.statSync(dst).mtimeMs) return bin;
  log(`Compiling ${path.basename(filmPath)} (the first time takes a minute or more)...`);
  await run('bash', ['scripts/bloodshot', 'build', name], { cwd: repo, env: envFor(home), log });
  return bin;
}

// job = the same job.json as the Blender scenes. Frames already in job.out are skipped, so a stopped render resumes.
export async function render(home, job, { log = say, env = {} } = {}) {
  const repo = find(home); if (!repo) throw new Error('Bloodshot is not installed. Run setup first.');
  const scene = job.shot.scene, skill = job.skill || SK;
  const pick = (...c) => c.find((p) => p && fs.existsSync(p));
  const film = job.film || pick(path.join(job.project, 'bloodshot', scene + '.blood'), path.join(skill, 'bloodshot', scene + '.blood'));
  if (!film) throw new Error(`There is no Bloodshot version of the scene "${scene}". Render this shot with Blender, or write bloodshot/${scene}.blood (see reference/BLOODSHOT.md).`);
  const prep = pick(path.join(job.project, 'bloodshot', scene + '_prepare.py'), path.join(skill, 'scripts', 'py', 'bs_prepare.py'));
  const bin = await build(home, film, scene, { log });
  fs.mkdirSync(job.out, { recursive: true });
  const out = (f) => path.join(job.out, String(f).padStart(4, '0') + '.jpg');
  const todo = job.frames.map(Number).filter((f) => !(fs.existsSync(out(f)) && fs.statSync(out(f)).size > 0));
  if (!todo.length) { log('All pictures are already there.'); return 0; }
  const freeMB = () => { try { const st = fs.statfsSync(os.tmpdir()); return Math.round(st.bavail * st.bsize / 1e6); } catch { return 1e6; } };
  if (freeMB() < 300) throw new Error(`The disk is almost full (${freeMB()} MB free). Free at least 1 GB and run the same command again.`);
  const work = fs.mkdtempSync(path.join(os.tmpdir(), 'h3d-bs-')), py = job.python || 'python3';
  const jf = path.join(work, 'job.json'), take = path.join(work, 'take.bin'), pics = path.join(work, 'pics');
  const clean = () => fs.rmSync(work, { recursive: true, force: true }); process.once('exit', clean);
  // Frames per go. The hand and the growing land bring a new mesh and new skin for every frame, so fewer of them fit in memory.
  const film24 = (f) => (f / job.fps + (Number(job.shot._t0) || 0)) * 24;
  const size = (f) => Math.max(1, Number(job.batch) || (scene === 'hand' ? (film24(f) < 55 ? 12 : film24(f) < 93 ? 6 : 4) : scene === 'eye' ? 8 : 24) / (freeMB() < 1500 ? 3 : 1) | 0);
  const t0 = Date.now(); let n = 0;
  try {
    for (let i = 0; i < todo.length;) {
      let k = 1; while (i + k < todo.length && k < size(todo[i + k])) k++;
      const fr = todo.slice(i, i + k), t = Date.now(); i += k;
      fs.rmSync(pics, { recursive: true, force: true }); fs.mkdirSync(pics);
      fs.writeFileSync(jf, JSON.stringify({ ...job, skill, frames: fr, cache: path.join(work, 'cache') }));
      await run(py, ['-B', prep, 'prepare', jf, take], { log, env });
      await run(bin, ['--size', `${job.w}x${job.h}`, '--scale', '1', '--stills', pics, '--at', fr.map((f) => 'f' + f).join(','), '--json'],
        { cwd: repo, log: null, env: { ...env, ...envFor(home), H3D_TAKE: take, H3D_FPS: String(job.fps), H3D_MS: String(Math.round(job.dur * 1000)), BLOODSHOT_SPP: String(job.spp), ...(process.platform === 'darwin' ? { BLOODSHOT_DENOISE: 'oidn' } : {}) } });
      await run(py, ['-B', prep, 'pictures', jf, pics], { log, env });
      const miss = fr.filter((f) => !fs.existsSync(out(f)));
      if (miss.length) throw new Error('Bloodshot finished but these frames are missing: ' + miss.join(', '));
      n += fr.length; log(`FRAMES ${fr[0]}-${fr[fr.length - 1]}  ${n}/${todo.length}  ${((Date.now() - t) / 1000 / fr.length).toFixed(1)} s each`);
    }
  } finally { clean(); process.removeListener('exit', clean); }
  return (Date.now() - t0) / 1000;
}

if (process.argv[1] && fs.realpathSync(process.argv[1]) === fs.realpathSync(fileURLToPath(import.meta.url))) {
  const [cmd, a, b] = process.argv.slice(2);
  const home = process.env.H3D_HOME || path.join(os.homedir(), '.hyperreal-3d');
  try {
    if (cmd === 'check') say(JSON.stringify({ ...supported(), installed: find(home) }));
    else if (cmd === 'setup') await setup(home);
    else if (cmd === 'build' && a) say(await build(home, path.resolve(a), b));
    else if (cmd === 'render' && a) { const j = JSON.parse(fs.readFileSync(a, 'utf8')); await render(j.home || home, j); }
    else { say('node bloodshot.mjs check | setup | build <film.blood> [name] | render <job.json>'); process.exitCode = 2; }
  } catch (e) { console.error('ERROR ' + e.message); process.exitCode = 1; }
}
