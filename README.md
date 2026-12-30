# Night Run — 1970 Chevy Nova SS

A single 10-second, 24 fps, 1920×1080 Hyperreal 3D film: a low tracking camera swings around a
low-poly 1970 Chevy Nova SS on a wet, sodium-lit night highway. Built as a
[Hyperreal 3D](https://github.com/anomalyco/bloodshot) project for Blender Cycles, with a
resumable Colab / Kaggle GPU render path.

**Built and verified on a CPU-only PC.** `scenes/car.py` loads `models/car.glb`, builds the whole
environment and keys every animated value for all 240 frames with zero Python errors in
`blender -b`. No `make draft` or `make final` was run locally; use the cloud notebook below (or any
NVIDIA machine) to render the film.

| | |
|---|---|
| Title | Night Run — 1970 Nova SS |
| Shot | `car` — one continuous 10.0 s tracking move (240 frames) |
| Format | 1920×1080 project, 24 fps, H.264 MP4 + AAC stereo (cloud final default 1600×900 / 32 spp) |
| Engine | Blender 4.5 LTS / Cycles (verified on Blender 5.3.1), `blur=0.5` final |
| Camera | 38–48 mm, f/2.8, low offset curve (0.58–0.96 m), focus distance keyed every frame |
| Car | Andrup23's free 1970 Chevrolet Nova SS, re-shaded with 9 materials from its texture atlas |
| Sound | Generated wind bed + soft score (`sound.py`), nothing to license |
| Repo | https://github.com/bruhgmv/car-test (private; owner can change visibility) |

## What happens in the shot

- **0.0–2.9 s — front three-quarter.** Camera waits 9.4 m ahead-right at 0.58 m as the car wakes
  up; warm-white headlights and their emission discs point at the lens. The car accelerates from
  rest over ~2.8 s, and the camera rises and swings out toward its right flank.
- **2.9–6.4 s — side profile.** Offset grows to ~10.6 m beside the car at 0.74–0.78 m height, 38 mm.
  Spinning wheels and hubcaps, clearcoat paint catching each sodium lamp, wet asphalt streaking
  past with puddles and reflections. Guardrail, tufts and pines sit on the outside of the move.
- **6.4–10.0 s — rear three-quarter.** Camera crosses behind the car, lens eases 38→44→48 mm, and
  the red tail panel, plate and red road spill recede into blue-grey haze. 0.6 s fade-out at the end.

Everything is a pure function of time `t`: any frame can be rendered alone or out of order, so the
render is fully resumable.

## Cloud render (recommended)

The `cloud/` folder contains a ready-to-run notebook, a Linux GPU script, and a 174 KB vendored
copy of the Hyperreal 3D runtime (MIT) so the host needs no skill install.

### Option A — Colab or Kaggle notebook

1. Open **`cloud/render_car_cloud.ipynb`**:
   - **Colab:** upload the `.ipynb` (File → Upload notebook) or open
     `https://colab.research.google.com/github/bruhgmv/car-test/blob/main/cloud/render_car_cloud.ipynb`
     after granting access. Set *Runtime → Change runtime type → T4 GPU* (L4/A100 also fine).
   - **Kaggle:** *File → Import Notebook → GitHub* (or upload the `.ipynb`), then *Settings →
     Accelerator → GPU (T4 x2 or P100)* and turn **Internet on**.
2. **Private repo token:** add a secret named `GITHUB_TOKEN` (a GitHub token that can read this
   repo) in Colab's key sidebar or Kaggle *Add-ons → Secrets*. The notebook sends it only as a
   one-shot `git fetch` header; it is not written to `.git/config`. If the repo is made public, the
   token step can be skipped.
3. **Run all cells.** The notebook:
   - clones/fetches the repo,
   - on Colab mounts Google Drive and symlinks `shots/` and `out/` to `MyDrive/car-test-render/`
     (Kaggle keeps everything in `/kaggle/working/car-test/`),
   - installs `numpy`, `pillow`, `opencv-python-headless`, `onnxruntime`; supplies `ffmpeg` and
     Node 18+ if missing,
   - downloads and extracts **Blender 4.5.18 LTS** for Linux x64 into scratch space,
   - runs `node cloud/hyperreal-3d/scripts/h3d.mjs setup --engine blender`,
   - runs a quick **still test** first: `node cloud/hyperreal-3d/scripts/h3d.mjs still <project> car 0.5,5,9.5 --w 960 --spp 24` → `checks/still_car.jpg`,
   - runs `node cloud/hyperreal-3d/scripts/h3d.mjs make <project> final --w 1600 --spp 32`,
   - copies `final_sheet.jpg` next to the video on Drive (Colab) and prints the output paths.

Look at `checks/still_car.jpg` (three frames: 0.5 s, 5 s, 9.5 s) before the final cell starts; it does
not touch `shots/`. The cloud default final is **1600 wide at 32 spp** (cheaper, resumable). For full HD
set `WIDTH = 1920` and `SPP = 48` in the first cell. The render is resumable: if Colab disconnects,
reopen the notebook, re-run the cells, and frames already on Drive are skipped. `make final` ends with
`sound.py`, `finish.py` and `check.py`, producing:

- `out/final.mp4` — 1600×900 at the cloud default (1920×1080 with `WIDTH=1920`), 24 fps, 10 s, H.264 + AAC
- `out/sound.wav` — generated soundtrack
- `checks/final_sheet.jpg` — 24-frame contact sheet to inspect by eye
- `checks/final.json` — measured checks (length, dark frames, frozen frames, loudness)

On Colab the deliverables are in `MyDrive/car-test-render/out/final.mp4` and
`MyDrive/car-test-render/final_sheet.jpg`. On Kaggle use the Output panel or
`/kaggle/working/car-test/out/final.mp4`.

Quality knobs are at the top of the first cell: `SPP` (32 default; 16 faster, 48 cleaner) and
`WIDTH` (1600 default; 1920 for full HD, 1280 for a fast check). The still test uses `STILL_*`
constants there too. Changing `SPP`/`WIDTH` invalidates existing frames for this shot, so only
change before a fresh run.

### Option B — any Linux NVIDIA GPU machine

From a checkout of this repo:

```bash
bash cloud/render_linux_gpu.sh                    # 1600 wide, 32 spp
STILL=1 bash cloud/render_linux_gpu.sh            # still test (0.5,5,9.5) then final
WIDTH=1920 SPP=48 bash cloud/render_linux_gpu.sh  # full HD, cleaner
```

It needs `python3` (3.10–3.12), `curl`, `git`; everything else (packages, ffmpeg fallback, Node 22,
Blender 4.5.18) is installed into `~/.cache/car-test-cloud` on first run. Outputs land in
`out/final.mp4`, `checks/final_sheet.jpg` and (with `STILL=1`) `checks/still_car.jpg`.

## Local use (on a GPU machine with the skill installed)

The same project works with a normal Hyperreal 3D install (Blender 4.5+ or 5.x, Node 18+). From
`car-test/`:

```powershell
$H = "C:\Users\ven\.config\opencode\skills\hyperreal-3d\scripts\h3d.mjs"
node $H setup --engine blender
node $H still . car 0.5,3,6,9              # 4 test stills -> checks/still_car.jpg
node $H make  . draft                      # 640-wide every-4th-frame draft
node $H make  . final --w 1920             # full 240-frame final (48 spp)
```

(`still` and `draft` are the fast look loop; `final --w 1920` is the deliverable.)

## Tweaking

`scenes/car.py` reads three optional per-shot `params` from `film.json` (shown with defaults):

```json
"shots": [
  {"id": "car", "scene": "car", "dur": 10, "sound": "wind",
   "params": {"paint": [0.23, 0.014, 0.020], "lamp_w": 2400, "fog": 0.0024}}
]
```

- `paint` — linear RGB body paint (deep candy red default; try `[0.02, 0.05, 0.14]` for midnight blue).
- `lamp_w` — sodium streetlamp point-light power in watts.
- `fog` — world volume-scatter density (distance haze and lamp halos).

Other easy edits inside `scenes/car.py`: camera/lens keys in `CAMC`, target keys in `TGTC`, car
speed `V0`, lamp positions `LAMPS`, headlight/taillight emission strengths, paint metallic/coat
values. A changed scene file is detected by its hash and clears the shot's old frames
automatically. Sound lives in `film.json` (`"sound": {"score", "score_level", "effects", "own"}`);
drop a licensed track as `music.mp3` and set `"own": "music.mp3"` to replace the generated score.

## Project layout

```
car-test/
├─ film.json                  project manifest (1 shot, 24 fps, 1920×1080, look, sound)
├─ BRIEF.md                   director's brief: requirements, shot table, realism notes, choices
├─ CREDITS.txt                attribution lines for the video description
├─ README.md
├─ .gitignore                 ignores shots/, out/, checks/ and caches
├─ models/car.glb             1970 Chevy Nova SS by Andrup23 (CGTrader, free Royalty Free)
├─ tex/                       Poly Haven CC0 2K asphalt_02 + asphalt_04 maps
├─ scenes/car.py              the whole scene: road, wet asphalt, car materials, lights, motion
└─ cloud/
   ├─ render_car_cloud.ipynb  Colab / Kaggle auto-detecting render notebook
   ├─ render_linux_gpu.sh     plain Linux GPU shell version
   └─ hyperreal-3d/           vendored MIT runtime (h3d CLI, scripts/py, scenes/common.py, templates)
```

## How the scene is built

- **Car from `models/car.glb`:** imported at build time, parented to `CAR_ROOT`; the four wheel
  objects are reparented directly to the root so they spin independently while the `CHASSIS` empty
  carries bounce/pitch/roll. Each mesh's polygons are re-assigned by UV-atlas region to nine
  materials: candy paint with clearcoat + metallic flake, dark tinted glass, chrome, dark steel
  rims, wet rubber, dark underside, front fascia with two UV-disc emissive headlights, rear fascia
  with red-masked emissive taillights, and the baked licence plate. Custom normals are rebuilt
  smooth-by-angle (35°).
- **Road and world:** a 697×53 grid spanning y = −296…+52 m with 3.6 cm crown, cm-level wave and
  6.4 m half-width. Wet asphalt blends the two Poly Haven albedos, drives roughness from the photo
  roughness map and a puddle/rut/streak wet mask, puts a thin water coat on wet areas and fades
  the displacement bump inside puddles. Verge grids, 520 instanced grass tufts, ~450 instanced
  pines, left guardrail ribbon + posts, amber centre studs, and 14 streetlamps with warm point
  lights follow the ground functions.
- **Light:** world gradient (warm horizon to cold zenith) + volume scatter haze; a faint cool
  `sky_rim` sun (0.07 W/m²); warm sodium point lights (2400 W) at each lamp arm plus emissive lamp
  lenses (90); two 1500 W warm-white headlight spots and two 16 W red tail points as children of
  `CAR_ROOT`. Final glow comes from `finish.py` (`glow 1.2`, `contrast 0.2`, `warm 0.35`, `grain 1`,
  fade-out 0.6).
- **Motion:** piecewise smooth speed curve → travel `s(t)`; 209.4 m over 10 s; wheels rotate
  `s(t)/0.3895` rad about X; subtle weave ≤5 cm after 0.4 s; chassis bob/pitch/roll from summed
  sines; all keyed together with the camera and the `focus_distance` on every frame (plus one
  padding frame each side).

## Verification performed locally

The brief forbids running the film on this CPU-only PC, so only non-render checks were done:

1. **Load-only Blender run** — `blender -b --factory-startup --python-exit-code 1 -P scenes/car.py -- job.json`
   with `frames: []` and job output in a temp folder. Exit code 0; logs show
   `car loaded 9 parts, wheels ['WheelLB', 'WheelLF', 'WheelRB', 'WheelRF']`,
   `device CPU (slow)`, `scene ready: road 697 x 53 | lamps 14 | travel 209.4 m`. No Python errors.
2. **All-frame animation probe** — the same scene with `each(t, f)` called for frames −1…241
   (243 frames, no rendering). Verified hierarchy, wheel world positions, wheel spin angles,
   camera/lens and focus distance samples at 0, 2.5, 5, 6.4, 8 and 10 s; no errors.
3. **Notebook + script syntax** — all six notebook code cells parse with Python 3.12; notebook JSON
   valid. The shell script was reviewed line by line (no bash on the build PC).
4. **Not verified locally:** the actual Cycles look, GPU render time and cloud notebook execution
   (all need an NVIDIA GPU / Linux host). Open `checks/final_sheet.jpg` after the first render and
   judge with your eyes; tune `lamp_w`, `fog` or `exposure` if needed.

## Credits and licences

- **Car model:** "MUSCLE CAR model FREE – 1970 Chevrolet Nova SS (Variation)" by **Andrup23** on
  CGTrader — free Royalty Free licence; source page:
  https://www.cgtrader.com/free-3d-models/car/car/muscle-car-model-free. Re-textured/re-lit here.
- **Photo textures:** Poly Haven (CC0) — `asphalt_02`, `asphalt_04`; https://polyhaven.com.
- **Runtime:** Hyperreal 3D / Bloodshot by Final Phase, MIT licence; vendored copy keeps `LICENSE`
  and `CREDITS.md` in `cloud/hyperreal-3d/`.
- **Blender:** GPL; films made with it belong to their maker.
- Full description-ready lines are in [`CREDITS.txt`](CREDITS.txt).
