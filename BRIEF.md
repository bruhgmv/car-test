# BRIEF — Night Run · 1970 Chevy Nova SS

## 1. Operator's words (the request, every concrete item kept)

- Build `car-test`: a git/GitHub-ready `hyperreal-3d` project (Blender engine) for a 10 s, 24 fps,
  1920×1080 single-shot film of a low-poly 1970 Chevy Nova muscle car on a moody, wet, Fern-style
  night highway, renderable on Kaggle/Colab NVIDIA GPUs.
- `BRIEF.md` and `film.json`: `fps: 24`, `size: [1920, 1080]`, `engine: "blender"`, one shot
  `{"id": "car", "scene": "car", "dur": 10}`; title, look and sound set.
- Use the attached car model (`car.glb`, Andrup23's free "1970 Chevrolet Nova SS" CGTrader model)
  as `models/car.glb`; credit it in `CREDITS.txt` together with Poly Haven CC0 textures and the
  hyperreal-3d skill.
- Download free CC0 asphalt/road textures into `car-test/tex/` with
  `node h3d.mjs texture car-test <polyhaven_name>`.
- Look: smooth shading; metallic clearcoat car paint; dark tinted glass; bright warm-white emissive
  headlights with subtle glare; glowing red taillights; wet dark asphalt with puddle/roughness
  variation; painted road lines; guardrails, trees and streetlamps placed with `scatter()`;
  distance haze; car driving forward with spinning wheels and subtle suspension motion; low
  tracking camera with ease-in/ease-out, 35–50 mm lens, `blur=0.5` via `setup()`, and
  `focus_distance` keyed on the car every frame.
- `.gitignore` ignores `shots/`, `out/`, `checks/`.
- Provide a cloud render path (Colab/Kaggle notebook/script + README) and push the repo to GitHub.
- Do **not** run `make draft` or `make final` on this PC (CPU-only); only verify that
  `scenes/car.py` loads `models/car.glb` cleanly in `blender -b` without Python errors.

## 2. The film in one sentence

One unbroken low tracking move swings around a deep-red 1970 Nova SS as it accelerates down a
rain-slick night highway, starting on its headlights, sliding along its flank, and settling
behind its red taillights as they shrink into sodium-lit haze.

## 3. Must be there (checkable on the finished video)

- [ ] Exactly 10.0 s, 240 frames, 24 fps, 1920×1080, one shot, no cuts, no fades between shots.
- [ ] The Nova is the supplied low-poly model, smooth-shaded, with clearcoat metallic paint, dark
      tinted glass, chrome bumpers/trim/hubcaps, and wheels visibly turning.
- [ ] Headlights are bright warm-white discs with visible glare and throw light onto the road ahead.
- [ ] Taillights glow red and spill a little red light behind the car.
- [ ] Road is dark, wet asphalt with reading puddles/roughness patches and reflections of the lamps.
- [ ] Double-yellow centre line, white edge lines, amber reflector studs are present and follow
      the road crown.
- [ ] Guardrail with posts on the left, pines and grass tufts on both sides, 14 staggered sodium
      streetlamps with visible warm halos receding into haze.
- [ ] The car moves forward (about 209 m in the 10 s), wheels spin at rolling speed, body has a
      subtle suspension bob/pitch/roll, lane weave is barely perceptible.
- [ ] Camera height stays low (0.58–0.96 m above the lane), moves on an eased arc from front
      three-quarter to side to rear three-quarter, lens stays within 38–48 mm, focus follows the car
      every frame, final uses 0.5 motion blur.
- [ ] Audio exists and passes the loudness check: wind/atmosphere bed + soft generated score.
- [ ] Cloud path works without installing the skill on the host: Colab/Kaggle notebook, Linux GPU
      script, vendored runtime, README; GitHub repo pushed and clean of render outputs.

## 4. Must not

- No cuts, no second shot, no vertical crop, no resolution below 1920×1080 in the final.
- No replacement or re-modelling of the supplied Nova; no daylight, no dry bright road, no clean
  showroom floor.
- No uncredited asset, no paid/licensed music baked into the repo.
- No `shots/`, `out/` or `checks/` in git history.
- No full render attempt on the local CPU-only PC.

## 5. Shot

| Seconds | What we see | How the camera moves | How it continues | Scene | Light / time | Sound |
|---|---|---|---|---|---|---|
| 0.0–2.9 | Nova from low front three-quarter, headlights burning toward camera, stationary at first then pulling away; double-yellow line points at the grille. | Camera starts ~9.4 m ahead-right of the car at 0.58 m, 40 mm; drifts right/back and rises to 0.90 m as the car wakes up (ease-in). | Same shot: the camera keeps orbiting toward the car's right flank while both move downhill; no cut. | `car` (`scenes/car.py`) | Night, no sun; sodium lamps + 2×1500 W warm-white headlight spots + cool world rim; light fog. | Wind bed + soft score (0.8) from frame 0 |
| 2.9–6.4 | Right three-quarter to full side profile; spinning wheels/hubcaps; wet road streaks with reflections; guardrail and trees smear past behind the car. | Offset widens to ~10.6 m beside the car, camera ~0.74–0.78 m high, 38 mm; focus distance stays locked on the body. | Same shot: camera crosses from ahead of the car's centre line to alongside and then behind. | `car` | Same night; each passed lamp throws a warm pool across the paint and puddles. | Wind + score; subtle speed feel from picture |
| 6.4–10.0 | Rear three-quarter; glowing red tail panel and plate, red light on wet road, car shrinking slightly into haze as camera settles behind. | Camera drifts to ~9.6–10.6 m behind the car, rises to 0.96 m, lens eases 38→44→48 mm; focus follows. | Ends the film; 0.6 s fade-out in `finish.py`; no next shot. | `car` | Red taillight points + emission, warm sodium receding into blue-grey fog. | Wind + score to the last frame |

## 6. What makes it real (per shot)

- **True scale:** 1 unit = 1 m. Nova is 6.25 m long, 2.38 m wide, 1.78 m high on a 3.68 m wheelbase;
  tyres are 0.779 m diameter, axle height 0.391 m. Lanes are 3.55 m wide; lamps stand 9.95 m tall with
  2.75 m arms; guardrail sits at x = −5.8 m; pines are 5–17 m tall. Camera height 0.58–0.96 m reads
  like a low car-to-car / gimbal rig, not a drone.
- **Light:** It is night. The only sun is a 0.07 W/m² cool rim for silhouettes; warm sodium point
  lights (2400 W, 2500–3000 K range) sit every 38–46 m staggered left/right; headlight spots and
  emissive lens discs carry the front; red points/emission carry the rear. World gradient runs
  warm at the horizon to cold blue overhead; homogeneous volume scatter (density 0.0024,
  anisotropy 0.42) gives lamp halos and distance haze.
- **Imperfections:** wet asphalt mixes two Poly Haven asphalts at 7.5 m and 2.3 m scales; low-frequency
  noise makes long puddles, wheel-track wet streaks and darker wet albedo; roughness drops from
  ~0.3–0.8 dry to 0.035 in water with a 0.03 coat; bump fades inside puddles. Paint carries fine
  metallic flake and a slow wear mask; chrome roughness varies 0.045–0.14; tyres get micro-bump.
  Trees are randomly scaled/tilted; road has a 3.6 cm crown and centimetre-level undulation.
- **Close to the lens:** in the side phase the camera passes 0.5–0.7 m above the outer verge, outside
  the white line; grass tufts, lamp poles and the guardrail can cross the foreground while the car
  stays sharp at 8.9–10.4 m. In the opening, the wet crown and yellow line lead straight to the grille.
- **Camera truth:** one continuous monotone curve through seven offset keys relative to the car;
  no hidden cuts. Focus distance is keyed every frame to the same target the camera looks at, so the
  car never drifts out of focus.

## 7. Choices I made (not specified)

- **Paint:** deep candy red (linear RGB 0.23, 0.014, 0.020) with metallic flake and clearcoat —
  reads well under sodium light and against green pines. Override with shot params `paint`.
- **Lane/direction:** right-hand lane, car centre at x = +1.8 m, travelling toward −Y.
- **Speed:** 24.5 m/s target (88 km/h) reached with a ~2.8 s ease-in and a ±4.5% breathing variation;
  209.4 m travelled. Camera offsets are relative to the car, so the world streams past naturally.
- **Camera design:** 0.0 s front 3/4 → 5.0–6.4 s right side → 10.0 s rear 3/4; lens 40 → 38 → 48 mm
  (inside the 35–50 mm brief); f/2.8, 7 aperture blades; `blur=0.5` final.
- **Lamps:** 14 sodium lamps, 7 per side, staggered at 34, 20, −12, −26, −58, −72, −104, −118, −150,
  −164, −196, −210, −242, −256 m, so every phase of the move has a near lamp and a receding row.
- **Textures:** Poly Haven `asphalt_02` (base colour, roughness, displacement) and `asphalt_04`
  (blended large-scale colour variation), both CC0, downloaded as 2K JPGs through the CLI.
- **Sound:** the scene declares `"sound": "wind"`; `sound.py` adds a stereo wind bed and a soft
  generated score at 0.8. No engine synthesis — add `"own": "music.mp3"` to `film.json` `sound`
  if a real track is wanted.
- **Look:** final `contrast 0.2`, `warm 0.35`, `glow 1.2`, `grain 1`, `fade_out 0.6`.
- **Runtime/cloud:** vendor the MIT Hyperreal 3D CLI under `cloud/hyperreal-3d/`; notebook targets
  Blender 4.5.18 LTS Linux x64 on Colab/Kaggle, persists frames on Drive (Colab), and resumes.
  Local build was verified on Blender 5.3.1 (Windows, CPU-only) without rendering.
- **Repository:** private GitHub repo `bruhgmv/car-test` by default (the car model is free to use
  with attribution but should not be redistributed as a standalone asset). Visibility can be
  changed by the owner.
- **Status:** the 1080p film has not been rendered on this PC (per the brief); the cloud notebook or
  any NVIDIA machine is the render step.
