# Vendored Hyperreal 3D runtime

This folder is a trimmed copy of the **Hyperreal 3D** skill runtime, vendored so a
cloud notebook (Colab / Kaggle) can render `car-test` without installing the skill
on the host.

- Copied: 2026-12-30 from the local `hyperreal-3d` install.
- Upstream: Hyperreal 3D / Bloodshot by Final Phase — https://github.com/anomalyco/bloodshot
- Code licence: MIT (see `LICENSE`; copyright (c) 2026 Final Phase). Credit lines are in `CREDITS.md`.
- Included: `scripts/h3d.mjs`, `scripts/bloodshot.mjs`, `scripts/py/*.py`,
  `scenes/common.py`, `templates/*.json`, `LICENSE`, `CREDITS.md`.
- Not included: `kit/` models and textures, built-in scenes, reference docs.
  `car-test` only needs this CLI, the common scene toolkit, and its own `scenes/car.py`.
- `h3d.mjs setup` still downloads the skill's own default assets (two photo textures
  and the depth model) into `H3D_HOME/assets`; they are not used by `scenes/car.py`,
  but `setup` checks for them before it reports "All set".

To update: copy the same files again from a newer Hyperreal 3D install and keep
this note with the date and source.
