# Lost Bots — Design Plan (Phase 1 to Phase 3)

A 3D spherical *Lemmings*-style puzzle game built on a lean cubed-sphere voxel engine seeded from `aether-worlds` (`bedba29`). Each planet is a self-contained timed level: bots deploy from a Drop Pod and march deterministically across the globe until you guide enough survivors to a hidden Spaceship before the planetary countdown expires.

---

## Architecture & Engine Subset

- **`src/voxel/`**: Cubed-sphere planet (`FACE_N = 64`, `PLANET_R = 64.0`, `LAYER_H = 0.85`, `SEA_LEVEL = 5`, `MAX_H = 14`, `MAX_UNDERGROUND_DEPTH = 6`), `step_tile_with_dir` seam-aware cardinal stepping, voxel chunk mesher with solid crust + cutaway X-ray mode, and raycasting.
- **`src/gpu.rs`**: `wgpu` 30.0.2 device/surface initialization targeting 60 FPS on RTX 5070 Ti.
- **`src/render/` & `src/shaders/`**: Orbital globe camera, chunk/entity/shadow/fog/halo/cloud/post-processing pipelines (`voxel.wgsl`, `entity.wgsl`, `shadow.wgsl`, `halo.wgsl`, `clouds.wgsl`, `fog.wgsl`, `background.wgsl`, `bloom.wgsl`, `tonemap.wgsl`), `.glb` loader (`models.rs`) for minimal assets (bots, starship, launchpad/drop-pod, ramp, bridge, tunnel arch, beacon/hazards), and minimalist strictly-ASCII `egui` HUD.
- **`src/audio/`**: Lightweight procedural SFX (deployment, skill assignment, block/dig/build/bash ticks, scanner ping, rescue chime, hazard splat, win/loss fanfare).
- **`src/sim/`**: Pure deterministic Lemmings simulation — zero colony economy, resources, buildings, crafting, tech trees, Optimal AI, genetics, or diplomacy.

---

## Phase 1: Vertical Slice — Slim Engine & Playable Planet #1..N (Current)

1. **Minimal Engine Extraction**:
   - Strip `aether-worlds` down to its cubed-sphere voxel core, GPU/render pipelines, cutaway view, fog-of-war shell, `.glb` loader, and lean procedural SFX.
   - Retain solid planet crust rendering (no see-through planets) and smooth cutaway X-ray toggle for underground caves/tunnels.
2. **Deterministic Cardinal Marching Simulation**:
   - Drop Pod spawns bots at a steady cadence facing an initial cardinal direction along the planet corridor.
   - Bots march tile-by-tile using `step_tile_with_dir` (seam-safe across cube faces), turn cleanly at walls or Blocker redirects, climb single-step elevation changes, fall off cliffs (perishing if fall distance exceeds safe threshold without `Floater`), and perish on lava, deep water, or active spike/vent hazards.
3. **6 Bot Skills + 1 World Helper**:
   - `Blocker`: halts in place and redirects approaching bots (left / right / reverse) with a clear 3D directional arrow.
   - `Builder`: constructs a short step-ramp/bridge forward across water, lava, or chasms (modifying real voxel terrain and dirtying chunks).
   - `Basher`: tunnels horizontally through rock walls/cliffs (carving real terrain/underground passages).
   - `Digger`: bores vertically downward into underground strata/caverns (visible in cutaway X-ray).
   - `Climber`: permanent trait allowing a bot to scale vertical cliff faces.
   - `Floater`: permanent trait allowing a bot to survive arbitrary cliff drops.
   - `Scanner Ping` (World Helper): 1-click directional pulse showing warm/cold proximity and bearing toward the hidden Spaceship under fog-of-war.
4. **Constructive Procedural Planet Levels & Loop**:
   - Deterministic seeded planet generation (`Planet #1..N`) with varied biomes, guaranteed obstacle corridor from Drop Pod to hidden Spaceship, and deliberate puzzles (lava/water gaps, sheer cliffs, bashable walls, periodic spike/vent traps, underground shortcuts).
   - Countdown timer, survivor quota, strictly-ASCII HUD (skill charges, timer, saved/out/quota, speed bar `|| /10 - 1x + x10` with `0.1x` slow-mo, cutaway toggle, scanner ping), and `Next Planet` / `Retry` flow.
5. **Headless Unit & Solvability Suite**:
   - Tests verifying cardinal marching/seam turning, all 6 skills mutating voxel state/behavior, hazard lethality, timer expiration, Spaceship rescue tally, and a fast constructive level-solvability check across multiple planet seeds.

---

## Phase 2: Puzzle Variety, Polish & Visual Telemetry

- **Planet Progression Curve**: Distinct biome modifiers (Volcanic lava tides, Cryo slick ice slides, Canyon multi-tier cliffs, Cavernous subterranean mazes) with tuned per-planet skill budgets and par times.
- **Enhanced Visual Feedback**: 3D skill assignment previews, bot state silhouettes/color-coded helmets, Blocker redirect direction cycling on click, Scanner Ping expanding surface ring + warm/cold compass arc, and particle/sound polish on bash/dig/build/rescue.
- **Replay & Undo Convenience**: Fast planet restart (`R`), camera focus hotkeys (Drop Pod, active bot group, Spaceship once revealed), and local best-time / stars persistence.

---

## Phase 3: Advanced Lemmings Mechanics & Custom Challenges

- **Additional Skills & Hazards**: Bomber (timed blast), Miner (diagonal bore), Teleporter Pads, Pressure Plates + Gates, and One-Way Walls.
- **Daily Seed & Challenge Modes**: Fixed-seed daily planets, minimal-skill challenge scoring, and optional custom seed entry.
- **Performance & Release Packaging**: Asset size audit, headless soak/solvability sweep across 100+ seeds, and clean standalone binary packaging.
