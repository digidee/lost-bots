# Lost Bots

Lost Bots is a 3D spherical Lemmings-style puzzle game built in Rust with `wgpu` 30.0.2 and `egui`. It combines a cubed-sphere voxel engine, 24 Blender `.glb` hero models, hybrid screen-space/height-atlas raytracing, procedural CPAL audio, and a deterministic 5-policy optimal AI.

## Highlights

- **Raytracing & Visuals**: Half-res temporally reprojected raytracing (`[Y] RT:ON/OFF`) with 9-tap bilateral upsampling, IGN-jittered entity contact shadows, 6-tap RTAO, 1-bounce sunlit diffuse GI, colored emissive GI, 6-tap IGN-jittered Screen-Space Entity & Landmark Reflections (SSR), eclipse-aware moonlight/Blood-Moon specular glints, and Orbital Survey Satellites with space-mode nadir telemetry scan beams. Includes 16 real-time dynamic GPU point lights and ACES filmic tonemapping with anamorphic bloom and anti-banding triangular dither. Five distinct biomes (Terran, Oceanic, Cryo, Volcanic, Arid) feature feathered atmospheres, Cryo polar aurora, volumetric orbital clouds, Keplerian Cassini planetary rings, and a 3D cratered companion moon with Rayleigh-refracted Blood-Moon lunar eclipses. `src/shaders/raytrace.wgsl` provides tailored reflections in all 5 biomes: Cryo polar aurora; Volcanic obsidian gloss, lava heat-convection ripples, and thermal ember sky glow; Arid quartz sheen and grazing solar mirage shimmer; Oceanic dual-frequency turquoise lagoon caustics and wet-shoreline gloss; plus analytic Cassini ring and 3D orbiting Blood-Moon reflections. Starship idle ion-engine wisps, Drop-Pod hatch sparks, and Victory liftoff plasma exhaust with an expanding launchpad shockwave ring complete the VFX.
- **Hero 3D Models**: 24/24 procedural Blender 5.3.1 `.glb` assets (363,849 vertices / 613,160 triangles) with lossless 16-bit PBR metallic/roughness packing and 7-pose GPU skeletal-style bot animation. This includes `orbital_satellite.glb` and the remastered Starship (`starship_s4.glb`), Drop-Pod (`launchpad.glb`), Explorer Bot (`bot_researcher.glb`), Floater Bot (`bot_floater.glb`), Hauler Bot (`bot_hauler.glb`), and Portal Gate (`portal_gate.glb`). All 5 bespoke biome landmarks are unique per biome, animated, and fog-gated with dynamic point lights: Terran `landmark_aether_spire.glb` (`AetherSpire`), Oceanic `landmark_tidal_beacon.glb` (`TidalBeacon`), Cryo `landmark_cryo_prism.glb` (`CryoPrism`), Volcanic `landmark_geothermal.glb` (`GeothermalVent`), and Arid `landmark_solar_obelisk.glb` (`SolarObelisk`).
- **Optimal AI (`AutoSolver`)**: Deterministic 5-policy Pareto solver (`FAST`, `SAFE`, `THRIFTY`, `MINIMAL`, `SURGICAL`) with live `[O]` Auto-Solve, `[T]` route + gold skill-action beacons, and `replan_from_sim` adaptation after player edits. The verified 500-planet soak (`cargo run --release -- --bench 50 10`) reports:
  `TOTAL runs=500 wins=500 saved=24850 lost=0 survival=100.00% avg_time_left=87.43% avg_skills=3.31`
  `POLICIES FAST=408 SAFE=23 THRIFTY=33 MINIMAL=16 SURGICAL=20`
  The 100-planet bench (`cargo run --release -- --bench 20 5`) reports `100/100 wins, 4,025 saved, 0 lost, 3.56 avg skills`.
  Panic-proof high-planet route feature placement was verified across 600 planet/seed pairs.
- **Procedural Audio**: Zero-asset CPAL voice bank with distinct skill signatures (`Build`, `Bash`, `Block`, `Climb`, `Float`, `Dig`), `Rescue` chime, 4-note `Win` fanfare, `Shutter`, and `[M]` mute toggle.

## Quick Start & CLI

```sh
cargo run --release
cargo run --release -- --help
cargo run --release -- --bench 20 5
LOST_BOTS_QA_DIR=/tmp/qa cargo test --release headless_visual_qa_dump_when_env_set -- --nocapture
blender -b --python tools/generate_models.py -- --output assets/models
```

The visual QA command writes 14 native lossless PNG views across all 5 biomes. The model regeneration command requires Blender 5.3.1.

### Options

| Option | Description |
| --- | --- |
| `--bench [PLANETS] [SEEDS]` | Run the headless optimal-AI benchmark |
| `--planet <N>` | Select planet |
| `--seed <N>` | Select seed |
| `--speed <0.1\|1\|10>` | Set simulation speed |
| `-h, --help` | Show this help |

### Environment

| Variable | Description |
| --- | --- |
| `LOST_BOTS_SUPERSAMPLE=1\|2` | Initial render supersampling scale |
| `LOST_BOTS_QA_DIR=<dir>` | Headless 14-view PNG QA dump directory |
| `LOST_BOTS_RAY_TRACING=0\|1` | Disable or enable ray tracing |

## Controls

| Key | Action |
| --- | --- |
| 1-8 | Select/Assign Skill (Blocker..Miner) |
| O | Auto-Solve (FAST/SAFE/THRIFTY/MINIMAL/SURGICAL) |
| T | Toggle AI Route & Skill Beacons |
| L | Solar Mode (Day / Dusk / Orbit) |
| Y | Raytracing ON/OFF \| U: Supersample 2x/1x |
| X | Cutaway / Core X-Ray \| P: Scanner Ping |
| G | Globe/Surface Glide \| K: Auto-Orbit Turntable |
| H | Hide/Show HUD (Photo Mode) \| F12: Save PNG |
| M | Mute SFX \| [ / ]: Prev/Next Planet \| R: Retry |
| F/C/V | Pod/Bot/Ship \| TAB: Next Bot \| Space: Pause |
| [F1] | Controls |
