# Lost Bots

Lost Bots is a 3D spherical Lemmings-style puzzle game built in Rust with `wgpu` 30.0.2 and `egui`. It combines a cubed-sphere voxel engine, 28 Blender `.glb` hero models, hybrid screen-space/height-atlas raytracing, deterministic biome weather, procedural CPAL audio, and a deterministic 6-policy optimal AI.

## Highlights

- **Raytracing & Visuals**: Half-res temporally reprojected raytracing (`[Y] RT:ON/OFF`) with Halton-jittered TAA accumulation, 9-tap bilateral upsampling, IGN-jittered entity contact shadows, 6-tap RTAO, 1-bounce sunlit diffuse GI, sun-independent HDR emissive indirect GI bounce, colored emissive GI, 6-tap IGN-jittered Screen-Space Entity & Landmark Reflections (SSR), eclipse-aware moonlight/Blood-Moon specular glints, and Orbital Survey Satellites with space-mode nadir telemetry scan beams. Includes 16 real-time dynamic GPU point lights and ACES filmic tonemapping with anamorphic bloom and anti-banding triangular dither. Five distinct biomes (Terran, Oceanic, Cryo, Volcanic, Arid) feature feathered atmospheres, Cryo polar aurora, volumetric orbital clouds, Keplerian Cassini planetary rings, and a 3D cratered companion moon with Rayleigh-refracted Blood-Moon lunar eclipses. `src/shaders/raytrace.wgsl` provides tailored reflections in all 5 biomes: Cryo polar aurora; Volcanic obsidian gloss, lava heat-convection ripples, and thermal ember sky glow; Arid quartz sheen and grazing solar mirage shimmer; Oceanic dual-frequency turquoise lagoon caustics and wet-shoreline gloss; plus analytic Cassini ring and 3D orbiting Blood-Moon reflections. Starship idle ion-engine wisps, Drop-Pod hatch sparks, and Victory liftoff plasma exhaust with an expanding launchpad shockwave ring complete the VFX.

- **Terrain & Lighting Pipeline**: Triplanar PBR terrain shading in `src/shaders/voxel.wgsl` (3-octave triplanar height sampling, height-gradient normal perturbation, and micro-bevel cavity detail) lit by a GPU-generated biome IBL cubemap -- diffuse irradiance plus prefiltered specular, rebuilt whenever the theme changes and shared by terrain and entity shaders. Shadows use a 2-cascade split shadow map (near/far) with per-cascade filtering blended by distance. A frame pacer button cycles 60 / 120 / VSYNC presentation caps on top of the preferred Fifo (VSync) present mode.

- **Biome Atmospheric Weather (M140)**: Deterministic per-theme particle weather anchored to revealed terrain near the lead bot, skipped in Cutaway/Core-X-Ray views so X-Ray cutaways stay clean. Terran drifts golden-green sunlit pollen motes with occasional gentle rain streaks; Oceanic shimmers sea-spray mist droplets across revealed coastal tiles; Cryo falls crystalline snowflakes swirling diagonally; Volcanic rises glowing orange-amber volcanic ash and embers; Arid sweeps horizontal wind-blown ochre sand gusts low over the dunes. Each planet emits only 24-34 deterministic instanced cubes, keeping GPU cost negligible and frames reproducible.

- **Hero 3D Models**: 28/28 procedural Blender 5.3.1 `.glb` assets (476,886 vertices / 798,020 triangles) with lossless 16-bit PBR metallic/roughness packing and articulated hero bots animated with 7-pose GPU skeletal-style poses plus continuous multi-tick locomotion that interpolates positions across sphere tile crossings instead of snapping per tick. The `--bench` CLI includes a `TIMING` elapsed-time and planets-per-second readout. This includes `drop_pod_pad.glb`, `starship_pad.glb`, `asteroid_rock.glb`, `orbital_satellite.glb`, `orbital_station.glb`, and the remastered Starship (`starship_s4.glb`), Drop-Pod (`launchpad.glb`), Explorer Bot (`bot_researcher.glb`), Floater Bot (`bot_floater.glb`), Hauler Bot (`bot_hauler.glb`), Deep Miner (`bot_deep_miner.glb`), Energy Gate (`energy_gate.glb`), and Portal Gate (`portal_gate.glb`). All 5 bespoke biome landmarks are unique per biome, animated, and fog-gated with dynamic point lights: Terran `landmark_aether_spire.glb` (`AetherSpire`), Oceanic `landmark_tidal_beacon.glb` (`TidalBeacon`), Cryo `landmark_cryo_prism.glb` (`CryoPrism`), Volcanic `landmark_geothermal.glb` (`GeothermalVent`), and Arid `landmark_solar_obelisk.glb` (`SolarObelisk`).

- **Voxel Engineering & Dynamic Traps**: M135 setpieces `CrackedRock`, `Bridge`, and `Fragile` with guaranteed chasm/plug generation, tactile debris/blast/build VFX, and solver support. M136 dynamic traps `Geyser`, `TeslaPylon`, `Crusher`, and conduit-linked `RaiseBridge` pressure-plate gates run Safe/Warning/Active state cycles with pulsing state rings, activation SFX, conduit pulse traces, and full solver integration.

- **Subterranean Mining & Mountain Underpass (M146)**: Even hard planets (6+) seal the surface corridor with an impassable full-height Obsidian mountain ridge that no Basher can breach (`OBSIDIAN RIDGE: UNBASHABLE - DIG UNDER` hover tooltip). The AutoSolver digs one shared mine entrance with a single `Digger`, tunnels through the iron-ore seam beneath the ridge (visible in `[X]` Cutaway / Core X-Ray), and climbs out on the far side with one `Climber`. Trailing squad bots with zero skills assigned auto-descend at the glowing cyan Mine Entrance frame, march through the carved tunnel, and auto-climb at the emerald Mine Exit lift beacon -- one `Digger` + one `Climber` carries the whole squad to the rescue ship at 100% zero-casualty benchmark rates.

- **Environmental Physics & Sci-Fi Fields (M147)**: Nine deterministic biome-themed field zones stamped onto every planet's constructive route, each with animated instanced VFX and strictly-ASCII hover tags. Frozen Cryo lays frictionless `ICE SLIDE` strips (2x speed, no Blocker anchors possible) tailing into tailwind `WIND CORRIDOR` ribbons; Volcanic plants `SLOW ZONE` amber ripples, crushing `HIGH-GRAVITY` rings (safe drop shrinks to 1 voxel, floaters splat) and, on planet 4+, a crackling `EMP DEAD ZONE` stall field neutralized only by stepping its emerald `POWER RELAY PLATE` or bridging over it with an insulated Builder deck; Arid quartz runs anti-gravity lift rings (free +3 voxel climbs, protected drops), cyan `SPEED BOOST` chevrons and slow amber zones; Terran and Oceanic sprinkle one-way `ENERGY SHIELD` force bars (wrong-direction entries bounce) plus red/blue twin-coil `MAGNETIC FIELD` posts that steer non-Blocker bots along the pull direction. `GameSim`, the A* `AutoSolver` and the generation-time solvability verifier all mirror the exact same zone semantics, keeping the 20-planet benchmark at `wins=100, lost=0, survival=100.00%` with zero casualties.

- **Dynamic World Hazards & Rogue Sentinels (M148)**: Four deterministic moving/shooting/patrolling hazards (`src/sim/dynamics.rs`) spawned per biome on planet 3+ with full counterplay, animated 3D VFX, strictly-ASCII hover tooltips, and `AutoSolver` trap-cost routing: **Rolling Boulders** (tumbling magma/glacial spheres swallowed by `Digger` pits or shattered by `Bomber`), **Electric Arc Fences** (twin pylons with crackling cyan plasma beams disabled by `Basher`/`Bomber` or `PowerRelay`), **Plasma Sentry Turrets** (armoured pedestals with red laser `Locking` telegraphs before `Firing` HDR plasma bolts), and **Rogue Patrol Sentinels** (crimson-visor enemy bots marching along patrol lanes that can be trapped in `Digger` pits or eliminated with `Bomber`).

- **Dynamic Planetary Weather & Orbital Events (M149)**: Six more deterministic phenomena (`src/sim/dynamics.rs`) stamped on planet 4+ routes and flanks with animated 3D VFX, strictly-ASCII hover tooltips, and `AutoSolver` trap-cost detour routing: **Meteor Showers** (fiery ground reticle telegraph, descending blazing cube, and a real one-voxel `CrackedRock` crater carved on first impact), **Patrolling Whirlwinds** (biome-tinted spinning vortex rings that toss non-`Floater` bots while floaters ride the updraft), **Lightning Storm Nodes** (crackling static telegraph into a jagged vertical HDR bolt -- lethal on the surface, safely underground), **Crashing Orbital Satellites** (blazing reentry streak, impact blast, and permanent smoking hull wreckage on planet 6+), **Magnetic Jump Pads** (cyan-gold chevrons vaulting marching bots 2 tiles forward with a safe landing, mirrored in the A* planner), and **Hover Shuttles** (sleek cyan-trimmed hover decks gliding back-and-forth along flank lanes). The 20-planet benchmark holds at `wins=100, lost=0, survival=100.00%`.

- **Optimal AI (`AutoSolver`)**: Deterministic 6-policy Pareto solver (`FAST`, `SAFE`, `THRIFTY`, `MINIMAL`, `SURGICAL`, `PARSIMONY`) with live `[O]` Auto-Solve, `[T]` route + gold skill-action beacons, and `replan_from_sim` adaptation after player edits. The verified 2,000-planet parallel soak (`cargo run --release -- --bench 200 10`) reports:
  `TOTAL runs=2000 wins=2000 saved=108850 lost=0 survival=100.00% avg_time_left=87.59% avg_skills=3.37`
  `POLICIES FAST=1660 SAFE=72 THRIFTY=128 MINIMAL=66 SURGICAL=68 PARSIMONY=6`
  `TIMING elapsed_s=140.22 planets_per_s=14.26`
  FxHash A* route search and parallel deterministic benchmarking accelerate the soak while preserving byte-identical reports.

- **Procedural Audio**: Zero-asset CPAL voice bank with distinct skill signatures (`Build`, `Bash`, `Block`, `Climb`, `Float`, `Dig`), `Rescue` chime, 4-note `Win` fanfare, `Shutter`, and `[M]` mute toggle. M138 biome soundscapes add six procedurally synthesized engineering cues fired from voxel events and timed traps: `BridgeBuild` crystalline hydraulic chord, `RockDebris` filtered shatter burst, `FragileCollapse` descending crackle tumble, `TeslaZap` high-voltage buzz sweep, `CrusherSlam` sub-bass hydraulic impact, and `GeyserWhoosh` bandpass updraft sweep. M150 dynamic hazard soundscapes add five edge-triggered voices fired from revealed tiles and deduplicated to at most one cue per simulation tick (resynced across Undo/Redo): `LaserFire` downward plasma sweep on turret fire, `LightningCrack` high-voltage snap over a thunder roll, `MeteorImpact` sub-bass boom with debris tail on meteor and satellite-crash impacts, `JumpBounce` upward harmonic chirp on jump-pad landings, and `ArcBuzz` electric hum pulse on arc fence activation.

- **HUD & Progression**: Cursor-raycast hover inspector with a strict-ASCII Tile & Trap tooltip for revealed tiles, live 3D skill blueprint preview when playing manually or paused, `[Z]` undo over a 10-deep pre-assignment snapshot stack, and the `[N]` Galactic Star-Chart roster (planets 1-12) with star ratings, PAR badges, and 0-loss medals. M150 adds a compact strictly-ASCII Planet Intel telemetry strip in the bottom panel (`INTEL: OBSIDIAN-RIDGE | ICE WIND | BOULDER | LIGHTNING | JUMP`) listing only the route setpieces, physics zones and dynamic hazards actually present on the current planet, in a fixed deterministic order.

- **Precision Manual Controls (M142)**: A clickable `STEP` pill in the top bar (or the `.` key) pauses the sim and advances exactly one deterministic tick for surgical manual play; `Shift+Z` (or the `[Shift+Z] Redo` button) restores the most recently undone snapshot from a 10-deep redo stack whose counters are fully resynced so Undo/Redo never misfire stale SFX; and a strictly-ASCII Bot Roster Strip of clickable color-coded pills (`B7:OK[BLK]`, `B8:F`, ...) above the skill buttons selects any bot and glides the camera to it, with full id/state/depth/abilities tooltips on hover.

- **Mission Replay (M143/M144)**: Every successful skill assignment and blocker redirect is automatically recorded in `GameSim` with its tick, so any mission can be replayed deterministically. The Mission Debrief card gains a `[WATCH REPLAY]` button that instantly resets to the starting level and replays the recorded events tick-by-tick (no terrain regeneration, no solver rerun) under a live strictly-ASCII status banner (`REPLAY [12/100t | 3/7]`) with a `[STOP]` control; taking manual control exits the replay cleanly. The debrief card also shows the run's compact strictly-ASCII `LB1:P{planet}:S{seed}:T{end_tick}:{tick}:{bot}:{CODE}` code (`BLK`/`BLD`/`BSH`/`DIG`/`MNR`/`CLM`/`FLT`/`BMB` skills, `RL`/`RR`/`RV` redirects) with a one-click `[COPY CODE]` button (via the OS clipboard), and each planet's best winning replay is persisted in `saves/progress.json`, surfaced as a cyan `[REP]` badge in the `[N]` Galactic Star-Chart. Codes round-trip through `ReplayLog::encode_ascii` / `decode_ascii` (verified by a headless determinism test) and can be verified offline with `lost-bots --replay <CODE>`, which prints a strictly-ASCII `REPLAY WON | PLANET #N SEED N | SAVED x/y | SKILLS n | TICKS t | STARS s` summary.

- **Async Planet Warp (M141)**: Planet, difficulty-tier and seed switches run terrain generation plus the six-policy solver evaluation on a background thread while the winit thread keeps rendering smoothly behind an animated strictly-ASCII warp overlay (`WARPING TO PLANET #N (DIFF) [X.Xs]` with a bouncing progress bar); the newest click cleanly supersedes any in-flight load. `AutoSolver` evaluates all six Pareto policies concurrently via `std::thread::scope` while replaying the legacy policy order, pruning rules and tie-breaks sequentially, so benchmark and unit-test results remain byte-identical and fully deterministic.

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
| `--replay <CODE>` | Verify a compact LB1 ASCII replay headlessly |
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
| O | Auto-Solve (FAST/SAFE/THRIFTY/MINIMAL/SURGICAL/PARSIMONY) |
| T | Toggle AI Route & Skill Beacons |
| L | Solar Mode (Day / Dusk / Orbit) |
| Y | Raytracing ON/OFF \| U: Supersample 2x/1x |
| X | Cutaway / Core X-Ray \| P: Scanner Ping |
| G | Globe/Surface Glide \| K: Auto-Orbit Turntable |
| H | Hide/Show HUD (Photo Mode) \| F12: Save PNG |
| M | Mute SFX \| [ / ]: Prev/Next Planet \| R: Retry |
| Z | Undo Skill Assignment (10-deep snapshot stack) |
| Shift+Z | Redo Skill Assignment (10-deep redo stack) |
| . | Step 1 Tick (pauses; advances exactly one deterministic tick) |
| N | Galactic Star-Chart (Esc closes) \| 0-LOSS + PAR badges |
| F/C/V | Pod/Bot/Ship \| TAB: Next Bot \| Space: Pause |
| [F1] | Controls |

Hover any revealed tile for the live Tile & Trap inspector tooltip. The FPS badge button cycles 60 / 120 / VSYNC frame pacing.