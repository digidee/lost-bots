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

## Phase 2: Puzzle Variety, Polish & Visual Telemetry (Completed)

- **Planet Progression Curve**: Distinct biome modifiers (`Terran`, `Oceanic`, `Cryo` 2x ice/snow slide speed, `Volcanic` lava oceans + extra `Builder` charges, `Arid`) with `< Planet #N >` HUD switcher and persistent per-planet best stars (`saves/progress.json`).
- **Enhanced Visual Feedback**: Full-globe 3D FBM terrain with 4-corner vertex AO & multi-strata cliffs, smooth bilinear/feathered fog-of-war, Fresnel atmospheric rim halo & drifting clouds, primary mouse button (LMB) drag-to-orbit with click-to-assign threshold, selected-bot golden ring, 3-state trap warning telegraphing, Builder bridge/ramp + tunnel arch props, Scanner Ping directional beacon, and CoreXRay underground tunnel glow.
- **Headless Visual QA & Replay**: 4-view 1280x720 headless GPU QA capture (`surface`, `globe`, `xray`, `volcanic`), fast restart (`R`), and camera focus hotkeys (`F` pod, `C` bot, `V` ship, `G` globe).

---

## Phase 3: Advanced Lemmings Mechanics & Custom Challenges (Completed)

- **Advanced Skills & Interactive Puzzle World**:
  - `[7] Bomber`: 12-tick timed crater blast clearing elevated rock, traps, and stuck Blockers with pulsing countdown visuals.
  - `[8] Miner`: 3-step diagonal downward bore into underground tunnels.
  - **Linked Teleporter Pads** (Planet #2+): glowing cyan entry -> magenta exit warp beacons with automatic fog reveal.
  - **Pressure Plates & Energy Gates** (Planet #3+): emerald pressure pad permanently unlocking a crimson energy barrier into a glowing green arch.
- **Visual & Challenge Polish**:
  - Vivid molten magma lava oceans with animated crust ripples and warm ember mist on Volcanic planets.
  - `SEED <N>` display + `New Seed` reroll button in the top HUD bar, 1–3 star victory ratings, and persistent best stars (`saves/progress.json`).
  - 100-seed headless solvability soak test (`49/49` release tests passing, 0 clippy warnings, strictly ASCII HUD).

---

## Phase 4: Autonomous AI, True PBR, Hero 3D Assets & Voxel Raytracing (Milestones 4–11, Completed)

- **Milestone 4 & Physics Polish**: Deterministic `AutoSolver` (`[O]` toggle) with cinematic camera tracking, monotonic difficulty scaling (`EASY`..`EXPERT`), seam-safe multi-segment route generation, and strict no-free-`+1`-climb elevation physics (`new_h > old_h` requires `Climber` or `Basher`).
- **Milestone 5 (True PBR & Hero Puzzle Props)**: Lossless 16-bit metallic/roughness PBR packing from glTF 2.0 in `src/render/models.rs`, full Cook-Torrance GGX + analytical IBL shading in `entity.wgsl`, and 4 new Blender hero `.glb` props (`portal_gate`, `energy_gate`, `pressure_plate`, `hazard_trap`) plus upgraded Drop Pod and Starship.
- **Milestone 6 (Material-Aware Voxel Raytracing & GI)**: Upgraded `fog_tex` to `Rgba8Unorm` (`R` discovered, `G` height, `B` material class, `A` emissive GI source), raytraced soft sun shadows, 6-tap heightfield RTAO, material-aware glossy water/ice reflections, colored local lava/portal GI, and 5-tap depth-aware bilateral denoising.
- **Milestone 7 (Atmosphere & Biome FX)**: Rayleigh/Mie solar limb scattering, biome-tuned atmospheric palettes, Cryo polar aurora ribbons, animated dual-octave water waves, convective basalt crust veins over molten lava, rising volcanic embers, drifting Cryo snow sparkles, and night/underground bot headlights.
- **Milestone 8 (Trap-Aware Multi-Skill Optimal AI)**: Trap-penalized pathfinding, Blocker self-blocking prevention (`path_blocks`), `Climber` wall fallback when `Basher` charges are empty, and strictly-ASCII solver telemetry.
- **Milestone 9 (Distinct Hero Bot Models)**: 4 new Blender hero bot `.glb` assets (`bot_blocker`, `bot_climber`, `bot_floater`, `bot_bomber`, 19 `.glb` models total: 98,589 verts / 165,888 tris) with dedicated skill-to-model mapping and close-up QA showcase.
- **Milestone 10 (Temporal Raytracing Accumulation)**: Half-res history texture, `prev_view_proj` reprojection with anti-ghosting clamping, Interleaved Gradient Noise (IGN) jitter, and stripe-free bilinear emissive GI.
- **Milestone 11 (Live AI Route Preview & 20-Planet Optimal Soak)**: `[T]` toggleable fog-safe cyan route preview waypoints, guarded Bomber trap-clearing for high-frequency traps, and 20-planet multi-seed fast-clear verification (`77/77` release tests passing, 0 clippy warnings, strictly ASCII HUD).

---

## Phase 5: Solar, Architectural, Dynamic Lighting & Role Animation Polish (Milestones 12–47, Completed)

- Milestones 12–20 add solar terminator lighting modes, architectural hero GLBs and biome landmarks, multi-objective FAST/SAFE/THRIFTY AI with early exits and an underground Digger/Climber solver, linear-Z contact shadows with metallic raytracing, a tilted 3D Cassini ring system with nebula and moon, ocean bathymetry with holographic cutaway views, and seven role-specific procedural bot poses.
- Milestones 21–22 add volumetric self-shadowed orbital clouds, sedimentary cliff strata with micro-bevel highlights, and live `AutoSolver::replan_from_sim` adaptation when toggling Auto-Solve after player terrain edits.
- Milestone 23 adds analytic translucent ring shadows with concentric bands and a Cassini gap across planetary crust and oceans.
- Milestone 24 adds procedural sci-fi SFX for teleporters, energy gates, bombers, and UI toggles with PCM unit tests.
- Milestone 25 adds the 20th Blender GLB (`holo_arrow`) and upgraded researcher/deep-miner silhouettes.
- Milestone 26 fixes charge-aware per-bot `Climber`/`Floater` planning, restores the safe Bomber quota guard, and verifies a 100-seed optimal AI soak.
- Milestone 27 adds Victory Starship fireworks, strictly-ASCII victory telemetry, and a cinematic liftoff camera focus.
- Milestone 28 adds backlit glacial subsurface scattering on Cryo ice and snow, plus animated sunlit caustics on shallow-water coastal shelves.
- Milestone 29 adds biome-specific planetary ring palettes, Cryo ice glints and Volcanic thermal dust, analytic ring shadows on orbital clouds, and a Volcanic orbital QA view.
- Milestone 30 upgrades the Starship and Stargate hero models with mechanical detail, adds crisp clearcoat and metallic rim highlights, and introduces a close-up victory Starship QA view.
- Milestone 31 adds the deterministic headless `--bench [PLANETS] [SEEDS]` optimal-AI benchmark CLI, per-run and aggregate ASCII telemetry, and pre-window exit codes for automated solvability checks.
- Milestone 32 adds wind-carved sand-dune micro-ripples and 16 drifting golden dust motes on Arid planets, plus the 11th headless visual QA view covering all five biomes.
- Milestone 33 adds deterministic biome-tinted bot footstep dust and ion wake puffs, and strengthens `SAFE` trap-avoidance costs.
- Milestone 34 upgrades the Drop Pod with articulated heat-shield petals and a glowing forward deployment hatch, plus a periodic cyan/amber bot-deploy pulse ring.
- Milestone 35 adds a live `[Y]` raytracing ON/OFF toggle with an ASCII HUD control and audio feedback; every toggle clears temporal raytracing history to prevent ghosting.
- Milestone 36 packs 16 priority-ordered real-time lights for revealed props and night/underground bots into voxel and entity shaders, with soft HDR falloff and colored water reflections.
- Milestone 37 adds subtle energy-normalized horizontal anamorphic bloom streaks for cinematic emissive highlights, verified by the 100th unit test.
- Milestone 38 completes the upgraded 20/20 hero Blender `.glb` library: the Tidal Beacon gains an armored lattice tower, telemetry collars, and lantern, while the Geothermal Harvester adds a hex basalt foundation, ribbed heat sinks, slotted magma core, and curved exhaust manifolds; all 20 assets pass grounding and standalone GLB validation.
- Milestone 39 adds the live `[M]` SFX ON/OFF toggle in the bottom helper bar, with mid-chime voice clearing and silent muted playback gating covered by a device-free unit test.
- Milestone 40 adds fog-safe shoreline wetness and specular glints, scorched volcanic lava rims with subtle thermal under-glow, and bounded Cryo snow-drift detail without affecting cutaway slices.
- Milestone 41 fixes repeated Builder/Basher multi-job execution by tracking issued terrain jobs per tile and reapplying skills for existing bots, eliminating Planet 6 Seed 0 casualties and achieving 100.00% zero-casualty survival across `--bench 20 5`.
- Milestone 42 adds Keplerian differential planetary-ring rotation, soft umbra/penumbra shadows with bounded sunlit ice-crystal glints, and interactive `[H]` photo mode that hides all HUD panels while preserving the full-screen 3D view.
- Milestone 43 adds one-step binary refinement for terrain reflection hits and bounded daylight sky, solar glint, and analytic planetary-ring reflections with soft planetary shadows.
- Milestone 44 upgrades the Energy Gate, Pressure Plate, Hazard Trap, Builder Hauler, and Miner hero GLBs with machined armor, hydraulic/induction hardware, low-profile warning lights, and role-specific construction/excavation silhouettes; the regenerated 20-model library totals 182,821 vertices / 308,468 triangles.
- Milestone 45 fixes raytracing upsampler depth/color coordinate alignment with a 9-tap spatially weighted bilateral kernel and adds bounded IGN triangular-PDF dithering to prevent 8-bit gradient banding.
- Milestone 46 upgrades the Blocker, Climber, Floater, and Bomber hero GLBs with hydraulic outriggers, magnetic grapple hardware, ducted-fan aero surfaces, and caged hazard equipment while preserving Floater rotor placement; the regenerated 20-model library totals 218,445 vertices / 370,964 triangles.
- Milestone 47 adds revealed teleporter warp-swirl motes, discovery-safe pressure-plate rings with closed-amber pulses and open emerald-cyan steady state, and deterministic cyan/amber accents for active builder and excavation skills.
- Milestone 48 synchronizes entity Cassini ring shadows with terrain, fixes spherical local-up metallic IBL reflections on every planet face, and adds bounded dynamic point-light GGX specular glints to bots, props, Drop Pod, and Starship.
- Milestone 49 adds a crisp two-note Rescue chime, muted BotLost thud, and staggered four-note sci-fi major-9th Win fanfare, with oldest-first 16-voice capping and one cue per event type per render frame.
- Milestone 50 adds bounded volumetric cloud Mie silver-lining and rose-amber terminator scatter, a double-layer day/night atmospheric corona, and average-skills telemetry to the ASCII benchmark summary.
- Milestone 51 adds biome-tinted fog-of-war mist for all five planets and a subtle animated cyan orbital-survey shimmer along the revealed frontier, with clean CoreXRay cutaways.
- Milestone 52 adds skill-aware multi-policy Pareto refinement and a conservative FAST early exit, reducing `--bench 12 2` average skills from 4.17 to 4.00 while preserving 24/24 wins, 100.00% zero-casualty survival, and fast solve latency.
- Milestone 53 adds all five biome-matched distance haze palettes with golden-hour blending and subtle deterministic cyan-white shooting-star streaks restricted to the cosmic night sky.
- Milestone 54 resets temporal raytracing history on planet, seed, retry, lighting, and cutaway transitions, and adds a smooth strictly-ASCII EMA FPS readout to the bottom helper bar.
- Milestone 55 adds a biome-tinted procedural companion moon with crisp crater and mare detail, lowering its initial elevation so both orbital globe QA views keep the entire moon below the top HUD bar.
- Milestone 56 adds a restrained biome-tinted sunlit lunar exosphere limb, analytic raytraced moon reflections, and a soft moon shadow across the Cassini rings.
- Milestone 57 adds a smooth `[G]` globe/surface distance glide with saved surface zoom, immediate manual-zoom takeover, HUD hinting, and unit coverage.
- Milestone 58 adds bounded one-bounce sunlit diffuse global illumination with HDR color bleeding from adjacent terrain into temporal raytracing.
- Milestone 59 completes the final hero detail pass for the Bridge Deck, Tunnel Arch, Ramp Wedge, and Holo Arrow with tension bracing, portal conduits and crown lamps, stepped traction treads and lit curbs, plus a layered energy-core chevron with swept fins and beacon tip; the regenerated 20-model library totals 226,170 vertices / 382,148 triangles.
- Milestone 60 adds trap-gated `SAFE` policy pruning to `AutoSolver` while retaining `THRIFTY` skill optimization, and the 12th headless visual QA view `dusk_globe` for Planet #2, seed 42, in sunset lighting.
- Milestone 61 adds a razor-thin silver-amber backlit lunar crescent rim with stronger cool-blue planetshine, plus warmer rose-gold dusk terminator glow on orbital clouds.
- Milestone 62 adds an atmospheric Rayleigh-refracted Blood-Moon eclipse glow with copper-amber lunar surface and rim lighting, leaving non-eclipsed moons unchanged.
- Milestone 63 adds conditional `MINIMAL` skill-conservation planning, lowering `--bench 20 5` average skills from 3.71 to 3.66 while preserving 100/100 wins and 100.00% zero-casualty survival: `TOTAL  runs=100 wins=100 saved=4025 lost=0 survival=100.00% avg_time_left=87.01% avg_skills=3.66`.
- Milestone 64 adds zero-dependency `[F12]` lossless RGB8 PNG screenshots with stored zlib blocks, clean current-view GPU readback, a procedural dual-click shutter cue, and automatic `screenshots/` output ignoring.
- Milestone 65 adds direct lossless PNG output to the headless visual QA dump, the 13th `cryo_globe` sunset view showcasing Cryo's polar aurora, icy rings, and Enceladus-tinted moon, and the `[F12] shot` bottom-bar hint.
- Milestone 66 removes double Fresnel attenuation from Cryo's emerald-violet polar aurora curtains and adds a subtle ember-orange thermal limb glow to Volcanic planets.
- Milestone 67 lifts the atmospheric halo above the crust, sharpens its limb Fresnel falloff, fades it in for orbital views, and draws it after terrain, entities, clouds, the moon, and rings so Cryo's aurora and other biome atmospheres remain visible over the planetary limb.
- Milestone 68 feathers the atmospheric halo smoothly to zero at its outer silhouette, eliminating the crisp bubble boundary while preserving bright planetary limb glow, Cryo aurora curtains, and Volcanic thermal emissions.
- Milestone 69 adds the 14th `arid_globe` headless visual QA view for Planet #5, completing dedicated orbital globe coverage for all five biomes, and moves the clamped ASCII best-stars badge into the bottom helper bar in warm gold without changing the top bar layout.
- Milestone 70 adds the interactive `[K]` cinematic auto-orbit turntable with ASCII ON/OFF status, immediate manual orbit/pan takeover, compatible zoom and globe glides, and unit coverage.
- Milestone 71 synchronizes raytraced sky and Cassini ring reflections with all five planet themes, passing the biome through the existing ray uniforms and preserving the bounded reflection output, with shader and submission coverage.
- Milestone 72 interpolates shader time smoothly between 4 Hz simulation ticks across sun, voxel and entity materials, sky, clouds, moon, rings, aurora, and raytraced reflections, with deterministic sub-tick clamping and boundary unit coverage.
- Milestone 73 lifts the volumetric orbital cloud shell above every continent, passes live night and biome uniforms, adds restrained biome-specific cloud tints and opacity, and preserves unobstructed close-up surface views.
- Milestone 74 adds fog-safe pulsing gold-amber beacons for pending solver skill and blocker actions behind `[T] Path:ON`, clears beacons as their states complete, and wires live, capture, and autosolve QA overlays with unit coverage.
- Milestone 75 shares one lazily initialized Vulkan device across all headless GPU tests through `OnceLock`, returning cheap clones so default multi-threaded release tests create at most one device and remain OOM-proof alongside other VRAM consumers.
- Milestone 76 adds three fog-safe, alternating cyan and thermal-coral shimmering ribbons to revealed closed energy gates, plus bounded crimson-amber flare pulses that appear only while revealed periodic traps are actively lethal, with state and reveal unit coverage.
- Milestone 77 adds the ASCII `POLICIES FAST= SAFE= THRIFTY= MINIMAL=` distribution to benchmark reports and resets cinematic camera and auto-orbit state when switching planets or seeds, with unit coverage.
- Milestone 78 adds subtle dual-frequency animated wave-normal perturbation to ocean reflection rays while preserving the original normal for shadows, AO, and Fresnel, with shader and submission unit coverage.
- Milestone 79 adds `[` and `]` previous/next planet hotkeys with switch audio, and verifies 250/250 wins with zero casualties across 25 planets and 10 seeds: `TOTAL  runs=250 wins=250 saved=10850 lost=0 survival=100.00% avg_time_left=87.16% avg_skills=3.57`; `POLICIES FAST=202 SAFE=18 THRIFTY=21 MINIMAL=9`.
- Milestone 80 adds fog-safe rotating cyan lighthouse sweeps to revealed tidal beacons and deterministic rising amber-coral exhaust motes to revealed geothermal harvesters, with reveal, count, bounds, and animation unit coverage.
- Milestone 81 adds fog-gated cyan Tidal Beacon and amber Geothermal Harvester point lights to the remaining dynamic-light budget without displacing gameplay lights.
- Milestone 82 completes the five-biome ambient particle suite with deterministic Terran sunlit pollen and twilight fireflies, Oceanic rising sea-spray mist, non-water Terran placement, fog gating, and all-biome unit coverage.
- Milestone 83 adds distinct tactile procedural skill signatures: metallic Build weld arc, noisy Bash rock fracture, twin-harmonic Block shield, dual-clack Climb grapple, and airy Float gyro rotor, with every skill cue mapped and pairwise waveform coverage.
- Milestone 84 caches supersampling state and adds a live `[U]` `2x`/`1x` toggle with ASCII confirmation and temporal-history reset unit coverage.
- Milestone 85 adds fog-safe Terran mossy cliff overhang lips and Arid red-rock sedimentary banding to revealed vertical cliff faces, with shader unit coverage.
- Milestone 86 adds an interactive strictly-ASCII `[F1]` controls and feature help overlay with centered close button, `[Esc]` dismissal, and bottom-bar hinting, with render unit coverage.
- Milestone 87 adds fog-safe wet-shoreline gloss and cool tint to revealed non-water terrain beside revealed ocean tiles, with bounded raytraced reflections and submission unit coverage.
- Milestone 88 adds a strictly-ASCII early-exit CLI help banner covering every option, environment variable, and core shortcut, plus `[TAB]` bot-cycle toggle audio and smooth camera focus glides that preserve manual free-camera autonomy.
- Milestone 89 adds IGN-jittered entity contact shadow taps gated by sun-horizon visibility, removing night-hemisphere contact shadows and avoiding unnecessary GPU work.
- Milestone 90 adds a verified player and developer `README.md` covering the engine, visuals, assets, optimal AI, audio, CLI, visual QA, model regeneration, and exact controls; the 250-run benchmark remains 250/250 wins with zero casualties.
- Milestone 91 adds two pulsing cyan idle ion-engine wisps to the revealed running Starship and three deterministic amber-cyan sparks around the active Drop Pod hatch, with reveal, deployment-state, animation, and clean liftoff/final-deployment gating.
- Milestone 92 adds a cyan-to-amber plasma exhaust plume and expanding cyan launchpad shockwave ring to the Starship victory liftoff, with reveal, gating, geometry, and animation unit coverage.
- Milestone 93 adds bounded analytic raytraced emerald-to-violet aurora reflections to glossy Cryo ice, oceans, wet shorelines, and metallic bots.
- Milestone 94 makes high-planet route feature placement non-panicking with bounded teleporter fallback placement and exhausted-feature degradation, verified across 600 planet/seed combinations.
- Milestone 95 adds the Arid Solar Obelisk hero landmark with two orbiting golden solar motes and a fog-gated warm point light.
- Milestone 96 adds the Terran Aether Spire hero landmark with rising emerald-cyan resonance motes and a fog-gated point light.
- Milestone 97 adds the Cryo Glacial Prism hero landmark with counter-orbiting aurora-ice shards and a fog-gated cryo-violet point light.
- Milestone 98 adds Volcanic obsidian gloss, animated lava heat-convection reflection ripples, and theme-gated raytraced thermal ember sky glow with unit coverage.
- Milestone 99 adds Arid quartz sheen and grazing solar mirage shimmer plus animated Oceanic lagoon caustic reflections with unit coverage.
- Milestone 100 synchronizes and verifies the centennial documentation: 23 hero GLBs (298,516 vertices / 509,184 triangles), all five biome landmarks, complete biome-tailored raytracing and VFX, the verified 500-planet benchmark, and strict-ASCII README coverage.
- Milestone 101 adds three animated orbital survey satellites with solar wings and blinking navigation beacons between the atmospheric halo and Cassini rings.
- Milestone 102 adds the 24th hero Blender orbital survey satellite GLB with sculpted arrays, telemetry dishes, and crisply framed blinking beacons.
- Milestone 103 adds the conditional SURGICAL ultra-conservation policy with Pareto selection, benchmark distribution coverage, and zero-casualty optimality tests.
- Milestone 104 remasters the Starship and Drop-Pod hero GLBs with sculpted mechanical detail: Starship 10,006 vertices / 14,636 triangles; Drop-Pod 20,520 vertices / 33,044 triangles.
- Milestone 105 remasters the Explorer Bot and Portal Gate hero GLBs: Explorer Bot 14,218 vertices / 24,072 triangles; Portal Gate 15,342 vertices / 25,484 triangles.
- Milestone 106 adds nine animated space-mode orbital satellite nadir scan beams with per-orbit telemetry colors and descending pulse geometry.
- Milestone 107 adds eclipse-aware silver-blue and copper-crimson moonlight specular glints to twilight and night reflections on glossy surfaces.
- Milestone 108 remasters Miner and Climber hero GLBs: Miner 9,555 vertices / 13,824 triangles; Climber 12,981 vertices / 19,004 triangles.
- Milestone 109 adds six-tap IGN-jittered screen-space depth-buffer reflections of entities and landmarks on glossy surfaces.
- Milestone 110 remasters the Floater and Hauler hero GLBs with rotor-safety shrouds, gyro pods, hydraulic arms, safety bars, fabricator core, and armored tread cowls.
- Milestone 111 adds deterministic FxHash route search and parallel benchmarking with byte-identical reports.
- Milestone 112 adds a two-octave Coriolis-swirled orbital cloud deck with biome under-lighting and syncs the verified 1,000-planet parallel benchmark documentation.
- Milestone 113 remasters Tunnel Arch (6,689 vertices / 9,844 triangles) and Ramp Wedge (13,092 vertices / 21,192 triangles) with scoped hero details and CLI benchmark timing.
- Milestone 114 remasters Bridge Deck and Pressure Plate hero GLBs, syncing 24/24 totals to 393,020 vertices / 659,844 triangles.
- Milestone 115 adds conditional PARSIMONY skill-minimization planning, lowering --bench 20 5 average skills while preserving 100/100 wins and 100.00% zero-casualty survival.
- Milestone 116 remasters Hazard Trap and Holo Arrow with scoped hero details, bringing the 24/24 hero GLB library to 423,353 vertices / 712,056 triangles.
- Milestone 117 adds Cassini ring shadows plus biome-unique Io magma calderas and Enceladus cryo tiger-stripes to the orbiting moon.
- Milestone 118 adds gated tractor-beam boarding rings and active Climber/Floater skill VFX.
- Milestone 119 adds the 25th hero Starship Blast-Deflector Landing Pad, grounded beneath the Starship during victory liftoff; the 25-model library totals 428,390 vertices / 720,440 triangles.
- Milestone 120 adds the 26th hero Cassini Gap tumbling shepherd asteroid GLB and 18 deterministic space-mode orbital instances; the 26-model library totals 432,230 vertices / 721,720 triangles.
- Milestone 121 adds the 27th hero Drop-Pod Orbital Impact Anchor Pad with grounded landing collar, perimeter beacons, and tie-down clamps; the 27-model library totals 434,466 vertices / 725,712 triangles.
- Milestone 122 adds sun-independent, bounded HDR emissive GI bounce from the existing six-tap hemisphere samples, with shader and headless pipeline coverage.
- Milestone 123 remasters Deep Miner (32,921 vertices / 58,076 triangles) and Energy Gate (35,497 vertices / 62,860 triangles) hero GLBs, bringing the 27/27 library to 465,756 vertices / 780,400 triangles.
- Milestone 124 adds nine animated space-mode orbital satellite aft ion-thruster plasma trails with per-orbit cyan and amber-cyan colors.
- Milestone 125 adds the 28th hero Rotating Centrifuge Orbital Rescue Mothership (`orbital_station.glb`, 11,130 vertices / 17,620 triangles; 28/28 library totals 476,886 vertices / 798,020 triangles) in space mode and syncs the verified 2,000-planet / 108,850-bot zero-casualty soak.
