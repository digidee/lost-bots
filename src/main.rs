//! Lost Bots winit application and deterministic fixed-step clock.

mod audio;
mod gpu;
mod render;
mod sim;
mod voxel;

use std::time::{Duration, Instant};

use audio::{Audio, Sfx};
use render::camera::OrbitCamera;
use render::hud::{Hud, HudAction, StarChartEntry};
use sim::{
    GameSim, GameStatus, Hazard, LightningPhase, MeteorPhase, Redirect, SkillKind, TrapState,
    TurretPhase, VoxelEventKind, planet_par_skills, TICKS_PER_SECOND,
};
use voxel::r#gen::generate_level;
use winit::application::ApplicationHandler;
use winit::dpi::LogicalSize;
use winit::event::{ElementState, MouseButton, WindowEvent};
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop};
use winit::keyboard::{KeyCode, PhysicalKey};
use winit::window::{Window, WindowAttributes, WindowId};

fn cli_help_text() -> &'static str {
    r#"Usage: lost-bots [OPTIONS]

Options:
  --bench [PLANETS] [SEEDS]  Run the headless optimal-AI benchmark
  --replay <CODE>            Verify a compact LB1 ASCII replay headlessly
  --planet <N>               Select planet
  --seed <N>                 Select seed
  --speed <0.1|1|10>         Set simulation speed
  -h, --help                 Show this help

Environment:
  LOST_BOTS_SUPERSAMPLE=1|2  Initial render supersampling scale
  LOST_BOTS_QA_DIR=<dir>     Headless 14-view PNG QA dump directory
  LOST_BOTS_RAY_TRACING=0|1  Disable or enable ray tracing

Controls:
  [F1] Controls  [O] Auto-Solve  [G] Globe
  [K] Auto-Orbit  [H] Photo Mode  [F12] PNG Shot
  [Z] Undo Skill  Hover: Tile & Trap Inspector
  [N] Galactic Star-Chart (Esc closes)  Par Medals & 0-Loss Badges
"#
}

/// Fraction of the current simulation tick elapsed, clamped to [0.0, 1.0].
/// Once a mission ends (Won/Lost), hold at 1.0 so bots rest smoothly at their
/// final positions instead of sawtooth-stuttering behind the Debrief modal.
pub(crate) fn compute_frame_alpha(accumulator: f32) -> f32 {
    accumulator.clamp(0.0, 1.0)
}

pub(crate) fn effective_frame_alpha(accumulator: f32, status: GameStatus) -> f32 {
    if status == GameStatus::Running {
        compute_frame_alpha(accumulator)
    } else {
        1.0
    }
}

/// Maximum number of pre-assignment snapshots kept for [Z] Undo.
const UNDO_STACK_MAX: usize = 10;

/// Prefer Fifo (VSync capped to monitor refresh rate) so the GPU stays cool and tear-free.
fn select_present_mode(caps: &wgpu::SurfaceCapabilities) -> wgpu::PresentMode {
    if caps.present_modes.contains(&wgpu::PresentMode::Fifo) {
        wgpu::PresentMode::Fifo
    } else {
        caps.present_modes.first().copied().unwrap_or(wgpu::PresentMode::Fifo)
    }
}

struct Config {
    planet: u32,
    seed: u64,
    speed: f32,
}

/// M141: an in-flight background planet load. The newest warp click simply
/// replaces `State::pending_load`, dropping the stale receiver so superseded
/// workers complete in the background without ever touching game state.
struct PendingLoad {
    planet: u32,
    seed: u64,
    started: Instant,
    rx: std::sync::mpsc::Receiver<(sim::Level, sim::solver::AutoSolver)>,
}

impl Config {
    fn parse() -> Self {
        let mut config = Self { planet: 1, seed: 1, speed: 1.0 };
        let mut args = std::env::args().skip(1);
        while let Some(arg) = args.next() {
            match arg.as_str() {
                "--planet" => config.planet = args.next().and_then(|v| v.parse().ok()).unwrap_or(config.planet),
                "--seed" => config.seed = args.next().and_then(|v| v.parse().ok()).unwrap_or(config.seed),
                "--speed" => config.speed = args.next().and_then(|v| v.parse().ok()).unwrap_or(config.speed),
                _ => eprintln!("[cli] ignoring unknown argument {arg}"),
            }
        }
        config
    }
}

fn cinematic_camera_enabled(auto_solve: bool, free_camera: bool) -> bool {
    auto_solve && !free_camera
}

/// M138: maps voxel engineering events to their signature SFX.
fn voxel_event_sound(kind: VoxelEventKind) -> Sfx {
    match kind {
        VoxelEventKind::Build => Sfx::BridgeBuild,
        VoxelEventKind::Debris => Sfx::RockDebris,
        VoxelEventKind::Collapse => Sfx::FragileCollapse,
        VoxelEventKind::Blast => Sfx::BombDetonate,
    }
}

/// M138: maps dynamic trap hazards to their activation SFX.
fn trap_activation_sound(hazard: Hazard) -> Option<Sfx> {
    match hazard {
        Hazard::TeslaPylon => Some(Sfx::TeslaZap),
        Hazard::Crusher => Some(Sfx::CrusherSlam),
        Hazard::Geyser => Some(Sfx::GeyserWhoosh),
        Hazard::Spike | Hazard::Vent => None,
    }
}

/// M150: picks the single signature SFX for the current tick's revealed
/// dynamic hazard edge, in deterministic priority order: plasma turret
/// firing, lightning strike entry, meteor/satellite impact, arc fence
/// activation. Returns `None` when no revealed hazard edges this tick.
fn dynamic_hazard_sfx(sim: &GameSim) -> Option<Sfx> {
    let tick = sim.tick;
    let level = &sim.level;
    // Plasma turret entering its first Firing lane tile this tick.
    for turret in &level.dynamics.turrets {
        if turret.destroyed {
            continue;
        }
        let revealed = level.revealed.contains(&turret.pos)
            || turret.lane.iter().any(|tile| level.revealed.contains(tile));
        if revealed && matches!(turret.phase(tick), TurretPhase::Firing(0)) {
            return Some(Sfx::LaserFire);
        }
    }
    // Lightning node entering its first Strike tick (edge-triggered).
    for node in &level.dynamics.lightning {
        if !level.revealed.contains(&node.tile) {
            continue;
        }
        let striking = matches!(node.phase(tick), LightningPhase::Strike);
        let was_striking = matches!(node.phase(tick.saturating_sub(1)), LightningPhase::Strike);
        if striking && !was_striking {
            return Some(Sfx::LightningCrack);
        }
    }
    // Telegraphed meteor impact tick.
    for meteor in &level.dynamics.meteors {
        if level.revealed.contains(&meteor.tile) && matches!(meteor.phase(tick), MeteorPhase::Impact) {
            return Some(Sfx::MeteorImpact);
        }
    }
    // Scripted satellite reentry impact tick.
    for sat in &level.dynamics.satellites {
        if level.revealed.contains(&sat.target) && tick == sat.impact_tick {
            return Some(Sfx::MeteorImpact);
        }
    }
    // Arc fence entering its first active tick of the cycle.
    for fence in &level.dynamics.arc_fences {
        if fence.disabled || fence.period == 0 || fence.active_ticks == 0 {
            continue;
        }
        if level.revealed.contains(&fence.tile) && (tick + fence.offset).is_multiple_of(fence.period) {
            return Some(Sfx::ArcBuzz);
        }
    }
    // Jump pad landing edge: a bot just arrived on a revealed pad tile.
    for pad in &level.dynamics.jump_pads {
        if !level.revealed.contains(&pad.tile) {
            continue;
        }
        if sim.bots.iter().any(|bot| bot.tile == pad.tile && bot.prev_tile != pad.tile) {
            return Some(Sfx::JumpBounce);
        }
    }
    None
}

struct State {
    window: Window,
    gpu: gpu::Gpu<'static>,
    renderer: render::Renderer,
    sim: GameSim,
    /// M143: the level the current mission started on, kept for instant
    /// [WATCH REPLAY] resets without re-running terrain generation.
    initial_level: sim::Level,
    /// M143: active deterministic replay driver, if any.
    replay_player: Option<sim::ReplayPlayer>,
    undo_stack: std::collections::VecDeque<GameSim>,
    /// M142: snapshots undone by [Z], restorable via Shift+Z / the Redo button.
    redo_stack: std::collections::VecDeque<GameSim>,
    solver: sim::solver::AutoSolver,
    auto_solve: bool,
    free_camera: bool,
    camera: OrbitCamera,
    hud: Hud,
    progress: sim::Progress,
    audio: Option<Audio>,
    config: Config,
    egui_input: egui::RawInput,
    last_cursor_pos: egui::Pos2,
    redirects: std::collections::HashMap<u64, Redirect>,
    selected: u64,
    scanner_until: u32,
    accumulator: f32,
    previous: Instant,
    drag: Option<(MouseButton, f64, f64)>,
    lmb_press: Option<(f64, f64, f64, f64)>,
    lmb_dragged: bool,
    keys: std::collections::HashSet<KeyCode>,
    status_sounded: bool,
    last_saved: usize,
    last_spawned: u64,
    last_dead: usize,
    last_open_gates: usize,
    last_traps: usize,
    last_bombs: usize,
    last_teleports: usize,
    /// M138: last simulation tick whose voxel events were sounded.
    last_voxel_sfx_tick: u32,
    /// M150: last simulation tick whose dynamic hazard SFX edge fired, so at
    /// most one cue sounds per tick and Undo/Redo never misfire stale cues.
    last_dynamic_sfx_tick: u32,
    /// M138: per-tile trap state at the previous frame, for activation transitions.
    prev_trap_states: std::collections::HashMap<voxel::TileCoord, TrapState>,
    fps_cap: u32,
    next_frame: Instant,
    /// M141: background terrain generation + solver evaluation, polled per frame.
    pending_load: Option<PendingLoad>,
}

impl State {
    fn new(event_loop: &ActiveEventLoop, config: Config) -> Self {
        let window = event_loop.create_window(WindowAttributes::default().with_title("Lost Bots").with_inner_size(LogicalSize::new(1280.0, 720.0))).expect("create window");
        let gpu = gpu::Gpu::windowed(event_loop, &window);
        let size = window.inner_size();
        if let Some(surface) = &gpu.surface {
            let caps = surface.get_capabilities(&gpu.adapter);
            let format = gpu::select_surface_format(&caps);
            surface.configure(&gpu.device, &wgpu::SurfaceConfiguration {
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT, format, width: size.width.max(1), height: size.height.max(1),
                present_mode: select_present_mode(&caps), alpha_mode: caps.alpha_modes[0], view_formats: vec![], desired_maximum_frame_latency: 2, color_space: wgpu::SurfaceColorSpace::Auto,
            });
        }
        window.request_redraw();
        let renderer = render::Renderer::new(&gpu);
        let level = generate_level(config.planet, config.seed);
        let mut camera = OrbitCamera::default();
        camera.set_focus_dir(voxel::tile_normal(level.pod_tile));
        // M143: keep the starting level for instant replay resets.
        let initial_level = level.clone();
        let sim = GameSim::new(level);
        let last_open_gates = sim.level.gates.iter().filter(|gate| gate.open).count();
        let last_traps = sim.level.traps.len();
        let last_bombs = sim.bots.iter().filter(|bot| bot.bomb_ticks.is_some()).count();
        let last_teleports = sim.teleports_used;
        let solver = sim::solver::AutoSolver::new(&sim.level);
        Self { window, gpu, renderer, sim, initial_level, replay_player: None, undo_stack: std::collections::VecDeque::new(), redo_stack: std::collections::VecDeque::new(), solver, auto_solve: true, free_camera: false, camera, hud: Hud::default(), progress: sim::Progress::load(), audio: Audio::new(), config,
            redirects: Default::default(), selected: 0, scanner_until: 0, accumulator: 0.0, previous: Instant::now(), egui_input: Default::default(),
            last_cursor_pos: egui::Pos2::ZERO, drag: None, lmb_press: None, lmb_dragged: false, keys: Default::default(), status_sounded: false, last_saved: 0, last_spawned: 1, last_dead: 0,
            last_open_gates, last_traps, last_bombs, last_teleports, fps_cap: 60, next_frame: Instant::now(),
            last_voxel_sfx_tick: 0, last_dynamic_sfx_tick: 0, prev_trap_states: Default::default(), pending_load: None }
    }

    fn reset(&mut self, next: bool) {
        if next { self.config.planet = self.config.planet.saturating_add(1).max(1); }
        self.begin_warp(self.config.planet, self.config.seed);
    }

    /// M141: spawn the background generate+solve worker and flip on the warp
    /// overlay. The winit thread never blocks on terrain generation or the
    /// six-policy solver evaluation; a newer click simply replaces the pending
    /// load, cleanly superseding whatever is still in flight.
    fn begin_warp(&mut self, planet: u32, seed: u64) {
        self.renderer.reset_temporal_history();
        self.camera.set_cinematic(false);
        self.camera.auto_orbit = false;
        self.undo_stack.clear();
        self.redo_stack.clear();
        self.free_camera = false;
        self.hud.auto_status.clear();
        // M143: a fresh warp ends any active replay.
        self.replay_player = None;
        self.hud.replay_status.clear();
        // M144: a fresh warp also clears the debrief replay code row.
        self.hud.debrief_replay_code.clear();
        self.hud.replay_copied = false;
        self.hud.seed = seed;
        self.hud.loading_text.clear();
        self.hud.loading_elapsed = 0.0;
        self.redirects.clear();
        self.selected = 0;
        self.scanner_until = 0;
        self.hud.scanner_text.clear();
        self.accumulator = 0.0;
        self.previous = Instant::now();
        self.status_sounded = false;
        self.last_saved = 0;
        self.last_spawned = 1;
        self.last_dead = 0;
        self.last_voxel_sfx_tick = 0;
        self.last_dynamic_sfx_tick = 0;
        self.prev_trap_states.clear();
        let (tx, rx) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            let level = generate_level(planet, seed);
            let solver = sim::solver::AutoSolver::new(&level);
            let _ = tx.send((level, solver));
        });
        self.pending_load = Some(PendingLoad { planet, seed, started: Instant::now(), rx });
    }

    /// M141: apply a freshly generated level and solver on the winit thread.
    fn apply_loaded(&mut self, level: sim::Level, solver: sim::solver::AutoSolver) {
        self.camera.set_focus_dir(voxel::tile_normal(level.pod_tile));
        // M143: remember the starting level so [WATCH REPLAY] is instant.
        self.initial_level = level.clone();
        self.sim = GameSim::new(level);
        self.replay_player = None;
        self.hud.replay_status.clear();
        self.solver = solver;
        self.last_open_gates = self.sim.level.gates.iter().filter(|gate| gate.open).count();
        self.last_traps = self.sim.level.traps.len();
        self.last_bombs = self.sim.bots.iter().filter(|bot| bot.bomb_ticks.is_some()).count();
        self.last_teleports = self.sim.teleports_used;
        self.hud.loading_text.clear();
        self.hud.loading_elapsed = 0.0;
        self.pending_load = None;
    }

    /// M141: non-blocking poll of the background warp worker at frame start.
    fn poll_pending_load(&mut self) {
        let Some(load) = self.pending_load.take() else { return; };
        match load.rx.try_recv() {
            Ok((level, solver)) => self.apply_loaded(level, solver),
            Err(std::sync::mpsc::TryRecvError::Empty) => self.pending_load = Some(load),
            // Worker died (panic): fall back to a synchronous load so the game
            // never stalls on an empty receiver.
            Err(std::sync::mpsc::TryRecvError::Disconnected) => {
                let level = generate_level(load.planet, load.seed);
                let solver = sim::solver::AutoSolver::new(&level);
                self.apply_loaded(level, solver);
            }
        }
    }

    fn action(&mut self, action: HudAction) {
        match action {
            HudAction::Speed(speed) => self.config.speed = speed,
            HudAction::Skill(skill) => {
                // M143: taking manual control exits an active replay cleanly.
                self.replay_player = None;
                let snapshot = self.sim.clone();
                if self.sim.assign_skill(self.selected, skill) {
                    self.push_undo(snapshot);
                    self.hud.selected_skill = skill;
                    self.sound(match skill {
                        SkillKind::Blocker => Sfx::Block,
                        SkillKind::Builder => Sfx::Build,
                        SkillKind::Basher => Sfx::Bash,
                        SkillKind::Digger | SkillKind::Miner => Sfx::Dig,
                        SkillKind::Climber => Sfx::Climb,
                        SkillKind::Floater => Sfx::Float,
                        SkillKind::Bomber => Sfx::Deploy,
                    });
                }
            }
            HudAction::Undo => {
                if let Some(snapshot) = self.undo_stack.pop_back() {
                    // M142: stash the current sim on the redo stack (capped at
                    // UNDO_STACK_MAX) before restoring the snapshot.
                    self.redo_stack.push_back(self.sim.clone());
                    while self.redo_stack.len() > UNDO_STACK_MAX { self.redo_stack.pop_front(); }
                    self.sim = snapshot;
                    self.renderer.reset_temporal_history();
                    self.sync_audio_counters_from_sim();
                    self.sound(Sfx::AutoToggle);
                }
            }
            HudAction::Redo => {
                // M142: restore the most recently undone snapshot; the current
                // sim becomes undoable again without clearing remaining redo entries.
                if let Some(snapshot) = self.redo_stack.pop_back() {
                    self.undo_stack.push_back(self.sim.clone());
                    while self.undo_stack.len() > UNDO_STACK_MAX { self.undo_stack.pop_front(); }
                    self.sim = snapshot;
                    self.renderer.reset_temporal_history();
                    self.sync_audio_counters_from_sim();
                    self.sound(Sfx::AutoToggle);
                }
            }
            HudAction::StepTick => {
                // M142: pause and advance exactly one deterministic tick.
                self.config.speed = 0.0;
                self.accumulator = 0.0;
                if self.pending_load.is_none() && self.sim.status == GameStatus::Running {
                    self.step_one_tick();
                }
                self.sound(Sfx::AutoToggle);
            }
            HudAction::SelectBot(id) => {
                // M142: roster pill click selects the bot and focuses the camera.
                if let Some(bot) = self.sim.bot(id) {
                    self.selected = bot.id;
                    self.free_camera = false;
                    self.camera.glide_to_dir(bot.tile.normal());
                    self.sound(Sfx::AutoToggle);
                }
            }
            HudAction::Scanner => {
                if let Some(ping) = self.sim.ping() {
                    self.scanner_until = self.sim.tick + render::entities::SCANNER_DURATION_TICKS;
                    self.hud.scanner_text = render::hud::scanner_text(ping);
                    self.sound(Sfx::Scanner);
                }
            }
            HudAction::Cutaway => {
                self.sim.level.world.cutaway_mode = self.sim.level.world.cutaway_mode.next();
                self.renderer.reset_temporal_history();
            }
            HudAction::ToggleMute => {
                self.hud.muted = !self.hud.muted;
                if let Some(audio) = &self.audio {
                    audio.set_muted(self.hud.muted);
                }
                if !self.hud.muted {
                    self.sound(Sfx::AutoToggle);
                }
            }
            HudAction::ToggleHud => {
                self.hud.hidden = !self.hud.hidden;
                self.sound(Sfx::AutoToggle);
            }
            HudAction::CycleSunMode => {
                self.renderer.sun_mode = match self.renderer.sun_mode {
                    render::SunMode::Day => render::SunMode::Sunset,
                    render::SunMode::Sunset => render::SunMode::Orbit,
                    render::SunMode::Orbit => render::SunMode::Day,
                };
                self.renderer.reset_temporal_history();
                self.sound(Sfx::AutoToggle);
            }
            HudAction::ToggleRayTracing => {
                let enabled = !self.renderer.ray_tracing_enabled();
                self.renderer.set_ray_tracing(enabled);
                self.hud.ray_tracing = enabled;
                self.sound(Sfx::AutoToggle);
            }
            HudAction::Redirect(redirect) => {
                // M143: a manual redirect also exits an active replay.
                self.replay_player = None;
                self.hud.redirect = redirect;
                self.sim.set_blocker_redirect(self.selected, redirect);
                self.redirects.insert(self.selected, redirect);
            }
            HudAction::PrevPlanet => {
                self.config.planet = self.config.planet.saturating_sub(1).max(1);
                self.reset(false);
                self.sound(Sfx::AutoToggle);
            }
            HudAction::NextPlanet => {
                self.reset(true);
                self.sound(Sfx::AutoToggle);
            }
            HudAction::NextSeed => {
                self.config.seed = self.config.seed.wrapping_add(1);
                self.reset(false);
            }
            HudAction::Retry => self.reset(false),
            HudAction::ToggleAutoSolve => {
                self.auto_solve = !self.auto_solve;
                if self.auto_solve {
                    self.solver.replan_from_sim(&self.sim);
                }
                self.camera.set_cinematic(self.auto_solve);
                self.free_camera = false;
                self.sound(Sfx::AutoToggle);
            }
            HudAction::ToggleRoutePreview => {
                self.hud.show_route = !self.hud.show_route;
                self.sound(Sfx::AutoToggle);
            }
            HudAction::ToggleHelp => {
                self.hud.show_help = !self.hud.show_help;
                self.sound(Sfx::AutoToggle);
            }
            HudAction::ToggleStarChart => {
                self.hud.show_star_chart = !self.hud.show_star_chart;
                self.sound(Sfx::AutoToggle);
            }
            HudAction::SelectPlanet(planet) => {
                self.config.planet = planet.clamp(1, 12);
                self.hud.show_star_chart = false;
                self.reset(false);
                self.sound(Sfx::AutoToggle);
            }
            HudAction::CycleFpsCap => {
                self.fps_cap = match self.fps_cap {
                    60 => 120,
                    120 => 0,
                    _ => 60,
                };
                self.next_frame = Instant::now();
                self.sound(Sfx::AutoToggle);
            }
            // M143: instant deterministic replay of the recorded mission from
            // the debrief card; no terrain generation or solver rerun needed.
            HudAction::WatchReplay => {
                let log = sim::ReplayLog {
                    planet: self.config.planet,
                    seed: self.config.seed,
                    end_tick: self.sim.tick,
                    events: self.sim.replay_events.clone(),
                };
                self.sim = GameSim::new(self.initial_level.clone());
                self.undo_stack.clear();
                self.redo_stack.clear();
                self.redirects.clear();
                self.selected = 0;
                self.scanner_until = 0;
                self.auto_solve = false;
                self.hud.auto_solve = false;
                self.config.speed = 1.0;
                self.replay_player = Some(sim::ReplayPlayer::new(log));
                self.renderer.reset_temporal_history();
                self.sync_audio_counters_from_sim();
                self.sound(Sfx::AutoToggle);
            }
            HudAction::StopReplay => {
                self.replay_player = None;
                self.hud.replay_status.clear();
                self.sound(Sfx::AutoToggle);
            }
        }
    }

    fn sound(&self, sound: Sfx) { if let Some(audio) = &self.audio { audio.play(sound); } }

    fn key(&mut self, key: KeyCode) {
        match key {
            KeyCode::F1 => self.action(HudAction::ToggleHelp),
            KeyCode::Escape if self.hud.show_help => {
                self.hud.show_help = false;
                self.sound(Sfx::AutoToggle);
            }
            KeyCode::Escape if self.hud.show_star_chart => {
                self.hud.show_star_chart = false;
                self.sound(Sfx::AutoToggle);
            }
            KeyCode::Digit1 | KeyCode::Digit2 | KeyCode::Digit3 | KeyCode::Digit4 | KeyCode::Digit5 | KeyCode::Digit6 | KeyCode::Digit7 | KeyCode::Digit8 => {
                let index = (key as u8 - KeyCode::Digit1 as u8) as usize;
                if let Some(skill) = SkillKind::ALL.get(index) { self.action(HudAction::Skill(*skill)); }
            }
            KeyCode::KeyP => self.action(HudAction::Scanner),
            KeyCode::KeyO => self.action(HudAction::ToggleAutoSolve),
            KeyCode::KeyT => self.action(HudAction::ToggleRoutePreview),
            KeyCode::KeyL => self.action(HudAction::CycleSunMode),
            KeyCode::KeyY => self.action(HudAction::ToggleRayTracing),
            KeyCode::KeyU => {
                let ss = self.renderer.toggle_supersample();
                self.sound(Sfx::AutoToggle);
                self.hud.scanner_text = format!("SUPERSAMPLE {ss}X");
                self.scanner_until = self.sim.tick + render::entities::SCANNER_DURATION_TICKS;
            }
            KeyCode::F12 => {
                let filename = format!("screenshots/lost_bots_p{}_s{}_t{}.png", self.config.planet, self.config.seed, self.sim.tick);
                let size = self.window.inner_size();
                let blocker_redirects = self.sim.blocker_redirects().clone();
                let route_preview = if self.auto_solve && self.hud.show_route { self.solver.route_tiles() } else { Vec::new() };
                let skill_preview = if self.auto_solve && self.hud.show_route { self.solver.pending_skill_tiles() } else { Vec::new() };
                let frame_alpha = effective_frame_alpha(self.accumulator, self.sim.status);
                let blueprint = self.blueprint_tiles();
                match self.renderer.capture_png(&mut self.sim, &route_preview, &skill_preview, &blueprint, &self.camera, &blocker_redirects, self.scanner_until, self.selected, frame_alpha, [size.width, size.height], std::path::Path::new(&filename)) {
                    Ok(()) => {
                        self.sound(Sfx::Shutter);
                        self.hud.scanner_text = format!("SAVED {filename}");
                    }
                    Err(error) => {
                        eprintln!("[capture] {filename}: {error}");
                        self.hud.scanner_text = "CAPTURE FAILED".to_string();
                    }
                }
            }
            KeyCode::KeyF | KeyCode::Home => {
                self.free_camera = true;
                self.camera.zoom_preset(render::camera::PRESET_SURFACE);
                self.camera.glide_to_dir(self.sim.level.pod_tile.normal());
            }
            KeyCode::KeyC => {
                self.free_camera = true;
                if let Some(bot) = self.sim.bot(self.selected) {
                    self.camera.zoom_preset(render::camera::PRESET_SURFACE);
                    self.camera.glide_to_dir(bot.tile.normal());
                }
            }
            KeyCode::KeyV if self.sim.level.revealed.contains(&self.sim.level.ship_tile) => {
                self.free_camera = true;
                self.camera.zoom_preset(render::camera::PRESET_SURFACE);
                self.camera.glide_to_dir(self.sim.level.ship_tile.normal());
            }
            KeyCode::KeyX => self.action(HudAction::Cutaway),
            KeyCode::KeyM => self.action(HudAction::ToggleMute),
            KeyCode::KeyZ => {
                // M142: Shift+Z redoes the most recently undone snapshot.
                if self.keys.contains(&KeyCode::ShiftLeft) || self.keys.contains(&KeyCode::ShiftRight) {
                    self.action(HudAction::Redo);
                } else {
                    self.action(HudAction::Undo);
                }
            }
            KeyCode::Period => self.action(HudAction::StepTick),
            KeyCode::KeyH => self.action(HudAction::ToggleHud),
            KeyCode::KeyR => self.action(HudAction::Retry),
            KeyCode::KeyN => self.action(HudAction::ToggleStarChart),
            KeyCode::BracketRight => self.action(HudAction::NextPlanet),
            KeyCode::BracketLeft => self.action(HudAction::PrevPlanet),
            KeyCode::Tab => {
                if let Some(bot) = self.sim.bots.iter().find(|b| b.id > self.selected && b.alive()).or_else(|| self.sim.bots.iter().find(|b| b.alive()))
                    && bot.id != self.selected
                {
                    self.selected = bot.id;
                    self.sound(Sfx::AutoToggle);
                    if !self.free_camera {
                        self.camera.glide_to_dir(bot.tile.normal());
                    }
                }
            }
            KeyCode::Minus | KeyCode::NumpadSubtract => self.config.speed = 1.0,
            KeyCode::Equal | KeyCode::NumpadAdd => self.config.speed = 10.0,
            KeyCode::Space => self.config.speed = if self.config.speed > 0.0 { 0.0 } else { 1.0 },
            KeyCode::KeyG => {
                self.free_camera = true;
                self.camera.toggle_globe_view();
                self.sound(Sfx::AutoToggle);
            }
            KeyCode::KeyK => {
                self.free_camera = true;
                self.camera.toggle_auto_orbit();
                self.scanner_until = self.sim.tick + render::entities::SCANNER_DURATION_TICKS;
                self.hud.scanner_text = if self.camera.auto_orbit { "AUTO-ORBIT ON" } else { "AUTO-ORBIT OFF" }.to_string();
                self.sound(Sfx::AutoToggle);
            }
            _ => {}
        }
    }

    fn pick_bot(&self, position: winit::dpi::PhysicalPosition<f64>) -> Option<u64> {
        let size = self.window.inner_size();
        let aspect = size.width as f32 / size.height.max(1) as f32;
        let click = glam::Vec2::new(position.x as f32, position.y as f32);
        let alpha = effective_frame_alpha(self.accumulator, self.sim.status);
        self.sim.bots.iter()
            .filter(|bot| matches!(bot.state, crate::sim::BotState::Marching | crate::sim::BotState::Falling))
            .filter_map(|bot| {
                let point = render::entities::bot_position(&self.sim.level.world, bot, alpha);
                let screen = self.camera.project(point, aspect, [size.width, size.height])?;
                let distance = (screen - click).length();
                (distance <= 24.0).then_some((bot.id, distance))
            })
            .min_by(|a, b| a.1.total_cmp(&b.1))
            .map(|(id, _)| id)
    }

    /// Blueprint tiles for the live 3D skill preview: shown when playing manually or paused.
    fn blueprint_tiles(&self) -> Vec<(voxel::TileCoord, SkillKind)> {
        if self.auto_solve && self.config.speed > 0.0 { return Vec::new(); }
        sim::preview_skill_tiles(&self.sim, self.selected, self.hud.selected_skill)
            .into_iter()
            .map(|tile| (tile, self.hud.selected_skill))
            .collect()
    }

    fn push_undo(&mut self, snapshot: GameSim) {
        self.undo_stack.push_back(snapshot);
        while self.undo_stack.len() > UNDO_STACK_MAX { self.undo_stack.pop_front(); }
        // M142: a fresh manual skill assignment invalidates the redo branch.
        self.redo_stack.clear();
    }

    /// M142: resync every SFX edge-trigger counter from the restored sim so
    /// Undo/Redo never misfire stale sounds (voxel events, traps, gates,
    /// teleports, spawns, rescues, deaths and win/loss banners).
    fn sync_audio_counters_from_sim(&mut self) {
        self.accumulator = 0.0;
        self.status_sounded = self.sim.status != GameStatus::Running;
        self.last_saved = self.sim.saved;
        self.last_spawned = self.sim.spawned;
        self.last_dead = self.sim.bots.iter().filter(|bot| !bot.alive()).count();
        self.last_open_gates = self.sim.level.gates.iter().filter(|gate| gate.open).count();
        self.last_traps = self.sim.level.traps.len();
        self.last_bombs = self.sim.bots.iter().filter(|bot| bot.bomb_ticks.is_some()).count();
        self.last_teleports = self.sim.teleports_used;
        self.last_voxel_sfx_tick = self.sim.tick.saturating_add(1);
        // M150: pin the dynamic SFX edge to the restored tick so Undo/Redo and
        // replay resets never re-fire a stale hazard cue on the same tick.
        self.last_dynamic_sfx_tick = self.sim.tick;
        self.prev_trap_states.clear();
        for (&tile, trap) in &self.sim.level.traps {
            if self.sim.level.revealed.contains(&tile) {
                self.prev_trap_states.insert(tile, trap.state(self.sim.tick));
            }
        }
    }

    /// M142: run exactly one deterministic simulation tick (auto-solver step
    /// plus `sim.tick()`); shared by the fixed-accumulator loop and the
    /// Step-Tick manual control so both paths stay identical.
    fn step_one_tick(&mut self) {
        // M143: while a replay is active the recorded events drive the sim;
        // the solver never runs during playback.
        if let Some(player) = self.replay_player.as_mut() {
            if self.sim.status == GameStatus::Running {
                let applied = player.apply_due_events(&mut self.sim);
                if !applied.is_empty() {
                    self.sound(Sfx::Skill);
                }
            }
            self.sim.tick();
            return;
        }
        if self.auto_solve && self.sim.status == GameStatus::Running
            && let Some(msg) = self.solver.step(&mut self.sim)
        {
            self.hud.auto_status = msg;
            self.sound(Sfx::Skill);
        }
        self.sim.tick();
    }

    /// Raycast the cursor through the planet and store the hovered tile's tooltip.
    fn update_hover(&mut self) {
        if self.renderer.egui_ctx.egui_wants_pointer_input() {
            self.hud.hover_text.clear();
            return;
        }
        let size = self.window.inner_size();
        if size.width == 0 || size.height == 0 { return; }
        let scale = self.window.scale_factor();
        let px = self.last_cursor_pos.x as f64 * scale;
        let py = self.last_cursor_pos.y as f64 * scale;
        let aspect = size.width as f32 / size.height as f32;
        let inv = self.camera.view_proj(aspect).inverse();
        let ndc_x = px / size.width as f64 * 2.0 - 1.0;
        let ndc_y = 1.0 - py / size.height as f64 * 2.0;
        let near = inv * glam::Vec4::new(ndc_x as f32, ndc_y as f32, 0.0, 1.0);
        let far = inv * glam::Vec4::new(ndc_x as f32, ndc_y as f32, 1.0, 1.0);
        if near.w <= 0.0 || far.w <= 0.0 {
            self.hud.hover_text.clear();
            return;
        }
        let dir = (far.truncate() / far.w - near.truncate() / near.w).normalize();
        self.hud.hover_text = match voxel::raycast::raycast(&self.sim.level.world, self.camera.eye(), dir, 2400.0) {
            Some(hit) => sim::inspect_tile_text(&self.sim, hit.tile),
            None => String::new(),
        };
    }

    fn frame(&mut self) {
        let now = Instant::now();
        let dt = (now - self.previous).as_secs_f32().min(0.1);
        self.previous = now;
        let fps_dt = dt.clamp(0.001, 0.5);
        self.hud.fps += 0.12 * (1.0 / fps_dt - self.hud.fps);
        // M141: pick up any finished background warp before simulating, then
        // refresh the animated overlay while a load is still in flight.
        self.poll_pending_load();
        if let Some(load) = &self.pending_load {
            let elapsed = load.started.elapsed().as_secs_f32();
            self.hud.loading_text = format!("WARPING TO PLANET #{} ({})  [{:.1}s]", load.planet, sim::Level::difficulty(load.planet), elapsed);
            self.hud.loading_elapsed = elapsed;
        }
        self.camera.tick(dt);
        let pan = ((self.keys.contains(&KeyCode::KeyD)) as i32 - (self.keys.contains(&KeyCode::KeyA)) as i32,
            (self.keys.contains(&KeyCode::KeyW)) as i32 - (self.keys.contains(&KeyCode::KeyS)) as i32);
        if pan != (0, 0) {
            self.free_camera = true;
            self.camera.pan(pan.1 as f32, pan.0 as f32, dt);
        }
        if cinematic_camera_enabled(self.auto_solve, self.free_camera) && self.drag.is_none() && pan == (0, 0) {
            if self.sim.status == GameStatus::Won {
                self.camera.cinematic_glide_to_dir(self.sim.level.ship_tile.normal());
            } else if let Some(lead) = self.sim.bots.iter().find(|bot| bot.alive()) {
                self.camera.cinematic_glide_to_dir(lead.tile.normal());
            }
        }
        // M141: freeze simulation ticks and event sounds while warping so the
        // old planet stays perfectly still under the overlay; camera orbit and
        // pan keep gliding above for smooth 60 FPS rendering.
        if self.pending_load.is_none() {
            if self.sim.status == GameStatus::Running {
                self.accumulator += dt * self.config.speed * TICKS_PER_SECOND as f32;
                while self.accumulator >= 1.0 && self.sim.status == GameStatus::Running {
                    self.accumulator -= 1.0;
                    self.step_one_tick();
                }
            }
            if self.sim.status != GameStatus::Running {
                // Hold interpolation cleanly at the completed tick so bots
                // never rubber-band/stagger while the Mission Debrief is open.
                self.accumulator = 1.0;
            }
            let open_gates = self.sim.level.gates.iter().filter(|gate| gate.open).count();
            if open_gates > self.last_open_gates {
                self.sound(Sfx::GateOpen);
            }
            self.last_open_gates = open_gates;
            let traps = self.sim.level.traps.len();
            let bombs = self.sim.bots.iter().filter(|bot| bot.bomb_ticks.is_some()).count();
            if traps < self.last_traps || bombs < self.last_bombs {
                self.sound(Sfx::BombDetonate);
            }
            self.last_traps = traps;
            self.last_bombs = bombs;
            if self.sim.teleports_used > self.last_teleports {
                self.sound(Sfx::Teleport);
            }
            self.last_teleports = self.sim.teleports_used;
            // M138: voxel engineering SFX, deduplicated by simulation tick so each
            // retained event only sounds once across frames.
            for event in &self.sim.level.voxel_events {
                if event.tick < self.last_voxel_sfx_tick {
                    continue;
                }
                self.sound(voxel_event_sound(event.kind));
            }
            self.last_voxel_sfx_tick = self.sim.tick.saturating_add(1);
            // M138: trap activation SFX on Safe/Warning -> Active transitions,
            // throttled to at most one trap sound per simulation tick.
            let mut trap_sounded = false;
            for (&tile, trap) in &self.sim.level.traps {
                if !self.sim.level.revealed.contains(&tile) {
                    continue;
                }
                let state = trap.state(self.sim.tick);
                let previous = self.prev_trap_states.insert(tile, state);
                if state != TrapState::Active || previous == Some(TrapState::Active) || trap_sounded {
                    continue;
                }
                if let Some(sound) = trap_activation_sound(trap.hazard) {
                    self.sound(sound);
                    trap_sounded = true;
                }
            }
            self.prev_trap_states.retain(|tile, _| self.sim.level.traps.contains_key(tile));
            // M150: edge-triggered dynamic hazard SFX on revealed tiles, gated
            // to at most one cue per simulation tick.
            if self.sim.tick != self.last_dynamic_sfx_tick
                && let Some(sound) = dynamic_hazard_sfx(&self.sim)
            {
                self.sound(sound);
                self.last_dynamic_sfx_tick = self.sim.tick;
            }
            if self.sim.spawned > self.last_spawned { self.sound(Sfx::Deploy); self.last_spawned = self.sim.spawned; }
            if self.sim.saved > self.last_saved { self.sound(Sfx::Rescue); self.last_saved = self.sim.saved; }
            let dead = self.sim.bots.iter().filter(|b| !b.alive()).count();
            if dead > self.last_dead { self.sound(Sfx::BotLost); self.last_dead = dead; }
            if !self.status_sounded && self.sim.status != GameStatus::Running {
                if self.sim.status == GameStatus::Won {
                    // M139 medals: 0-loss clear and fewest distinct skills used.
                    let lost = self.sim.bots.iter().filter(|b| matches!(b.state, crate::sim::BotState::Splatted | crate::sim::BotState::LostToHazard)).count();
                    // M144: persist the winning run's compact LB1 replay code.
                    let replay_code = sim::ReplayLog {
                        planet: self.config.planet,
                        seed: self.config.seed,
                        end_tick: self.sim.tick,
                        events: self.sim.replay_events.clone(),
                    }.encode_ascii();
                    self.progress.record_win_with_replay(self.config.planet, self.sim.victory_stars(), self.sim.saved, lost == 0, self.sim.skills_used(), Some(replay_code));
                }
                self.sound(if self.sim.status == GameStatus::Won { Sfx::Win } else { Sfx::Loss });
                self.status_sounded = true;
            }
            // M144: keep the debrief replay code in sync with the finished run;
            // a fresh mission clears it along with the copied flag.
            if self.sim.status != GameStatus::Running {
                if self.hud.debrief_replay_code.is_empty() {
                    self.hud.debrief_replay_code = sim::ReplayLog {
                        planet: self.config.planet,
                        seed: self.config.seed,
                        end_tick: self.sim.tick,
                        events: self.sim.replay_events.clone(),
                    }.encode_ascii();
                }
            } else {
                self.hud.debrief_replay_code.clear();
                self.hud.replay_copied = false;
            }
        }
        self.window.request_redraw();
    }
}

impl ApplicationHandler for State {
    fn resumed(&mut self, _event_loop: &ActiveEventLoop) {}

    fn window_event(&mut self, event_loop: &ActiveEventLoop, _id: WindowId, event: WindowEvent) {
        let scale = self.window.scale_factor() as f32;
        match &event {
            WindowEvent::CursorMoved { position, .. } => {
                let pos = egui::Pos2::new(position.x as f32 / scale, position.y as f32 / scale);
                self.last_cursor_pos = pos;
                self.egui_input.events.push(egui::Event::PointerMoved(pos));
            }
            WindowEvent::MouseInput { state, button, .. } => self.egui_input.events.push(egui::Event::PointerButton {
                pos: self.last_cursor_pos,
                button: match button { MouseButton::Left => egui::PointerButton::Primary, MouseButton::Right => egui::PointerButton::Secondary, MouseButton::Middle => egui::PointerButton::Middle, MouseButton::Back => egui::PointerButton::Extra1, MouseButton::Forward => egui::PointerButton::Extra2, MouseButton::Other(_) => egui::PointerButton::Primary },
                pressed: *state == ElementState::Pressed, modifiers: Default::default(),
            }),
            _ => {}
        }
        match event {
            WindowEvent::CloseRequested => event_loop.exit(),
            WindowEvent::Resized(size) => {
                if let Some(surface) = &self.gpu.surface {
                    let caps = surface.get_capabilities(&self.gpu.adapter);
                    surface.configure(&self.gpu.device, &wgpu::SurfaceConfiguration { usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
                        format: gpu::select_surface_format(&caps), width: size.width.max(1), height: size.height.max(1), present_mode: select_present_mode(&caps),
                        alpha_mode: caps.alpha_modes[0], view_formats: vec![], desired_maximum_frame_latency: 2, color_space: wgpu::SurfaceColorSpace::Auto });
                }
                self.window.request_redraw();
            }
            WindowEvent::KeyboardInput { event, .. } => {
                if let PhysicalKey::Code(key) = event.physical_key {
                    if event.state == ElementState::Pressed && !event.repeat { self.key(key); }
                    if event.state == ElementState::Pressed { self.keys.insert(key); } else { self.keys.remove(&key); }
                }
            }
            WindowEvent::MouseInput { state: ElementState::Pressed, button: MouseButton::Left, .. } => {
                self.lmb_press = None;
                self.lmb_dragged = false;
                if !self.renderer.egui_ctx.egui_wants_pointer_input() {
                    let position = winit::dpi::PhysicalPosition::new(self.last_cursor_pos.x as f64 * self.window.scale_factor(), self.last_cursor_pos.y as f64 * self.window.scale_factor());
                    self.lmb_press = Some((position.x, position.y, position.x, position.y));
                }
            }
            WindowEvent::MouseInput { state: ElementState::Released, button: MouseButton::Left, .. } => {
                if self.lmb_press.take().is_some() {
                    let dragged = self.lmb_dragged;
                    self.lmb_dragged = false;
                    if !dragged && !self.renderer.egui_ctx.egui_wants_pointer_input() {
                        let position = winit::dpi::PhysicalPosition::new(self.last_cursor_pos.x as f64 * self.window.scale_factor(), self.last_cursor_pos.y as f64 * self.window.scale_factor());
                        if let Some(id) = self.pick_bot(position) {
                            self.selected = id;
                            if self.sim.bot(id).is_some_and(|bot| bot.skills.contains(&SkillKind::Blocker)) {
                                let redirect = self.redirects.get(&id).copied().unwrap_or(self.hud.redirect).next();
                                self.action(HudAction::Redirect(redirect));
                            } else {
                                self.action(HudAction::Skill(self.hud.selected_skill));
                            }
                        }
                    }
                }
            }
            WindowEvent::MouseInput { state, button: button @ (MouseButton::Right | MouseButton::Middle), .. } => {
                self.drag = (state == ElementState::Pressed).then_some((button, 0.0, 0.0));
            }
            WindowEvent::CursorMoved { position, .. } => {
                if let Some((press_x, press_y, last_x, last_y)) = self.lmb_press {
                    self.lmb_press = Some((press_x, press_y, position.x, position.y));
                    self.lmb_dragged = self.lmb_dragged || (position.x - press_x).hypot(position.y - press_y) >= 5.0;
                    if self.lmb_dragged {
                        self.free_camera = true;
                        self.camera.orbit((position.x - last_x) as f32, (position.y - last_y) as f32);
                    }
                }
                if let Some((_, x, y)) = self.drag {
                    self.free_camera = true;
                    self.drag = Some((MouseButton::Right, position.x, position.y));
                    if x != 0.0 || y != 0.0 { self.camera.orbit((position.x - x) as f32, (position.y - y) as f32); }
                }
                self.update_hover();
            }
            WindowEvent::MouseWheel { delta, .. } => {
                if !self.renderer.egui_ctx.egui_wants_pointer_input() {
                    let scroll = match delta {
                        winit::event::MouseScrollDelta::LineDelta(_, y) => y * 75.0,
                        winit::event::MouseScrollDelta::PixelDelta(pos) => pos.y as f32 * 2.0,
                    };
                    if scroll.abs() > 0.0 {
                        self.free_camera = true;
                        self.camera.zoom(scroll);
                    }
                }
            }
            WindowEvent::RedrawRequested => {
                let size = self.window.inner_size();
                if size.width == 0 || size.height == 0 { return; }
                let scale = self.window.scale_factor() as f32;
                let egui_ctx = self.renderer.egui_ctx.clone();
                let mut input = std::mem::take(&mut self.egui_input);
                input.screen_rect = Some(egui::Rect::from_min_size(egui::Pos2::ZERO, egui::vec2(size.width as f32 / scale, size.height as f32 / scale)));
                let raw = egui_ctx.run_ui(input, |ui| {
                    self.hud.selected_id = self.selected;
                    self.hud.planet = self.config.planet;
                    self.hud.seed = self.config.seed;
                    self.hud.best_stars = self.progress.best(self.config.planet).stars;
                    self.hud.speed = self.config.speed;
                    self.hud.cutaway = match self.sim.level.world.cutaway_mode { crate::voxel::CutawayMode::Off => "OFF", crate::voxel::CutawayMode::Crust => "CRUST", crate::voxel::CutawayMode::Mantle => "MANTLE", crate::voxel::CutawayMode::CoreXRay => "X-RAY" };
                    self.hud.auto_solve = self.auto_solve;
                    self.hud.sun_mode = self.renderer.sun_mode;
                    self.hud.ray_tracing = self.renderer.ray_tracing_enabled();
                    self.hud.difficulty = sim::Level::difficulty(self.config.planet);
                    // M139: refresh the Galactic Star-Chart rows (planets 1..=12).
                    // Theme mirrors voxel::gen::generate_level's planet->biome mapping.
                    self.hud.star_chart = (1..=12).map(|planet| {
                        let best = self.progress.best(planet);
                        StarChartEntry { planet, theme_name: voxel::PlanetTheme::ALL[(planet - 1) as usize % voxel::PlanetTheme::ALL.len()].name(), difficulty: sim::Level::difficulty(planet), stars: best.stars, zero_casualty: best.zero_casualty, best_skills: best.best_skills, par_skills: planet_par_skills(planet), has_replay: best.best_replay.is_some() }
                    }).collect();
                    self.hud.fps_cap = self.fps_cap;
                    // M143: live strictly-ASCII replay status banner sync.
                    self.hud.replay_status = self.replay_player.as_ref().map(|player| player.status_text(self.sim.tick)).unwrap_or_default();
                    let actions = render::hud::draw(ui, &self.sim, &mut self.hud);
                    for action in actions { self.action(action); }
                });
                for (id, deltas) in &raw.textures_delta.set {
                    for delta in deltas {
                        self.renderer.egui_renderer.update_texture(&self.gpu.device, &self.gpu.queue, *id, delta);
                    }
                }
                let surface = self.gpu.surface.as_ref().expect("window surface");
                let frame = match surface.get_current_texture() {
                    wgpu::CurrentSurfaceTexture::Success(frame) | wgpu::CurrentSurfaceTexture::Suboptimal(frame) => frame,
                    wgpu::CurrentSurfaceTexture::Outdated | wgpu::CurrentSurfaceTexture::Lost => {
                        let caps = surface.get_capabilities(&self.gpu.adapter);
                        surface.configure(&self.gpu.device, &wgpu::SurfaceConfiguration {
                            usage: wgpu::TextureUsages::RENDER_ATTACHMENT, format: gpu::select_surface_format(&caps),
                            width: size.width, height: size.height, present_mode: select_present_mode(&caps),
                            alpha_mode: caps.alpha_modes[0], view_formats: vec![], desired_maximum_frame_latency: 2, color_space: wgpu::SurfaceColorSpace::Auto,
                        });
                        return;
                    }
                    _ => return,
                };
                let descriptor = egui_wgpu::ScreenDescriptor { size_in_pixels: [size.width, size.height], pixels_per_point: scale };
                let jobs = self.renderer.egui_ctx.tessellate(raw.shapes, scale);
                let frame_alpha = effective_frame_alpha(self.accumulator, self.sim.status);
                let blocker_redirects = self.sim.blocker_redirects().clone();
                let route_preview = if self.auto_solve && self.hud.show_route {
                    self.solver.route_tiles()
                } else {
                    Vec::new()
                };
                let skill_preview = if self.auto_solve && self.hud.show_route {
                    self.solver.pending_skill_tiles()
                } else {
                    Vec::new()
                };
                let blueprint = self.blueprint_tiles();
                self.hud.can_undo = !self.undo_stack.is_empty();
                self.hud.can_redo = !self.redo_stack.is_empty();
                self.renderer.render(&mut self.sim, &route_preview, &skill_preview, &blueprint, &self.camera, &blocker_redirects, self.scanner_until, self.selected, frame_alpha, &frame.texture.create_view(&Default::default()), [size.width, size.height], Some((jobs, descriptor)));
                self.gpu.queue.present(frame);
                for id in &raw.textures_delta.free {
                    self.renderer.egui_renderer.free_texture(id);
                }
            }
            _ => {}
        }
    }

    fn about_to_wait(&mut self, event_loop: &ActiveEventLoop) {
        if self.fps_cap > 0 {
            let now = Instant::now();
            if now < self.next_frame {
                event_loop.set_control_flow(ControlFlow::WaitUntil(self.next_frame));
                return;
            }
            let interval = Duration::from_secs_f64(1.0 / self.fps_cap as f64);
            self.next_frame = (self.next_frame + interval).max(now + Duration::from_millis(1));
            event_loop.set_control_flow(ControlFlow::WaitUntil(self.next_frame));
        } else {
            event_loop.set_control_flow(ControlFlow::Poll);
        }
        self.frame();
    }
}

struct App {
    config: Config,
    state: Option<State>,
}

impl ApplicationHandler for App {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.state.is_none() { self.state = Some(State::new(event_loop, Config { planet: self.config.planet, seed: self.config.seed, speed: self.config.speed })); }
    }
    fn window_event(&mut self, event_loop: &ActiveEventLoop, id: WindowId, event: WindowEvent) {
        if let Some(state) = &mut self.state { state.window_event(event_loop, id, event); }
    }
    fn about_to_wait(&mut self, event_loop: &ActiveEventLoop) {
        if let Some(state) = &mut self.state { state.about_to_wait(event_loop); }
    }
}

fn format_bench_timing(runs: u64, elapsed_s: f64) -> String {
    let planets_per_s = if elapsed_s > 0.0 { runs as f64 / elapsed_s } else { 0.0 };
    format!("TIMING elapsed_s={elapsed_s:.2} planets_per_s={planets_per_s:.2}")
}

/// M144: headless verification of an `LB1:...` replay code. Decodes the code,
/// replays it on a fresh deterministic sim of the same planet/seed, and returns
/// a strictly-ASCII summary line; `Ok` means the replay won, `Err` means an
/// invalid code or a non-winning run.
fn verify_replay_cli(code: &str) -> Result<String, String> {
    let log = sim::ReplayLog::decode_ascii(code)?;
    let sim = sim::replay::run_replay_on_level(generate_level(log.planet, log.seed), &log);
    let status_str = match sim.status {
        GameStatus::Won => "WON",
        GameStatus::Lost => "LOST",
        GameStatus::Running => "RUNNING",
    };
    let line = format!(
        "REPLAY {status_str} | PLANET #{} SEED {} | SAVED {}/{} | SKILLS {} | TICKS {} | STARS {}",
        log.planet,
        log.seed,
        sim.saved,
        sim.level.quota,
        sim.skills_used(),
        sim.tick,
        sim.victory_stars()
    );
    if sim.status == GameStatus::Won {
        Ok(line)
    } else {
        Err(line)
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.iter().any(|arg| arg == "--help" || arg == "-h") {
        print!("{}", cli_help_text());
        return Ok(());
    }
    if let Some(index) = args.iter().position(|arg| arg == "--bench") {
        let planets = args.get(index + 1).and_then(|value| value.parse().ok()).unwrap_or(10);
        let seeds = args.get(index + 2).and_then(|value| value.parse().ok()).unwrap_or(1);
        let start = std::time::Instant::now();
        let report = sim::solver::run_benchmark(planets, seeds);
        let elapsed_s = start.elapsed().as_secs_f64();
        print!("{}", report.format_ascii());
        println!("{}", format_bench_timing(report.runs, elapsed_s));
        std::process::exit(if report.wins == report.runs { 0 } else { 1 });
    }
    // M144: headless replay verification exits before winit ever starts.
    if let Some(index) = args.iter().position(|arg| arg == "--replay") {
        let Some(code) = args.get(index + 1) else {
            eprintln!("Usage: lost-bots --replay <LB1_CODE>");
            std::process::exit(2);
        };
        match verify_replay_cli(code) {
            Ok(line) => {
                println!("{line}");
                return Ok(());
            }
            Err(message) => {
                eprintln!("{message}");
                std::process::exit(1);
            }
        }
    }
    let config = Config::parse();
    let event_loop = EventLoop::new()?;
    event_loop.set_control_flow(ControlFlow::Poll);
    event_loop.run_app(&mut App { config, state: None })?;
    Ok(())
}

#[cfg(test)]
mod cli_tests {
    use super::{cli_help_text, format_bench_timing, verify_replay_cli, sim, GameSim, GameStatus, generate_level};

    #[test]
    fn help_is_nonempty_ascii_and_documents_core_options() {
        let help = cli_help_text();
        assert!(!help.is_empty());
        assert!(help.is_ascii());
        assert!(help.contains("--bench"));
        assert!(help.contains("--replay"));
        assert!(help.contains("LOST_BOTS_SUPERSAMPLE"));
    }

    #[test]
    fn verify_replay_cli_accepts_valid_winning_code_and_rejects_invalid() {
        let level = generate_level(1, 1);
        let mut sim = GameSim::new(level.clone());
        let mut solver = sim::solver::AutoSolver::new(&sim.level);
        while sim.status == GameStatus::Running && sim.tick < level.time_limit_ticks {
            solver.step(&mut sim);
            sim.tick();
        }
        assert_eq!(sim.status, GameStatus::Won);
        let code = sim::ReplayLog {
            planet: 1,
            seed: 1,
            end_tick: sim.tick,
            events: sim.replay_events.clone(),
        }.encode_ascii();
        assert!(code.is_ascii());
        let summary = verify_replay_cli(&code).unwrap();
        assert!(summary.contains("REPLAY WON"));
        assert!(summary.contains("PLANET #1"));
        assert!(summary.is_ascii());
        assert!(verify_replay_cli("BAD_CODE").is_err());
    }

    #[test]
    fn bench_timing_is_ascii_and_zero_time_is_safe() {
        let timing = format_bench_timing(20, 0.0);
        assert!(timing.is_ascii());
        assert_eq!(timing, "TIMING elapsed_s=0.00 planets_per_s=0.00");
    }

    #[test]
    fn readme_is_ascii_and_documents_centennial_counts() {
        let readme = include_str!("../README.md");
        assert!(readme.is_ascii());
        assert!(readme.contains("28/28"));
        assert!(readme.contains("476,886"));
        assert!(readme.contains("798,020"));
        assert!(readme.contains("2000"));
        assert!(readme.contains("108850"));
        assert!(readme.contains("SURGICAL"));
    }
}

#[cfg(test)]
mod camera_control_tests {
    use super::cinematic_camera_enabled;

    #[test]
    fn manual_camera_stays_free_while_auto_solve_runs() {
        assert!(cinematic_camera_enabled(true, false));
        assert!(!cinematic_camera_enabled(true, true));
        assert!(!cinematic_camera_enabled(false, false));
    }
}

#[cfg(test)]
mod m138_sfx_wiring_tests {
    use super::{trap_activation_sound, voxel_event_sound};
    use crate::audio::Sfx;
    use crate::sim::{Hazard, VoxelEventKind};

    #[test]
    fn every_voxel_event_kind_maps_to_its_signature_sfx() {
        assert_eq!(voxel_event_sound(VoxelEventKind::Build), Sfx::BridgeBuild);
        assert_eq!(voxel_event_sound(VoxelEventKind::Debris), Sfx::RockDebris);
        assert_eq!(voxel_event_sound(VoxelEventKind::Collapse), Sfx::FragileCollapse);
        assert_eq!(voxel_event_sound(VoxelEventKind::Blast), Sfx::BombDetonate);
    }

    #[test]
    fn timed_traps_map_to_activation_sfx_and_static_hazards_stay_silent() {
        assert_eq!(trap_activation_sound(Hazard::TeslaPylon), Some(Sfx::TeslaZap));
        assert_eq!(trap_activation_sound(Hazard::Crusher), Some(Sfx::CrusherSlam));
        assert_eq!(trap_activation_sound(Hazard::Geyser), Some(Sfx::GeyserWhoosh));
        assert_eq!(trap_activation_sound(Hazard::Spike), None);
        assert_eq!(trap_activation_sound(Hazard::Vent), None);
    }
}


#[cfg(test)]
mod frame_alpha_tests {
    use super::compute_frame_alpha;

    #[test]
    fn frame_alpha_covers_full_unit_range() {
        for i in 0..=20 {
            let accumulator = i as f32 / 20.0;
            assert!((compute_frame_alpha(accumulator) - accumulator).abs() < 1e-6);
        }
    }

    #[test]
    fn frame_alpha_clamps_out_of_range_values() {
        assert_eq!(compute_frame_alpha(-1.0), 0.0);
        assert_eq!(compute_frame_alpha(0.5), 0.5);
        assert_eq!(compute_frame_alpha(4.0), 1.0);
    }

    #[test]
    fn frame_alpha_holds_at_one_when_mission_ended() {
        use super::{effective_frame_alpha, GameStatus};
        assert_eq!(effective_frame_alpha(0.25, GameStatus::Running), 0.25);
        assert_eq!(effective_frame_alpha(0.25, GameStatus::Won), 1.0);
        assert_eq!(effective_frame_alpha(0.0, GameStatus::Lost), 1.0);
    }
}

#[cfg(test)]
mod present_mode_tests {
    use super::select_present_mode;

    fn make_caps(present_modes: Vec<wgpu::PresentMode>) -> wgpu::SurfaceCapabilities {
        wgpu::SurfaceCapabilities {
            formats: vec![wgpu::TextureFormat::Bgra8Unorm],
            format_capabilities: Vec::new(),
            present_modes,
            alpha_modes: vec![wgpu::CompositeAlphaMode::Opaque],
            usages: wgpu::TextureUsages::RENDER_ATTACHMENT,
        }
    }

    #[test]
    fn select_present_mode_prefers_fifo_vsync() {
        let caps = make_caps(vec![wgpu::PresentMode::Mailbox, wgpu::PresentMode::Fifo]);
        assert_eq!(select_present_mode(&caps), wgpu::PresentMode::Fifo);

        let caps = make_caps(vec![wgpu::PresentMode::Immediate, wgpu::PresentMode::Fifo]);
        assert_eq!(select_present_mode(&caps), wgpu::PresentMode::Fifo);
    }

    #[test]
    fn select_present_mode_falls_back_when_fifo_absent() {
        let caps = make_caps(vec![wgpu::PresentMode::Mailbox]);
        assert_eq!(select_present_mode(&caps), wgpu::PresentMode::Mailbox);
    }
}
