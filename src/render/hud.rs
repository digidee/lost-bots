//! Strictly ASCII immediate-mode HUD.

use crate::render::SunMode;
use crate::sim::{BotState, GameSim, GameStatus, Redirect, SkillKind};
use egui::RichText;

#[derive(Clone, Copy)]
pub enum HudAction {
    Speed(f32),
    Skill(SkillKind),
    Scanner,
    Cutaway,
    ToggleMute,
    ToggleHud,
    CycleSunMode,
    ToggleRayTracing,
    Redirect(Redirect),
    PrevPlanet,
    NextPlanet,
    NextSeed,
    Retry,
    ToggleAutoSolve,
    ToggleRoutePreview,
    ToggleHelp,
    CycleFpsCap,
    Undo,
    /// M142: redo the most recently undone skill-assignment snapshot.
    Redo,
    /// M142: pause and advance exactly one simulation tick.
    StepTick,
    /// M142: select a bot by id and focus the camera on it.
    SelectBot(u64),
    /// M139: open/close the Galactic Star-Chart modal.
    ToggleStarChart,
    /// M139: jump straight to a planet from the star chart.
    SelectPlanet(u32),
    /// M143: instantly replay the recorded mission from the debrief card.
    WatchReplay,
    /// M143: stop the active replay and return to the current sim state.
    StopReplay,
}

/// M139: one row of the Galactic Star-Chart modal.
#[derive(Clone, Debug)]
pub struct StarChartEntry {
    pub planet: u32,
    pub theme_name: &'static str,
    pub difficulty: &'static str,
    pub stars: u8,
    pub zero_casualty: bool,
    pub best_skills: Option<u32>,
    pub par_skills: u32,
    /// M144: true when the planet has a persisted best-replay code.
    pub has_replay: bool,
}

pub struct Hud {
    pub selected_skill: SkillKind,
    pub redirect: Redirect,
    pub scanner_text: String,
    pub selected_id: u64,
    pub speed: f32,
    pub cutaway: &'static str,
    pub muted: bool,
    pub hidden: bool,
    pub sun_mode: SunMode,
    pub ray_tracing: bool,
    pub planet: u32,
    pub seed: u64,
    pub best_stars: u8,
    pub auto_solve: bool,
    pub show_route: bool,
    pub show_help: bool,
    pub auto_status: String,
    pub difficulty: &'static str,
    pub fps: f32,
    pub fps_cap: u32,
    pub hover_text: String,
    pub can_undo: bool,
    /// M142: true while at least one undone snapshot awaits redo.
    pub can_redo: bool,
    /// M139: Galactic Star-Chart modal visibility.
    pub show_star_chart: bool,
    /// M139: per-planet rows for the star chart, refreshed each frame.
    pub star_chart: Vec<StarChartEntry>,
    /// M141: non-empty while a background planet warp is in flight.
    pub loading_text: String,
    /// M141: seconds elapsed in the current warp; drives the ASCII bar animation.
    pub loading_elapsed: f32,
    /// M143: strictly-ASCII replay status banner (e.g. `REPLAY [12/100t | 3/7]`);
    /// empty when no replay is active.
    pub replay_status: String,
    /// M144: strictly-ASCII LB1 replay code shown on the Mission Debrief card;
    /// empty while the mission is still running.
    pub debrief_replay_code: String,
    /// M144: true once [COPY CODE] has been clicked for the current debrief.
    pub replay_copied: bool,
}

impl Default for Hud {
    fn default() -> Self {
        Self { selected_skill: SkillKind::Blocker, redirect: Redirect::Left, scanner_text: String::new(), selected_id: 0, speed: 1.0, cutaway: "OFF", muted: false, hidden: false, sun_mode: SunMode::Day, ray_tracing: true, planet: 1, seed: 1, best_stars: 0, auto_solve: true, show_route: true, show_help: false, auto_status: String::new(), difficulty: "EASY", fps: 0.0, fps_cap: 60, hover_text: String::new(), can_undo: false, can_redo: false, show_star_chart: false, star_chart: Vec::new(), loading_text: String::new(), loading_elapsed: 0.0, replay_status: String::new(), debrief_replay_code: String::new(), replay_copied: false }
    }
}

pub fn scanner_text(ping: crate::sim::ScannerPing) -> String {
    let bearing = match ping.bearing {
        Some((1, 0)) => "EAST",
        Some((-1, 0)) => "WEST",
        Some((0, 1)) => "NORTH",
        Some((0, -1)) => "SOUTH",
        _ => "UNDER",
    };
    format!("PING: {} ({} tiles {})", if ping.warm { ping.band() } else { "COLD" }, ping.distance_tiles, bearing)
}

/// M150: compact strictly-ASCII planet intel telemetry line summarizing the
/// active route setpieces, physics zones and dynamic hazards on this planet.
/// Tags appear in a fixed deterministic order and absent features are simply
/// omitted; returns an empty string when the planet carries none of them.
pub(crate) fn planet_intel_text(level: &crate::sim::Level) -> String {
    use crate::sim::ZoneKind;
    use crate::voxel::block::Block;
    let mut tags: Vec<&'static str> = Vec::new();
    // Route setpieces first: an unbashable Obsidian ridge crossing the route.
    if level.route.iter().any(|tile| level.world.surface_block(*tile) == Block::Obsidian) {
        tags.push("OBSIDIAN-RIDGE");
    }
    // M147 biome physics zones, in fixed tag order.
    if level.zones.values().any(|zone| matches!(zone, ZoneKind::IceSlide)) { tags.push("ICE"); }
    if level.zones.values().any(|zone| matches!(zone, ZoneKind::SpeedBoost)) { tags.push("BOOST"); }
    if level.zones.values().any(|zone| matches!(zone, ZoneKind::SlowZone)) { tags.push("SLOW"); }
    if level.zones.values().any(|zone| matches!(zone, ZoneKind::Wind { .. })) { tags.push("WIND"); }
    if level.zones.values().any(|zone| matches!(zone, ZoneKind::AntiGravity)) { tags.push("ANTI-G"); }
    if level.zones.values().any(|zone| matches!(zone, ZoneKind::HighGravity)) { tags.push("HIGH-G"); }
    if level.zones.values().any(|zone| matches!(zone, ZoneKind::EmpDeadZone)) { tags.push("EMP"); }
    if level.zones.values().any(|zone| matches!(zone, ZoneKind::MagneticField { .. })) { tags.push("MAGNET"); }
    if level.zones.values().any(|zone| matches!(zone, ZoneKind::EnergyShield { .. })) { tags.push("SHIELD"); }
    // M148 dynamic hazards, then M149 weather & orbital events.
    let dynamics = &level.dynamics;
    if !dynamics.boulders.is_empty() { tags.push("BOULDER"); }
    if !dynamics.arc_fences.is_empty() { tags.push("ARC-FENCE"); }
    if !dynamics.turrets.is_empty() { tags.push("TURRET"); }
    if !dynamics.sentinels.is_empty() { tags.push("SENTINEL"); }
    if !dynamics.meteors.is_empty() { tags.push("METEOR"); }
    if !dynamics.whirlwinds.is_empty() { tags.push("WHIRLWIND"); }
    if !dynamics.lightning.is_empty() { tags.push("LIGHTNING"); }
    if !dynamics.satellites.is_empty() { tags.push("SAT-CRASH"); }
    if !dynamics.jump_pads.is_empty() { tags.push("JUMP"); }
    if !dynamics.shuttles.is_empty() { tags.push("SHUTTLE"); }
    if tags.is_empty() {
        return String::new();
    }
    format!("INTEL: {}", tags.join(" | "))
}

#[cfg(test)]
fn victory_telemetry(sim: &GameSim, hud: &Hud) -> Vec<String> {
    let seconds = sim.time_left_ticks() / 4;
    let lost = sim.bots.iter().filter(|bot| matches!(bot.state, BotState::Splatted | BotState::LostToHazard)).count();
    let mut lines = vec![format!("SAVED {}/{} | LOST {} | TIME {:02}:{:02}", sim.saved, sim.level.quota, lost, seconds / 60, seconds % 60)];
    if hud.auto_solve && !hud.auto_status.is_empty() {
        lines.push(hud.auto_status.clone());
    }
    lines
}

fn best_stars_text(stars: u8) -> String {
    if stars == 0 { String::new() } else { format!("BEST {}", "*".repeat(stars.clamp(1, 3) as usize)) }
}

/// M139: strict-ASCII star rating for the star chart (`***` / `**` / `*` / `---`).
fn star_rating_text(stars: u8) -> &'static str {
    match stars.min(3) {
        3 => "***",
        2 => "**",
        1 => "*",
        _ => "---",
    }
}

/// M144: compact strictly-ASCII display label for a debrief replay code:
/// the full code when <= 32 chars, otherwise the first 28 chars + `...`.
fn debrief_replay_label(code: &str) -> String {
    if code.len() <= 32 {
        code.to_string()
    } else {
        format!("{}...", &code[..28])
    }
}

/// M142: concise strictly-ASCII suffix for an assigned skill role.
fn skill_suffix(skill: SkillKind) -> &'static str {
    match skill {
        SkillKind::Blocker => "[BLK]",
        SkillKind::Builder => "[BLD]",
        SkillKind::Basher => "[BSH]",
        SkillKind::Digger => "[DIG]",
        SkillKind::Miner => "[MNR]",
        SkillKind::Climber => "[CLM]",
        SkillKind::Floater => "[FLT]",
        SkillKind::Bomber => "[BMB]",
    }
}

/// M142: strictly-ASCII bot roster pill label, e.g. `B7:F[CLM][FLT]`.
/// State codes: M=Marching, F=Falling, OK=Rescued, X=Splatted, H=LostToHazard.
pub(crate) fn bot_pill_label(bot: &crate::sim::Bot) -> String {
    let state_code = match bot.state {
        BotState::Marching => "M",
        BotState::Falling => "F",
        BotState::Rescued => "OK",
        BotState::Splatted => "X",
        BotState::LostToHazard => "H",
    };
    let mut label = format!("B{}:{}", bot.id, state_code);
    // SkillKind::ALL order keeps the suffix sequence deterministic.
    for skill in SkillKind::ALL {
        if bot.skills.contains(&skill) {
            label.push_str(skill_suffix(skill));
        }
    }
    label
}

/// M142: strictly-ASCII roster tooltip with full id, state, depth and abilities.
fn bot_tooltip(bot: &crate::sim::Bot) -> String {
    let state = match bot.state {
        BotState::Marching => "MARCHING",
        BotState::Falling => "FALLING",
        BotState::Rescued => "RESCUED",
        BotState::Splatted => "SPLATTED",
        BotState::LostToHazard => "LOST TO HAZARD",
    };
    let mut abilities: Vec<&'static str> = SkillKind::ALL
        .iter()
        .filter(|skill| bot.skills.contains(skill))
        .map(|skill| skill.name())
        .collect();
    if bot.bomb_ticks.is_some() {
        abilities.push("BOMB ACTIVE");
    }
    let abilities = if abilities.is_empty() { "NONE".to_string() } else { abilities.join(", ") };
    format!("BOT {} | {} | DEPTH {} | SKILLS {}", bot.id, state, bot.depth, abilities)
}

fn fps_text(fps: f32) -> String {
    if fps == f32::INFINITY {
        "1000 FPS | 1.0 ms".to_string()
    } else if fps > 0.5 && fps.is_finite() {
        let clamped = fps.clamp(0.5, 1000.0);
        format!("{:.0} FPS | {:.1} ms", clamped, 1000.0 / clamped)
    } else {
        String::new()
    }
}

/// M141: bouncing strictly-ASCII warp bar head, e.g. `[====>     ]`.
/// The head sweeps right then reflects back left at roughly 10 cells/second,
/// so the overlay visibly animates while terrain generation runs.
fn warp_bar_text(elapsed: f32) -> String {
    const WIDTH: usize = 10;
    let span = WIDTH as f32 * 2.0;
    let phase = if elapsed.is_finite() && elapsed > 0.0 {
        (elapsed * 10.0).rem_euclid(span)
    } else {
        0.0
    };
    let head = if phase <= WIDTH as f32 { phase as usize } else { span as usize - phase as usize };
    let head = head.min(WIDTH);
    let mut bar = String::with_capacity(WIDTH + 2);
    bar.push('[');
    for index in 0..WIDTH {
        bar.push(if index < head { '=' } else if index == head { '>' } else { ' ' });
    }
    bar.push(']');
    bar
}

fn button(ui: &mut egui::Ui, text: impl Into<egui::WidgetText>, action: HudAction, actions: &mut Vec<HudAction>) {
    if ui.button(text).clicked() { actions.push(action); }
}

fn help_lines() -> &'static [&'static str] {
    &[
        "1-8: Select/Assign Skill (Blocker..Miner)",
        "O: Auto-Solve (FAST/SAFE/THRIFTY/MINIMAL)",
        "T: Toggle AI Route & Skill Beacons",
        "L: Solar Mode (Day / Dusk / Orbit)",
        "Y: Raytracing ON/OFF | U: Supersample 2x/1x",
        "X: Cutaway / Core X-Ray | P: Scanner Ping",
        "G: Globe/Surface Glide | K: Auto-Orbit Turntable",
        "H: Hide/Show HUD (Photo Mode) | F12: Save PNG",
        "M: Mute SFX | [ / ]: Prev/Next Planet | R: Retry",
        "N: Galactic Star-Chart | Esc: Close Overlays",
        "F/C/V: Pod/Bot/Ship | TAB: Next Bot | Space: Pause",
        ". : Step 1 Tick (Pause) | Shift+Z : Redo Skill",
        "Replay: [WATCH REPLAY] on the Mission Debrief card",
    ]
}

pub fn draw(ui: &mut egui::Ui, sim: &GameSim, hud: &mut Hud) -> Vec<HudAction> {
    if hud.hidden { return Vec::new(); }
    let mut actions = Vec::new();
    egui::Panel::top("top-bar").show(ui, |ui| {
        ui.horizontal(|ui| {
            ui.spacing_mut().item_spacing.x = 4.0;
            ui.label(RichText::new("LOST BOTS").strong());
            let seconds = sim.time_left_ticks() / 4;
            let out = sim.bots.iter().filter(|bot| matches!(bot.state, BotState::Splatted | BotState::LostToHazard)).count();
            if ui.add_enabled(hud.planet > 1, egui::Button::new("<")).clicked() { actions.push(HudAction::PrevPlanet); }
            ui.label(format!("Planet #{}", hud.planet));
            let (diff_color, next_diff_planet) = match hud.planet {
                1..=2 => (egui::Color32::from_rgb(80, 215, 130), 3),
                3..=4 => (egui::Color32::from_rgb(245, 200, 72), 5),
                5..=7 => (egui::Color32::from_rgb(245, 132, 62), 8),
                8..=14 => (egui::Color32::from_rgb(235, 78, 92), 15),
                _ => (egui::Color32::from_rgb(195, 95, 245), 1),
            };
            let diff_btn = egui::Button::new(
                RichText::new(hud.difficulty).monospace().strong().color(egui::Color32::from_rgb(12, 16, 22)),
            )
            .fill(diff_color)
            .corner_radius(4.0);
            if ui.add(diff_btn).on_hover_text("Click to cycle difficulty tier (EASY -> MEDIUM -> HARD -> EXPERT -> EXTREME)").clicked() {
                actions.push(HudAction::SelectPlanet(next_diff_planet));
            }
            button(ui, ">", HudAction::NextPlanet, &mut actions);
            button(ui, "[N] Map", HudAction::ToggleStarChart, &mut actions);
            button(ui, format!("[O] Auto:{}", if hud.auto_solve { "ON" } else { "OFF" }), HudAction::ToggleAutoSolve, &mut actions);
            button(ui, format!("[T] Path:{}", if hud.show_route { "ON" } else { "OFF" }), HudAction::ToggleRoutePreview, &mut actions);
            let sun_label = match hud.sun_mode { SunMode::Day => "DAY", SunMode::Sunset => "DUSK", SunMode::Orbit => "ORB" };
            button(ui, format!("[L] {sun_label}"), HudAction::CycleSunMode, &mut actions);
            button(ui, format!("[Y] RT:{}", if hud.ray_tracing { "ON" } else { "OFF" }), HudAction::ToggleRayTracing, &mut actions);
            // M143: highlighted strictly-ASCII replay banner with a STOP control.
            if !hud.replay_status.is_empty() {
                let replay_btn = egui::Button::new(
                    RichText::new(format!("  {}  ", hud.replay_status))
                        .monospace()
                        .strong()
                        .color(egui::Color32::from_rgb(12, 16, 22)),
                )
                .fill(egui::Color32::from_rgb(72, 215, 245))
                .corner_radius(4.0);
                if ui.add(replay_btn).on_hover_text("Deterministic mission replay is running").clicked() {
                    actions.push(HudAction::StopReplay);
                }
                button(ui, "[STOP]", HudAction::StopReplay, &mut actions);
            }
            ui.label(format!("S:{}", hud.seed));
            button(ui, "Reroll", HudAction::NextSeed, &mut actions);
            ui.label(format!("{} | {:02}:{:02} | SAVED {}/{} | OUT {} | TOT {}", sim.level.world.theme.name(), seconds / 60, seconds % 60, sim.saved, sim.level.quota, out, sim.spawned));
            ui.label(format!("CUT:{}", hud.cutaway));
            ui.separator();
            for (label, speed) in [("PAUSE", 0.0), ("0.5x", 0.5), ("1x", 1.0), ("2x", 2.0), ("4x", 4.0), ("10x", 10.0)] {
                let active = (hud.speed - speed).abs() < 0.05;
                let text = if active {
                    let fg = if speed == 0.0 {
                        egui::Color32::from_rgb(20, 14, 6)
                    } else {
                        egui::Color32::from_rgb(8, 20, 26)
                    };
                    RichText::new(label).monospace().strong().color(fg)
                } else {
                    RichText::new(label).monospace()
                };
                let mut btn = egui::Button::new(text).corner_radius(4.0);
                if active {
                    btn = btn.fill(if speed == 0.0 {
                        egui::Color32::from_rgb(245, 180, 55)
                    } else {
                        egui::Color32::from_rgb(72, 215, 245)
                    });
                }
                if ui.add(btn).clicked() {
                    actions.push(HudAction::Speed(speed));
                }
                // M142: STEP pill sits between PAUSE and 0.5x; it pauses the
                // sim and advances exactly one deterministic tick.
                if speed == 0.0 {
                    let step_btn = egui::Button::new(RichText::new("STEP").monospace()).corner_radius(4.0);
                    if ui.add(step_btn).on_hover_text("Advance exactly 1 simulation tick (pauses if running) [.]").clicked() {
                        actions.push(HudAction::StepTick);
                    }
                }
            }
            let fps_label = fps_text(hud.fps);
            let cap_label = if hud.fps_cap == 0 { "VSYNC".to_string() } else { format!("CAP:{}", hud.fps_cap) };
            let badge = if fps_label.is_empty() { cap_label } else { format!("{fps_label} | {cap_label}") };
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if ui.button(
                    RichText::new(badge)
                        .monospace()
                        .strong()
                        .color(egui::Color32::from_rgb(130, 235, 195)),
                ).clicked() {
                    actions.push(HudAction::CycleFpsCap);
                }
            });
        });
    });
    egui::Panel::bottom("skills").show(ui, |ui| {
        if let Some(bot) = sim.bots.iter().find(|bot| bot.id == hud.selected_id) {
            let state = match bot.state { BotState::Marching => "MARCHING", BotState::Falling => "FALLING", BotState::Splatted => "SPLATTED", BotState::LostToHazard => "HAZARD", BotState::Rescued => "RESCUED" };
            ui.label(format!("BOT {} {} DEPTH {}", bot.id, state, bot.depth));
        }
        // M142: clickable bot roster pills; clicking selects the bot and focuses
        // the camera on it. Labels and tooltips are strictly ASCII.
        if !sim.bots.is_empty() {
            ui.horizontal_wrapped(|ui| {
                for bot in &sim.bots {
                    let selected = bot.id == hud.selected_id;
                    let state_color = match bot.state {
                        BotState::Rescued => egui::Color32::from_rgb(80, 215, 130),
                        BotState::Splatted => egui::Color32::from_rgb(235, 78, 92),
                        BotState::LostToHazard => egui::Color32::from_rgb(245, 132, 62),
                        _ => egui::Color32::from_rgb(150, 175, 200),
                    };
                    let text = if selected {
                        RichText::new(bot_pill_label(bot)).monospace().strong().color(egui::Color32::from_rgb(245, 200, 72))
                    } else {
                        RichText::new(bot_pill_label(bot)).monospace().color(state_color)
                    };
                    let mut btn = egui::Button::new(text).corner_radius(4.0);
                    if selected { btn = btn.fill(egui::Color32::from_rgb(32, 42, 56)); }
                    if ui.add(btn).on_hover_text(bot_tooltip(bot)).clicked() {
                        actions.push(HudAction::SelectBot(bot.id));
                    }
                }
            });
        }
        ui.horizontal_wrapped(|ui| {
            for (index, skill) in SkillKind::ALL.into_iter().enumerate() {
                let label = format!("[{}] {} ({})", index + 1, skill.name(), sim.level.charges(skill));
                if ui.selectable_label(hud.selected_skill == skill, label).clicked() { hud.selected_skill = skill; }
            }
            button(ui, "[P] Scanner Ping", HudAction::Scanner, &mut actions);
            if ui.add_enabled(hud.can_undo, egui::Button::new("[Z] Undo")).clicked() { actions.push(HudAction::Undo); }
            if ui.add_enabled(hud.can_redo, egui::Button::new("[Shift+Z] Redo")).clicked() { actions.push(HudAction::Redo); }
            button(ui, "[X] Cutaway", HudAction::Cutaway, &mut actions);
            button(ui, format!("[M] SFX:{}", if hud.muted { "OFF" } else { "ON" }), HudAction::ToggleMute, &mut actions);
            button(ui, "[H] Hide HUD", HudAction::ToggleHud, &mut actions);
            let best_stars_label = best_stars_text(hud.best_stars);
            if !best_stars_label.is_empty() {
                ui.label(RichText::new(best_stars_label).color(egui::Color32::from_rgb(245, 200, 80)));
            }
            let fps_label = fps_text(hud.fps);
            if !fps_label.is_empty() {
                ui.label(RichText::new(fps_label).color(egui::Color32::GRAY));
            }
        });
        ui.horizontal_wrapped(|ui| {
            for (label, redirect) in [("Left", Redirect::Left), ("Right", Redirect::Right), ("Rev", Redirect::Reverse)] {
                if ui.selectable_label(hud.redirect == redirect, label).clicked() { hud.redirect = redirect; actions.push(HudAction::Redirect(redirect)); }
            }
        });
        if !hud.scanner_text.is_empty() { ui.label(&hud.scanner_text); }
        if !hud.hover_text.is_empty() { ui.label(&hud.hover_text); }
        if hud.auto_solve && !hud.auto_status.is_empty() { ui.label(&hud.auto_status); }
        // M150: compact strictly-ASCII planet intel telemetry strip listing the
        // active fields and hazards on the current planet.
        let intel = planet_intel_text(&sim.level);
        if !intel.is_empty() {
            ui.label(RichText::new(intel).monospace().color(egui::Color32::from_rgb(140, 205, 220)));
        }
        ui.label("LMB drag orbit / click bot  TAB next  F pod  C bot  V ship  G globe  K orbit  F12 shot  WASD pan  wheel zoom  F1 help");
    });
    if sim.status != GameStatus::Running {
        let won = sim.status == GameStatus::Won;
        let title = if won { "MISSION ACCOMPLISHED" } else { "MISSION FAILED" };
        let accent = if won {
            egui::Color32::from_rgb(72, 235, 160)
        } else {
            egui::Color32::from_rgb(245, 86, 86)
        };
        let frame = egui::Frame::window(&ui.ctx().global_style())
            .fill(egui::Color32::from_rgba_unmultiplied(12, 18, 28, 238))
            .stroke(egui::Stroke::new(1.5, accent))
            .corner_radius(10.0)
            .inner_margin(egui::Margin::symmetric(24, 18));
        egui::Window::new(title)
            .title_bar(false)
            .collapsible(false)
            .resizable(false)
            .frame(frame)
            .anchor(egui::Align2::CENTER_CENTER, [0.0, 0.0])
            .show(ui.ctx(), |ui| {
                ui.set_min_width(340.0);
                ui.vertical_centered(|ui| {
                    ui.label(
                        RichText::new(format!("PLANET #{}  |  {}  |  {}", hud.planet, sim.level.world.theme.name().to_uppercase(), hud.difficulty))
                            .monospace()
                            .size(11.0)
                            .color(egui::Color32::from_rgb(150, 175, 200)),
                    );
                    ui.add_space(4.0);
                    ui.label(RichText::new(title).size(24.0).strong().color(accent));
                    ui.add_space(6.0);
                    if won {
                        let stars = sim.victory_stars() as usize;
                        ui.horizontal(|ui| {
                            ui.add_space(86.0);
                            for idx in 0..3 {
                                let earned = idx < stars;
                                let star_col = if earned {
                                    egui::Color32::from_rgb(255, 212, 72)
                                } else {
                                    egui::Color32::from_rgb(64, 74, 90)
                                };
                                ui.label(RichText::new(if earned { "[ * ]" } else { "[ . ]" }).monospace().size(18.0).strong().color(star_col));
                            }
                        });
                        ui.add_space(8.0);
                        ui.separator();
                        ui.add_space(6.0);
                        let lost = sim.bots.iter().filter(|bot| matches!(bot.state, BotState::Splatted | BotState::LostToHazard)).count();
                        let time_left_s = sim.time_left_ticks() / 4;
                        let par = crate::sim::planet_par_skills(hud.planet);
                        egui::Grid::new("victory-debrief-grid")
                            .num_columns(2)
                            .spacing([28.0, 6.0])
                            .show(ui, |ui| {
                                ui.label(RichText::new("RESCUED").monospace().color(egui::Color32::GRAY));
                                ui.label(RichText::new(format!("{} / {} (quota)", sim.saved, sim.level.quota)).monospace().strong());
                                ui.end_row();
                                ui.label(RichText::new("CASUALTIES").monospace().color(egui::Color32::GRAY));
                                let loss_col = if lost == 0 { egui::Color32::from_rgb(72, 235, 160) } else { egui::Color32::from_rgb(245, 160, 72) };
                                ui.label(RichText::new(if lost == 0 { "0  [0-LOSS MEDAL]".to_string() } else { format!("{lost}") }).monospace().strong().color(loss_col));
                                ui.end_row();
                                ui.label(RichText::new("TIME REMAINING").monospace().color(egui::Color32::GRAY));
                                ui.label(RichText::new(format!("{:02}:{:02}", time_left_s / 60, time_left_s % 60)).monospace().strong());
                                ui.end_row();
                                ui.label(RichText::new("SKILLS USED").monospace().color(egui::Color32::GRAY));
                                let skills_used = sim.skills_used();
                                let par_badge = if skills_used <= par {
                                    format!("{skills_used} / {par} par  [PAR]")
                                } else {
                                    format!("{skills_used} / {par} par")
                                };
                                let par_col = if skills_used <= par { egui::Color32::from_rgb(100, 215, 255) } else { egui::Color32::WHITE };
                                ui.label(RichText::new(par_badge).monospace().strong().color(par_col));
                                ui.end_row();
                            });
                        if hud.auto_solve && !hud.auto_status.is_empty() {
                            ui.add_space(6.0);
                            ui.label(RichText::new(&hud.auto_status).monospace().size(11.0).color(egui::Color32::from_rgb(150, 175, 200)));
                        }
                    } else {
                        ui.separator();
                        ui.add_space(6.0);
                        ui.label(RichText::new(format!("RESCUED {} OF {} REQUIRED", sim.saved, sim.level.quota)).monospace().strong());
                        if let Some(reason) = &sim.loss_reason {
                            ui.add_space(4.0);
                            ui.label(RichText::new(reason).color(egui::Color32::from_rgb(255, 165, 140)));
                        }
                    }
                    // M144: compact strictly-ASCII replay code row with one-click copy.
                    if !hud.debrief_replay_code.is_empty() {
                        ui.add_space(8.0);
                        ui.horizontal(|ui| {
                            ui.label(RichText::new(format!("REPLAY CODE {}", debrief_replay_label(&hud.debrief_replay_code))).monospace().size(11.0).color(egui::Color32::from_rgb(130, 235, 245)));
                            let copy_label = if hud.replay_copied { "[COPIED!]" } else { "[COPY CODE]" };
                            if ui.button(copy_label).clicked() {
                                ui.ctx().copy_text(hud.debrief_replay_code.clone());
                                hud.replay_copied = true;
                            }
                        });
                    }
                    ui.add_space(12.0);
                    ui.horizontal(|ui| {
                        if won {
                            let next_btn = egui::Button::new(
                                RichText::new("  NEXT PLANET >  ").strong().size(14.0).color(egui::Color32::from_rgb(10, 22, 18)),
                            )
                            .fill(accent)
                            .corner_radius(6.0);
                            if ui.add(next_btn).clicked() {
                                actions.push(HudAction::NextPlanet);
                            }
                        }
                        let retry_btn = egui::Button::new(RichText::new("  RETRY  ").strong().size(13.0))
                            .corner_radius(6.0);
                        if ui.add(retry_btn).clicked() {
                            actions.push(HudAction::Retry);
                        }
                        // M143: instant deterministic replay of the recorded mission.
                        let replay_btn = egui::Button::new(RichText::new("  WATCH REPLAY  ").strong().size(13.0))
                            .corner_radius(6.0);
                        if ui.add(replay_btn).clicked() {
                            actions.push(HudAction::WatchReplay);
                        }
                        let map_btn = egui::Button::new(RichText::new("  STAR-CHART  ").size(13.0))
                            .corner_radius(6.0);
                        if ui.add(map_btn).clicked() {
                            actions.push(HudAction::ToggleStarChart);
                        }
                    });
                });
            });
    }
    // M141: animated warp overlay while a planet generates + solves in the
    // background. Dark glass, cyan border, strictly ASCII contents.
    if !hud.loading_text.is_empty() && !hud.hidden {
        let frame = egui::Frame::window(&ui.ctx().global_style())
            .fill(egui::Color32::from_rgba_unmultiplied(8, 14, 22, 242))
            .stroke(egui::Stroke::new(1.5, egui::Color32::from_rgb(72, 215, 245)))
            .corner_radius(10.0)
            .inner_margin(egui::Margin::symmetric(24, 18));
        egui::Window::new("WARP")
            .title_bar(false)
            .collapsible(false)
            .resizable(false)
            .frame(frame)
            .anchor(egui::Align2::CENTER_CENTER, [0.0, 0.0])
            .show(ui.ctx(), |ui| {
                ui.set_min_width(400.0);
                ui.vertical_centered(|ui| {
                    ui.label(RichText::new(&hud.loading_text).monospace().strong().color(egui::Color32::from_rgb(130, 235, 245)));
                    ui.add_space(8.0);
                    ui.label(RichText::new(warp_bar_text(hud.loading_elapsed)).monospace().size(18.0).strong().color(egui::Color32::from_rgb(72, 215, 245)));
                    ui.add_space(8.0);
                    ui.label(RichText::new("Generating terrain & computing optimal route...").monospace().size(11.0).color(egui::Color32::from_rgb(150, 175, 200)));
                });
            });
    }
    if hud.show_help && !hud.hidden {
        egui::Window::new("CONTROLS [F1]")
            .collapsible(false)
            .resizable(false)
            .anchor(egui::Align2::CENTER_CENTER, [0.0, 0.0])
            .show(ui.ctx(), |ui| {
                for line in help_lines() {
                    ui.label(*line);
                }
                if ui.button("[Close]").clicked() {
                    actions.push(HudAction::ToggleHelp);
                }
            });
    }
    // M139: Galactic Star-Chart modal -- planet roster with medal badges.
    if hud.show_star_chart && !hud.hidden {
        egui::Window::new("GALACTIC STAR-CHART")
            .collapsible(false)
            .resizable(false)
            .anchor(egui::Align2::CENTER_CENTER, [0.0, 0.0])
            .show(ui.ctx(), |ui| {
                ui.horizontal(|ui| {
                    ui.label(RichText::new("JUMP DIFFICULTY:").monospace().strong());
                    for (label, target, col) in [
                        ("EASY #1", 1, egui::Color32::from_rgb(80, 215, 130)),
                        ("MED #3", 3, egui::Color32::from_rgb(245, 200, 72)),
                        ("HARD #5", 5, egui::Color32::from_rgb(245, 132, 62)),
                        ("EXPERT #8", 8, egui::Color32::from_rgb(235, 78, 92)),
                        ("EXTREME #15", 15, egui::Color32::from_rgb(195, 95, 245)),
                        ("OMEGA #25", 25, egui::Color32::from_rgb(255, 72, 168)),
                    ] {
                        let btn = egui::Button::new(
                            RichText::new(label).monospace().strong().color(egui::Color32::from_rgb(12, 16, 22)),
                        )
                        .fill(col)
                        .corner_radius(4.0);
                        if ui.add(btn).clicked() {
                            actions.push(HudAction::SelectPlanet(target));
                        }
                    }
                });
                ui.separator();
                ui.label(RichText::new("PLANET  BIOME     DIFF   RATING  BADGES       ACTION").monospace());
                ui.separator();
                for entry in &hud.star_chart {
                    ui.horizontal(|ui| {
                        ui.label(format!("#{:02}   ", entry.planet));
                        ui.label(format!("{:<9}", entry.theme_name));
                        ui.label(format!("{:<6}", entry.difficulty));
                        ui.label(star_rating_text(entry.stars));
                        if entry.zero_casualty {
                            ui.label(RichText::new(" 0-LOSS").color(egui::Color32::from_rgb(130, 235, 195)));
                        }
                        if entry.best_skills.is_some_and(|skills| skills <= entry.par_skills) {
                            ui.label(RichText::new(" PAR").color(egui::Color32::YELLOW));
                        }
                        // M144: cyan [REP] badge for planets with a saved best replay.
                        if entry.has_replay {
                            ui.label(RichText::new(" [REP]").monospace().color(egui::Color32::from_rgb(72, 215, 245)));
                        }
                        if ui.button(format!("Launch #{}", entry.planet)).clicked() {
                            actions.push(HudAction::SelectPlanet(entry.planet));
                        }
                    });
                }
                ui.separator();
                if ui.button("[Close] (N / Esc)").clicked() {
                    actions.push(HudAction::ToggleStarChart);
                }
            });
    }
    actions
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn auto_solve_is_enabled_by_default() {
        assert!(Hud::default().auto_solve);
    }

    #[test]
    fn help_overlay_is_strictly_ascii_and_renders() {
        assert!(!Hud::default().show_help);
        assert!(help_lines().iter().all(|line| !line.is_empty() && line.is_ascii()));

        let mut hud = Hud { show_help: true, ..Hud::default() };
        let sim = GameSim::new(crate::voxel::r#gen::generate_level(1, 1));
        let ctx = egui::Context::default();
        let mut out = ctx.run_ui(egui::RawInput::default(), |ctx| {
            egui::CentralPanel::default().show(ctx, |ui| {
                let _ = draw(ui, &sim, &mut hud);
            });
        });
        out.textures_delta.clear();
        assert!(include_str!("hud.rs").is_ascii());
    }

    #[test]
    fn victory_overlay_and_source_are_strictly_ascii() {
        assert!(include_str!("hud.rs").is_ascii());
        let mut sim = GameSim::new(crate::voxel::r#gen::generate_level(1, 1));
        sim.status = GameStatus::Won;
        sim.saved = sim.level.quota;
        let hud = Hud { auto_status: "AUTO: RESCUE COMPLETE".to_string(), ..Hud::default() };
        let lines = victory_telemetry(&sim, &hud);
        assert_eq!(lines.len(), 2);
        assert!(lines.iter().all(|line| line.is_ascii()));
        assert!(lines[0].contains("SAVED"));
        assert!(lines[0].contains("LOST 0"));
        assert!(lines[0].contains("TIME"));
        assert_eq!(lines[1], hud.auto_status);
        assert!(("*".repeat(sim.victory_stars() as usize)).is_ascii());
    }

    #[test]
    fn best_stars_badge_is_clamped_and_strictly_ascii() {
        assert_eq!(best_stars_text(0), "");
        assert_eq!(best_stars_text(1), "BEST *");
        assert_eq!(best_stars_text(2), "BEST **");
        assert_eq!(best_stars_text(3), "BEST ***");
        assert_eq!(best_stars_text(9), "BEST ***");
        assert!(include_str!("hud.rs").is_ascii());
    }

    #[test]
    fn star_chart_modal_lists_planets_with_ascii_badges() {
        assert!(!Hud::default().show_star_chart);
        assert!(Hud::default().star_chart.is_empty());
        assert_eq!(star_rating_text(0), "---");
        assert_eq!(star_rating_text(1), "*");
        assert_eq!(star_rating_text(2), "**");
        assert_eq!(star_rating_text(3), "***");
        assert_eq!(star_rating_text(9), "***");
        assert!([star_rating_text(0), star_rating_text(1), star_rating_text(2), star_rating_text(3)].iter().all(|text| text.is_ascii()));

        let star_chart: Vec<StarChartEntry> = (1..=12).map(|planet| StarChartEntry {
            planet,
            theme_name: crate::voxel::PlanetTheme::ALL[(planet - 1) as usize % crate::voxel::PlanetTheme::ALL.len()].name(),
            difficulty: crate::sim::Level::difficulty(planet),
            stars: ((planet % 4) as u8).min(3),
            zero_casualty: planet % 2 == 0,
            best_skills: Some(2 + planet % 5),
            par_skills: crate::sim::planet_par_skills(planet),
            has_replay: planet % 3 == 0,
        }).collect();
        assert_eq!(star_chart.len(), 12);
        assert!(star_chart.iter().all(|entry| entry.theme_name.is_ascii() && entry.difficulty.is_ascii()));

        let mut hud = Hud { show_star_chart: true, star_chart, ..Hud::default() };
        let sim = GameSim::new(crate::voxel::r#gen::generate_level(1, 1));
        let ctx = egui::Context::default();
        // Render smoke test: the modal must draw without panicking.
        let mut out = ctx.run_ui(egui::RawInput::default(), |ctx| {
            egui::CentralPanel::default().show(ctx, |ui| draw(ui, &sim, &mut hud));
        });
        out.textures_delta.clear();
        // Badge formatting is strictly ASCII and bounded by par.
        for entry in &hud.star_chart {
            let par_met = entry.best_skills.is_some_and(|skills| skills <= entry.par_skills);
            assert_eq!(par_met, entry.best_skills.unwrap_or(u32::MAX) <= entry.par_skills);
            assert!(star_rating_text(entry.stars).is_ascii());
        }
        assert!(include_str!("hud.rs").is_ascii());
    }

    #[test]
    fn fps_label_is_strictly_ascii_bounded_and_hidden_at_threshold() {
        assert_eq!(fps_text(60.0), "60 FPS | 16.7 ms");
        assert_eq!(fps_text(f32::INFINITY), "1000 FPS | 1.0 ms");
        assert_eq!(fps_text(f32::NAN), "");
        assert_eq!(fps_text(0.5), "");
        assert!(fps_text(1000.0).len() <= 20);
        assert!([fps_text(60.0), fps_text(f32::INFINITY)].iter().all(|text| text.is_ascii()));
        assert!(include_str!("hud.rs").is_ascii());
    }

    #[test]
    fn hidden_hud_is_not_default_and_emits_no_actions() {
        let mut hud = Hud::default();
        assert!(!hud.hidden);
        hud.hidden = true;
        let sim = GameSim::new(crate::voxel::r#gen::generate_level(1, 1));
        let ctx = egui::Context::default();
        let mut out = ctx.run_ui(egui::RawInput::default(), |ctx| {
            egui::CentralPanel::default().show(ctx, |ui| {
                assert!(draw(ui, &sim, &mut hud).is_empty());
            });
        });
        out.textures_delta.clear();
        assert!(include_str!("hud.rs").is_ascii());
    }

    #[test]
    fn warp_bar_is_strictly_ascii_and_animates_over_time() {
        assert_eq!(warp_bar_text(0.0), "[>         ]");
        assert_eq!(warp_bar_text(0.45), "[====>     ]");
        assert_ne!(warp_bar_text(0.0), warp_bar_text(0.35));
        let samples: Vec<String> = (0..40).map(|index| warp_bar_text(index as f32 * 0.13)).collect();
        assert!(samples.iter().all(|bar| bar.is_ascii() && bar.len() == 12 && bar.starts_with('[') && bar.ends_with(']')));
        assert!(samples.windows(2).any(|pair| pair[0] != pair[1]), "bar must animate over time");
        for elapsed in [-1.0, 0.0, f32::NAN, f32::INFINITY, 123.456] {
            let bar = warp_bar_text(elapsed);
            assert!(bar.is_ascii() && bar.len() == 12);
        }
        let mut hud = Hud { loading_text: "WARPING TO PLANET #3 (MEDIUM)  [1.2s]".to_string(), loading_elapsed: 1.2, ..Hud::default() };
        let sim = GameSim::new(crate::voxel::r#gen::generate_level(1, 1));
        let ctx = egui::Context::default();
        // Render smoke test: the warp overlay must draw without panicking.
        let mut out = ctx.run_ui(egui::RawInput::default(), |ctx| {
            egui::CentralPanel::default().show(ctx, |ui| {
                let _ = draw(ui, &sim, &mut hud);
            });
        });
        out.textures_delta.clear();
        assert!(include_str!("hud.rs").is_ascii());
    }

    #[test]
    fn scanner_labels_are_ascii_warm_cold_and_bearing() {
        let warm = crate::sim::ScannerPing { ship_tile: crate::voxel::TileCoord::new(crate::voxel::Face::PosY, 1, 1), distance_tiles: 14, warm: true, bearing: Some((1, 0)) };
        let cold = crate::sim::ScannerPing { bearing: None, warm: false, ..warm };
        assert_eq!(scanner_text(warm), "PING: WARM (14 tiles EAST)");
        assert_eq!(scanner_text(cold), "PING: COLD (14 tiles UNDER)");
        assert!(scanner_text(cold).is_ascii());
    }

    #[test]
    fn bot_pill_label_is_ascii_and_distinguishes_states() {
        let tile = |u| crate::voxel::TileCoord::new(crate::voxel::Face::PosY, u, 1);
        let mut marching = crate::sim::Bot::new(1, tile(1), (1, 0), 7);
        let mut falling = crate::sim::Bot::new(2, tile(2), (1, 0), 7);
        falling.state = BotState::Falling;
        let mut rescued = crate::sim::Bot::new(3, tile(3), (1, 0), 7);
        rescued.state = BotState::Rescued;
        let mut splatted = crate::sim::Bot::new(4, tile(4), (1, 0), 7);
        splatted.state = BotState::Splatted;
        let mut hazard = crate::sim::Bot::new(5, tile(5), (1, 0), 7);
        hazard.state = BotState::LostToHazard;
        let labels = [bot_pill_label(&marching), bot_pill_label(&falling), bot_pill_label(&rescued), bot_pill_label(&splatted), bot_pill_label(&hazard)];
        assert_eq!(labels, ["B1:M", "B2:F", "B3:OK", "B4:X", "B5:H"]);
        assert!(labels.iter().all(|label| label.is_ascii()));
        // Assigned skills append deterministic ASCII suffixes in SkillKind::ALL order.
        marching.skills.insert(SkillKind::Climber);
        marching.skills.insert(SkillKind::Floater);
        assert_eq!(bot_pill_label(&marching), "B1:M[CLM][FLT]");
        let tooltip = bot_tooltip(&marching);
        assert!(tooltip.is_ascii());
        assert!(tooltip.contains("BOT 1") && tooltip.contains("MARCHING") && tooltip.contains("Climber, Floater"));
        assert!(bot_tooltip(&hazard).contains("LOST TO HAZARD"));
    }

    #[test]
    fn m150_planet_intel_text_is_ascii_and_summarizes_features() {
        // Hardcoded deterministic intel lines for planets 1..=8 at seed 1
        // (themes cycle Terran/Archipelago/FrozenAlpine/VolcanicIron/AetherDesert).
        let expected: [(u32, &str); 8] = [
            (1, "INTEL: BOOST | MAGNET | SHIELD"),
            (2, "INTEL: WIND | ANTI-G | SHIELD"),
            (3, "INTEL: ICE | WIND | BOULDER"),
            (4, "INTEL: SLOW | HIGH-G | EMP | BOULDER | METEOR"),
            (5, "INTEL: BOOST | SLOW | ANTI-G | TURRET | WHIRLWIND | SHUTTLE"),
            (6, "INTEL: OBSIDIAN-RIDGE | BOOST | MAGNET | SHIELD | SENTINEL | SAT-CRASH | SHUTTLE"),
            (7, "INTEL: WIND | ANTI-G | SHIELD | ARC-FENCE | SENTINEL | WHIRLWIND | LIGHTNING"),
            (8, "INTEL: OBSIDIAN-RIDGE | ICE | WIND | BOULDER | WHIRLWIND | LIGHTNING | JUMP"),
        ];
        for (planet, expected_text) in expected {
            let level = crate::voxel::r#gen::generate_level(planet, 1);
            let text = planet_intel_text(&level);
            assert!(text.is_ascii(), "planet {planet}: intel not ASCII: {text}");
            assert_eq!(text, expected_text, "planet {planet}");
        }
        // Absolute tag spot-checks independent of the hardcoded lines.
        let p3 = planet_intel_text(&crate::voxel::r#gen::generate_level(3, 1));
        assert!(p3.contains("ICE") && p3.contains("BOULDER"), "frozen alpine tags: {p3}");
        let p6 = planet_intel_text(&crate::voxel::r#gen::generate_level(6, 1));
        assert!(p6.contains("OBSIDIAN-RIDGE") && p6.contains("SAT-CRASH"), "hard terran tags: {p6}");
        let p4 = planet_intel_text(&crate::voxel::r#gen::generate_level(4, 1));
        assert!(p4.contains("METEOR") && p4.contains("EMP"), "volcanic iron tags: {p4}");
        // Render smoke test: the intel strip must draw without panicking.
        let sim = GameSim::new(crate::voxel::r#gen::generate_level(4, 1));
        let ctx = egui::Context::default();
        let mut hud = Hud::default();
        let mut out = ctx.run_ui(egui::RawInput::default(), |ctx| {
            egui::CentralPanel::default().show(ctx, |ui| {
                let _ = draw(ui, &sim, &mut hud);
            });
        });
        out.textures_delta.clear();
        assert!(include_str!("hud.rs").is_ascii());
    }

    #[test]
    fn can_redo_defaults_to_false() {
        assert!(!Hud::default().can_redo);
    }

    #[test]
    fn m144_debrief_replay_code_and_star_chart_rep_badge_render_ascii() {
        // Truncation helper: full code at <= 32 chars, first 28 + `...` beyond.
        let short = "LB1:P1:S1:T99:0:0:BLK";
        assert_eq!(debrief_replay_label(short), short);
        let long = format!("{short}0123456789012345678901234567890");
        assert!(long.len() > 32);
        let label = debrief_replay_label(&long);
        assert_eq!(label.len(), 31);
        assert!(label.starts_with(&long[..28]) && label.ends_with("..."));
        assert!(label.is_ascii());

        let mut sim = GameSim::new(crate::voxel::r#gen::generate_level(1, 1));
        sim.status = GameStatus::Won;
        sim.saved = sim.level.quota;
        let star_chart: Vec<StarChartEntry> = (1..=12).map(|planet| StarChartEntry {
            planet,
            theme_name: crate::voxel::PlanetTheme::ALL[(planet - 1) as usize % crate::voxel::PlanetTheme::ALL.len()].name(),
            difficulty: crate::sim::Level::difficulty(planet),
            stars: 2,
            zero_casualty: false,
            best_skills: None,
            par_skills: crate::sim::planet_par_skills(planet),
            has_replay: planet % 3 == 0,
        }).collect();
        assert!(star_chart.iter().any(|entry| entry.has_replay));

        let ctx = egui::Context::default();
        // Both copy states must render the debrief row + star chart badges.
        for replay_copied in [false, true] {
            let mut hud = Hud {
                show_star_chart: true,
                star_chart: star_chart.clone(),
                debrief_replay_code: short.to_string(),
                replay_copied,
                ..Hud::default()
            };
            let mut out = ctx.run_ui(egui::RawInput::default(), |ctx| {
                egui::CentralPanel::default().show(ctx, |ui| draw(ui, &sim, &mut hud));
            });
            out.textures_delta.clear();
        }
        // Empty code keeps the debrief row hidden.
        let mut hud = Hud { show_star_chart: true, star_chart, ..Hud::default() };
        assert!(hud.debrief_replay_code.is_empty());
        let mut out = ctx.run_ui(egui::RawInput::default(), |ctx| {
            egui::CentralPanel::default().show(ctx, |ui| draw(ui, &sim, &mut hud));
        });
        out.textures_delta.clear();
        assert!(include_str!("hud.rs").is_ascii());
    }

    #[test]
    fn replay_banner_and_debrief_watch_button_render_ascii() {
        assert!(Hud::default().replay_status.is_empty());
        let sim = GameSim::new(crate::voxel::r#gen::generate_level(1, 1));
        let ctx = egui::Context::default();

        // Active replay mode: the top-bar pill + [STOP] must render without panic.
        let mut hud = Hud { replay_status: "REPLAY [10/100t | 1/3]".to_string(), ..Hud::default() };
        assert!(hud.replay_status.is_ascii());
        let mut out = ctx.run_ui(egui::RawInput::default(), |ctx| {
            egui::CentralPanel::default().show(ctx, |ui| draw(ui, &sim, &mut hud));
        });
        out.textures_delta.clear();

        // Debrief modes: both Won and Lost cards must render the WATCH REPLAY button.
        for status in [GameStatus::Won, GameStatus::Lost] {
            let mut sim = GameSim::new(crate::voxel::r#gen::generate_level(1, 1));
            sim.status = status;
            sim.saved = sim.level.quota;
            let mut hud = Hud::default();
            let mut out = ctx.run_ui(egui::RawInput::default(), |ctx| {
                egui::CentralPanel::default().show(ctx, |ui| draw(ui, &sim, &mut hud));
            });
            out.textures_delta.clear();
        }
        // The help overlay stays strictly ASCII with the replay line included.
        assert!(help_lines().iter().all(|line| line.is_ascii()));
        assert!(help_lines().iter().any(|line| line.contains("WATCH REPLAY")));
        assert!(include_str!("hud.rs").is_ascii());
    }

    #[test]
    fn roster_and_redo_strip_render_ascii_with_multiple_bots() {
        let tile = |u| crate::voxel::TileCoord::new(crate::voxel::Face::PosY, u, 1);
        let mut sim = GameSim::new(crate::voxel::r#gen::generate_level(1, 1));
        sim.bots.clear();
        let mut rescued = crate::sim::Bot::new(7, tile(7), (1, 0), 7);
        rescued.state = BotState::Rescued;
        rescued.skills.insert(SkillKind::Blocker);
        sim.bots.push(rescued);
        let mut falling = crate::sim::Bot::new(8, tile(8), (1, 0), 7);
        falling.state = BotState::Falling;
        falling.bomb_ticks = Some(4);
        sim.bots.push(falling);
        // Smoke-render the roster + Redo button in both redo states; clearing
        // textures_delta keeps epaint's debug-mode Drop assertion happy.
        for can_redo in [false, true] {
            let mut hud = Hud { can_redo, selected_id: 7, ..Hud::default() };
            let ctx = egui::Context::default();
            let mut out = ctx.run_ui(egui::RawInput::default(), |ctx| {
                egui::CentralPanel::default().show(ctx, |ui| draw(ui, &sim, &mut hud));
            });
            out.textures_delta.clear();
        }
        assert_eq!(bot_pill_label(&sim.bots[0]), "B7:OK[BLK]");
        assert_eq!(bot_pill_label(&sim.bots[1]), "B8:F");
        assert!(bot_pill_label(&sim.bots[0]).is_ascii() && bot_pill_label(&sim.bots[1]).is_ascii());
        assert!(bot_tooltip(&sim.bots[1]).contains("BOMB ACTIVE"));
    }
}
