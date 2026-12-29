use glam::{Mat3, Mat4, Vec3};

use crate::sim::{Bot, BotState, GameSim, GameStatus, Hazard, LightningPhase, MeteorPhase, SatellitePhase, SkillKind, TurretPhase, TrapState, VoxelEventKind, ZoneKind};
use crate::voxel::{surface_pos_for, sphere_to_tile, PlanetTheme, TileCoord, World};
use crate::render::models::ModelId;
use super::bots::{bot_frame, bot_position};
use super::frame_at_forward;
use super::{cube, frame, frame_at, EInst, SCANNER_DURATION_TICKS, SCANNER_RADIUS_TILES};

pub fn skill_particles(world: &World, bot: &Bot, frame_alpha: f32, phase: f32) -> Vec<EInst> {
    let position = bot_position(world, bot, frame_alpha);
    let up = position.normalize();
    let base = bot_frame(position, up, bot, frame_alpha, 0.0, 1.0);
    let digger = bot.skills.contains(&SkillKind::Digger);
    let color = if digger { [1.0, 0.62, 0.12] }
        else if bot.skills.contains(&SkillKind::Builder) { [0.15, 0.85, 1.0] }
        else { [1.0, 0.25, 0.06] };
    (0..6).map(|i| {
        let side = (i as f32 - 2.5) * 0.09;
        let travel = phase * 0.42;
        let offset = if digger {
            Vec3::new(side, -0.08 - travel, (i % 2) as f32 * 0.08 - 0.04)
        } else {
            Vec3::new(side, 0.10 + phase * 0.18, 0.25 + travel)
        };
        cube(base * Mat4::from_translation(offset)
            * Mat4::from_scale(Vec3::splat(0.045 + 0.025 * (1.0 - phase))), color, 3.2)
    }).collect()
}

pub fn skill_active_accents(world: &World, bot: &Bot, tick: u32, frame_alpha: f32) -> Vec<EInst> {
    let builder = bot.skills.contains(&SkillKind::Builder);
    let excavator = [SkillKind::Basher, SkillKind::Digger, SkillKind::Miner]
        .into_iter()
        .any(|skill| bot.skills.contains(&skill));
    let climber = bot.state == BotState::Marching && bot.skills.contains(&SkillKind::Climber);
    let floater = bot.state == BotState::Falling && bot.skills.contains(&SkillKind::Floater);
    if !builder && !excavator && !climber && !floater {
        return Vec::new();
    }
    let position = bot_position(world, bot, frame_alpha);
    let base = bot_frame(position, position.normalize(), bot, frame_alpha, 0.0, 1.0);
    let time = tick as f32 + frame_alpha;
    if climber || floater {
        return (0..2).map(|i| {
            let seed = bot.id as f32 * 0.618_034 + i as f32 * 0.37;
            let flicker = 0.5 + 0.5 * (time * 8.0 + seed).sin();
            let (offset, scale, color, glow) = if climber {
                (Vec3::new((i as f32 - 0.5) * 0.12, 0.22 + i as f32 * 0.10, 0.34),
                    Vec3::new(0.028, 0.018, 0.065 + flicker * 0.02), [0.52, 0.78, 1.0], 1.8 + flicker)
            } else {
                (Vec3::new((i as f32 - 0.5) * 0.26, -0.16 - i as f32 * 0.08 - flicker * 0.04, 0.0),
                    Vec3::splat(0.025 + flicker * 0.01), [0.24, 0.94, 1.0], 2.0 + flicker)
            };
            cube(base * Mat4::from_translation(offset) * Mat4::from_scale(scale), color, glow)
        }).collect();
    }
    let color = if builder { [0.15, 0.85, 1.0] } else { [1.0, 0.62, 0.12] };
    (0..2).map(|i| {
        let seed = bot.id as f32 * 0.618_034 + i as f32 * 0.37;
        let flicker = 0.5 + 0.5 * (time * 8.0 + seed).sin();
        let offset = if builder {
            Vec3::new((i as f32 - 0.5) * 0.07, 0.16 + i as f32 * 0.05,
                0.38 + 0.06 * flicker)
        } else {
            Vec3::new((i as f32 - 0.5) * 0.08, -0.10 - i as f32 * 0.06,
                0.24 + 0.05 * flicker)
        };
        cube(base * Mat4::from_translation(offset) * Mat4::from_scale(Vec3::splat(0.025 + 0.01 * flicker)),
            color, 1.8 + flicker)
    }).collect()
}
pub fn voxel_event_vfx(world: &World, sim: &GameSim, frame_alpha: f32) -> Vec<EInst> {
    let mut out = Vec::new();
    for event in &sim.level.voxel_events {
        let age = sim.tick.saturating_sub(event.tick);
        if age > 12 {
            continue;
        }
        let t = ((age as f32 + frame_alpha.clamp(0.0, 1.0)) / 12.0).clamp(0.0, 1.0);
        let base = frame(world, event.tile, (1, 0), 0.04, 1.0);
        match event.kind {
            VoxelEventKind::Build => {
                for side in 0..4 {
                    let angle = side as f32 * std::f32::consts::FRAC_PI_2;
                    let color = if side % 2 == 0 { [0.15, 0.90, 1.0] } else { [1.0, 0.68, 0.16] };
                    out.push(cube(base * Mat4::from_rotation_y(angle)
                        * Mat4::from_translation(Vec3::new(0.38, 0.0, 0.0))
                        * Mat4::from_scale(Vec3::new(0.18, 0.025, 0.035)), color, 3.4));
                }
                for beam in 0..4 {
                    let angle = beam as f32 * std::f32::consts::FRAC_PI_2 + 0.78;
                    let offset = Vec3::new(angle.cos() * 0.28, 0.12 + t * 0.72, angle.sin() * 0.28);
                    out.push(cube(base * Mat4::from_translation(offset)
                        * Mat4::from_scale(Vec3::new(0.07, 0.06 + t * 0.12, 0.07)),
                        [0.25, 0.95, 1.0], 3.8 - t));
                }
            }
            VoxelEventKind::Debris => {
                for shard in 0..8 {
                    let angle = shard as f32 / 8.0 * std::f32::consts::TAU;
                    let radius = 0.08 + t * (0.38 + (shard % 3) as f32 * 0.06);
                    let offset = Vec3::new(angle.cos() * radius,
                        0.12 + t * 0.95 - t * t * 0.85, angle.sin() * radius);
                    out.push(cube(base * Mat4::from_rotation_y(angle + t * 5.0)
                        * Mat4::from_translation(offset)
                        * Mat4::from_scale(Vec3::splat(0.075 - t * 0.025)),
                        [0.55, 0.42, 0.30], 0.5 + (1.0 - t)));
                }
            }
            VoxelEventKind::Blast => {
                for segment in 0..16 {
                    let angle = segment as f32 / 16.0 * std::f32::consts::TAU;
                    out.push(cube(base * Mat4::from_rotation_y(angle)
                        * Mat4::from_translation(Vec3::new(0.08 + t * 1.15, 0.02, 0.0))
                        * Mat4::from_scale(Vec3::new(0.18, 0.035, 0.07)),
                        [1.0, 0.38 + 0.35 * (1.0 - t), 0.06], 4.0 - t * 1.8));
                }
                for spark in 0..10 {
                    let angle = spark as f32 / 10.0 * std::f32::consts::TAU;
                    let radius = 0.12 + t * 0.50;
                    let offset = Vec3::new(angle.cos() * radius, 0.10 + t * (0.65 + (spark % 3) as f32 * 0.15), angle.sin() * radius);
                    out.push(cube(base * Mat4::from_translation(offset)
                        * Mat4::from_scale(Vec3::splat(0.035)), [1.0, 0.72, 0.16], 4.0));
                }
            }
            VoxelEventKind::Collapse => {
                for chunk in 0..6 {
                    let angle = chunk as f32 / 6.0 * std::f32::consts::TAU;
                    let radius = 0.05 + t * 0.32;
                    let offset = Vec3::new(angle.cos() * radius, 0.10 - t * t * 0.85, angle.sin() * radius);
                    out.push(cube(base * Mat4::from_rotation_y(angle + t * 7.0)
                        * Mat4::from_rotation_x(t * 4.0)
                        * Mat4::from_translation(offset)
                        * Mat4::from_scale(Vec3::new(0.12, 0.08, 0.10)),
                        [0.82, 0.52, 0.20], 0.8));
                }
                for dust in 0..6 {
                    let angle = dust as f32 / 6.0 * std::f32::consts::TAU + 0.4;
                    let radius = 0.10 + t * 0.45;
                    let offset = Vec3::new(angle.cos() * radius, 0.05 + t * 0.22, angle.sin() * radius);
                    out.push(cube(base * Mat4::from_translation(offset)
                        * Mat4::from_scale(Vec3::splat(0.10 + t * 0.12)),
                        [0.65, 0.48, 0.28], (1.0 - t) * 0.7));
                }
            }
        }
    }
    out
}

pub fn ship_launch_offset(position: Vec3, won: bool, frame_alpha: f32) -> Vec3 {
    if !won { return Vec3::ZERO; }
    let t = frame_alpha.clamp(0.0, 1.0);
    position.normalize() * (12.0 * t)
}

pub fn ship_idle_ion_wisps(world: &World, sim: &GameSim, frame_alpha: f32) -> Vec<EInst> {
    if sim.status != GameStatus::Running
        || !sim.level.revealed.contains(&sim.level.ship_tile)
    {
        return Vec::new();
    }
    let time = sim.tick as f32 + frame_alpha;
    let pulse = 0.5 + 0.5 * (time * 4.0).sin();
    let base = frame(world, sim.level.ship_tile, (1, 0), 0.0, 1.0);
    (0..2).map(|i| {
        let offset = Vec3::new((i as f32 - 0.5) * 0.23, 0.27, -0.59 - pulse * 0.025);
        cube(base * Mat4::from_translation(offset)
            * Mat4::from_scale(Vec3::new(0.038 + pulse * 0.008, 0.038 + pulse * 0.008, 0.10 + pulse * 0.035)),
            [0.18, 0.90, 1.0], 1.4 + pulse * 0.8)
    }).collect()
}

pub fn ship_liftoff_plume(world: &World, sim: &GameSim, frame_alpha: f32) -> Vec<EInst> {
    if sim.status != GameStatus::Won || !sim.level.revealed.contains(&sim.level.ship_tile) {
        return Vec::new();
    }
    let t = frame_alpha.clamp(0.0, 1.0);
    if t <= 0.01 { return Vec::new(); }
    let up = sim.level.ship_tile.normal();
    let base = surface_pos_for(sim.level.ship_tile, world.height(sim.level.ship_tile));
    let launch_height = 12.0 * t;
    let tangent_frame = frame_at(base, up, sim.level.ship_tile, (1, 0), 0.0, 1.0);
    (0..8).map(|i| {
        let frac = (i as f32 + 0.5) / 8.0;
        let height = (launch_height * (1.0 - frac * 0.88)).max(0.15);
        let wobble = i as f32 * 1.9 + t * 14.0;
        let offset = Vec3::new(wobble.sin() * 0.08 * frac, height, wobble.cos() * 0.08 * frac);
        let radius = 0.10 + 0.14 * frac;
        let blend = ((frac - 0.45) / 0.55).clamp(0.0, 1.0);
        let cyan = [0.45, 0.96, 1.0];
        let amber = [1.0, 0.68, 0.18];
        let color = [
            cyan[0] * (1.0 - blend) + amber[0] * blend,
            cyan[1] * (1.0 - blend) + amber[1] * blend,
            cyan[2] * (1.0 - blend) + amber[2] * blend,
        ];
        cube(tangent_frame * Mat4::from_translation(offset)
            * Mat4::from_scale(Vec3::new(radius, 0.22 + 0.12 * t, radius)), color, 3.6 - 1.6 * frac)
    }).collect()
}

pub fn ship_liftoff_shockwave(world: &World, sim: &GameSim, frame_alpha: f32) -> Vec<EInst> {
    if sim.status != GameStatus::Won || !sim.level.revealed.contains(&sim.level.ship_tile) {
        return Vec::new();
    }
    let t = frame_alpha.clamp(0.0, 1.0);
    let up = sim.level.ship_tile.normal();
    let base = surface_pos_for(sim.level.ship_tile, world.height(sim.level.ship_tile));
    let tangent_frame = frame_at(base, up, sim.level.ship_tile, (1, 0), 0.08, 1.0);
    let radius = 0.75 + t * 2.4;
    (0..16).map(|i| {
        let angle = i as f32 / 16.0 * std::f32::consts::TAU;
        let matrix = tangent_frame * Mat4::from_rotation_y(angle)
            * Mat4::from_translation(Vec3::new(radius, 0.0, 0.0))
            * Mat4::from_scale(Vec3::new(0.20 + 0.12 * t, 0.04, 0.11));
        cube(matrix, [0.35, 0.92, 1.0], (2.8 * (1.0 - 0.55 * t)).max(0.8))
    }).collect()
}

pub fn victory_fireworks(world: &World, sim: &GameSim, frame_alpha: f32) -> Vec<EInst> {
    if sim.status != GameStatus::Won || !sim.level.revealed.contains(&sim.level.ship_tile) {
        return Vec::new();
    }
    let t = frame_alpha.clamp(0.0, 1.0);
    let up = sim.level.ship_tile.normal();
    let tangent = up.cross(Vec3::Y).normalize_or(up.cross(Vec3::X).normalize());
    let bitangent = up.cross(tangent).normalize();
    let base = surface_pos_for(sim.level.ship_tile, world.height(sim.level.ship_tile));
    let center = base + ship_launch_offset(base, true, t);
    let colors = [[0.15, 0.92, 1.0], [1.0, 0.80, 0.14], [0.18, 1.0, 0.45]];
    (0..18).map(|i| {
        let ring = i / 6;
        let angle = (i % 6) as f32 / 6.0 * std::f32::consts::TAU + ring as f32 * 0.35;
        let radius = 0.35 + t * (1.2 + ring as f32 * 0.45);
        let offset = (tangent * angle.cos() + bitangent * angle.sin()) * radius + up * ring as f32 * 0.18;
        cube(Mat4::from_translation(center + offset) * Mat4::from_scale(Vec3::splat(0.09)), colors[i % 3], 3.8)
    }).collect()
}
pub fn scanner_pulse(world: &World, sim: &GameSim, scanner_until_tick: u32) -> Vec<EInst> {
    if sim.tick > scanner_until_tick || scanner_until_tick == 0 {
        return Vec::new();
    }
    let start = scanner_until_tick.saturating_sub(SCANNER_DURATION_TICKS);
    let elapsed = sim.tick.saturating_sub(start);
    let progress = elapsed as f32 / SCANNER_DURATION_TICKS as f32;
    let origin = sim.bots.iter().find(|bot| bot.alive()).map(|bot| bot.tile).unwrap_or(sim.level.pod_tile);
    let up = origin.normal();
    let tangent = up.cross(Vec3::Y).normalize_or(up.cross(Vec3::X).normalize());
    let bitangent = up.cross(tangent).normalize();
    let radius = SCANNER_RADIUS_TILES * progress;
    let ping = sim.scanner_ping();
    let color = if ping.warm { [1.0, 0.38, 0.08] } else { [0.12, 0.48, 1.0] };
    (0..20).map(|i| {
        let angle = i as f32 / 20.0 * std::f32::consts::TAU;
        let direction = tangent * angle.cos() + bitangent * angle.sin();
        let tile = sphere_to_tile(up + direction * radius);
        let lift = 0.28 + (1.0 - progress) * 0.35;
        cube(frame(world, tile, (1, 0), lift, 0.16 + 0.12 * (1.0 - progress)), color, 2.2)
    }).collect()
}
pub fn drop_pod_deploy_pulse(world: &World, sim: &GameSim, frame_alpha: f32) -> Vec<EInst> {
    if sim.status != GameStatus::Running
        || sim.spawned >= sim.level.drop_count as u64
        || sim.tick % 8 >= 3
    {
        return Vec::new();
    }
    let phase = ((sim.tick % 8) as f32 + frame_alpha.clamp(0.0, 1.0)) / 3.0;
    let radius = 0.42 + phase * 0.48;
    let glow = 2.6 * (1.0 - phase * 0.5);
    let base = frame(world, sim.level.pod_tile, (1, 0), 0.05, 1.0);
    (0..10).map(|i| {
        let angle = i as f32 / 10.0 * std::f32::consts::TAU;
        let color = if i % 2 == 0 { [0.15, 0.9, 1.0] } else { [1.0, 0.78, 0.12] };
        cube(base * Mat4::from_rotation_y(angle)
            * Mat4::from_translation(Vec3::new(radius, 0.0, 0.0))
            * Mat4::from_scale(Vec3::new(0.12, 0.025, 0.055)), color, glow)
    }).collect()
}

pub fn drop_pod_hatch_sparks(world: &World, sim: &GameSim, frame_alpha: f32) -> Vec<EInst> {
    if sim.status != GameStatus::Running
        || sim.spawned >= sim.level.drop_count as u64
        || !sim.level.revealed.contains(&sim.level.pod_tile)
    {
        return Vec::new();
    }
    let time = sim.tick as f32 + frame_alpha;
    let base = frame(world, sim.level.pod_tile, sim.level.initial_direction, 0.0, 1.0);
    (0..3).map(|i| {
        let phase = (time * 0.65 + i as f32 / 3.0).fract();
        let angle = i as f32 / 3.0 * std::f32::consts::TAU;
        let radial = 0.08 + phase * 0.20;
        let offset = Vec3::new(
            angle.cos() * radial,
            0.34 + phase * 0.38,
            0.30 + angle.sin() * radial,
        );
        cube(base * Mat4::from_translation(offset)
            * Mat4::from_scale(Vec3::splat(0.032 * (1.0 - phase * 0.5))),
            [1.0, 0.78, 0.24], 2.0 + (1.0 - phase) * 1.2)
    }).collect()
}

pub fn ship_boarding_beam(world: &World, sim: &GameSim, frame_alpha: f32) -> Vec<EInst> {
    if sim.status != GameStatus::Running
        || sim.saved == 0
        || !sim.level.revealed.contains(&sim.level.ship_tile)
    {
        return Vec::new();
    }
    let time = crate::render::render_time(sim.tick, frame_alpha);
    let base = frame(world, sim.level.ship_tile, (1, 0), 0.0, 1.0);
    (0..3).flat_map(|ring| {
        let phase = (time * 0.9 + ring as f32 / 3.0).fract();
        let y = 0.08 + phase * 0.62;
        let radius = 0.42 - phase * 0.14;
        let emissive = 2.8 * (1.0 - phase * 0.55);
        (0..4).map(move |seg| {
            let angle = seg as f32 * std::f32::consts::FRAC_PI_2 + time * 1.2 + ring as f32 * 0.5;
            cube(base * Mat4::from_rotation_y(angle)
                * Mat4::from_translation(Vec3::new(radius, y, 0.0))
                * Mat4::from_scale(Vec3::new(0.16, 0.024, 0.045)),
                [0.22, 0.98, 0.62], emissive)
        })
    }).collect()
}

pub fn gate_open_halo(world: &World, tile: TileCoord, tick: u32, frame_alpha: f32) -> Vec<EInst> {
    let time = tick as f32 + frame_alpha;
    let base = frame(world, tile, (1, 0), 0.0, 1.0);
    let glow = 2.2 + 0.8 * (time * 3.0).sin();
    (0..6).map(|i| {
        let t = i as f32 / 5.0;
        let offset = Vec3::new((t - 0.5) * 0.72, 0.25 + (t * std::f32::consts::PI).sin() * 0.85, 0.0);
        cube(base * Mat4::from_translation(offset) * Mat4::from_scale(Vec3::splat(0.07)),
            [0.1, 1.0, 0.45], glow)
    }).collect()
}

pub fn gate_closed_curtain(world: &World, tile: TileCoord, tick: u32, frame_alpha: f32) -> Vec<EInst> {
    let time = tick as f32 + frame_alpha;
    (0..3).map(|segment| {
        let shimmer = 0.5 + 0.5 * (time * 4.0 + segment as f32 * 0.8).sin();
        let color = if segment % 2 == 0 { [0.12, 0.90, 1.0] } else { [1.0, 0.34, 0.22] };
        let barrier = frame(world, tile, (1, 0), 0.35 + segment as f32 * 0.42, 1.0)
            * Mat4::from_scale(Vec3::new(0.65, 0.020 + shimmer * 0.010, 0.065));
        cube(barrier, color, 2.4 + shimmer * 1.2)
    }).collect()
}

pub fn trap_active_flare(world: &World, tile: TileCoord, frame_alpha: f32) -> Vec<EInst> {
    let pulse = 0.5 + 0.5 * (frame_alpha.clamp(0.0, 1.0) * std::f32::consts::PI).sin();
    vec![
        cube(frame(world, tile, (1, 0), 0.34, 1.0)
            * Mat4::from_scale(Vec3::new(0.13 + pulse * 0.02, 0.055 + pulse * 0.015, 0.13)),
            [1.0, 0.24, 0.08], 3.2 + pulse * 1.4),
        cube(frame(world, tile, (1, 0), 0.39, 1.0)
            * Mat4::from_scale(Vec3::splat(0.065 + pulse * 0.015)),
            [1.0, 0.68, 0.12], 4.0 + pulse * 1.6),
    ]
}

pub fn pressure_plate_state_ring(world: &World, tile: TileCoord, open: bool, tick: u32, frame_alpha: f32) -> Vec<EInst> {
    let time = tick as f32 + frame_alpha;
    let pulse = 0.5 + 0.5 * (time * 2.5).sin();
    let color = if open { [0.10, 1.0, 0.65] } else { [1.0, 0.55, 0.08] };
    let glow = if open { 2.8 } else { 1.8 + pulse * 1.2 };
    let base = frame(world, tile, (1, 0), 0.045, 1.0);
    (0..16).map(|i| {
        let angle = i as f32 / 16.0 * std::f32::consts::TAU;
        let scale = if open { 1.0 } else { 0.85 + pulse * 0.3 };
        let matrix = base * Mat4::from_rotation_y(angle)
            * Mat4::from_translation(Vec3::new(0.48, 0.0, 0.0))
            * Mat4::from_scale(Vec3::new(0.10, 0.018, 0.045) * scale);
        cube(matrix, color, glow)
    }).collect()
}

pub fn scanner_beacon(world: &World, sim: &GameSim, scanner_until_tick: u32) -> Vec<(ModelId, EInst)> {
    if sim.tick > scanner_until_tick || scanner_until_tick == 0 {
        return Vec::new();
    }
    let origin = sim.bots.iter().find(|bot| bot.alive()).map(|bot| bot.tile).unwrap_or(sim.level.pod_tile);
    let up = origin.normal();
    let forward = (sim.level.ship_tile.normal() - up * sim.level.ship_tile.normal().dot(up))
        .normalize_or(up.cross(Vec3::X).normalize());
    let right = up.cross(forward).normalize();
    let base = Mat4::from_translation(frame(world, origin, (1, 0), 2.2, 0.55).w_axis.truncate())
        * Mat4::from_mat3(Mat3::from_cols(right, up, forward))
        * Mat4::from_scale(Vec3::splat(0.55));
    let color = if sim.scanner_ping().warm { [1.0, 0.72, 0.08] } else { [0.15, 0.72, 1.0] };
    vec![(ModelId::HoloArrow, cube(base, color, 3.0))]
}

pub fn portal_ring(world: &World, tile: TileCoord, color: [f32; 3], phase: f32) -> Vec<EInst> {
    let radius = 0.18 + 0.38 * phase;
    let lift = 0.08 + 0.28 * (1.0 - phase);
    (0..16).map(|i| {
        let angle = i as f32 / 16.0 * std::f32::consts::TAU + phase * 0.8;
        let offset = frame(world, tile, (1, 0), lift, 0.055).w_axis.truncate();
        let center = offset + (tile.face.u_axis() * angle.cos() + tile.face.v_axis() * angle.sin()) * radius;
        cube(Mat4::from_translation(center) * frame(world, tile, (1, 0), 0.0, 1.0)
            * Mat4::from_scale(Vec3::splat(0.07)), color, 3.5)
    }).collect()
}

pub fn portal_sparks(world: &World, tile: TileCoord, color: [f32; 3], phase: f32) -> Vec<EInst> {
    let phase = phase.fract();
    let base = frame(world, tile, (1, 0), 0.0, 1.0);
    (0..4).map(|i| {
        let angle = i as f32 / 4.0 * std::f32::consts::TAU + phase * std::f32::consts::TAU;
        let radius = 0.20 - 0.06 * phase;
        let offset = Vec3::new(angle.cos() * radius, 0.08 + phase * 0.62, angle.sin() * radius);
        cube(base * Mat4::from_translation(offset) * Mat4::from_scale(Vec3::splat(0.035)), color, 2.4)
    }).collect()
}

pub fn particle_hash(tile: TileCoord, mote: usize) -> f32 {
    let n = (tile.index() as u32).wrapping_mul(17) ^ (mote as u32 + 1).wrapping_mul(101);
    ((n as f32 * 0.0001 + 0.37).sin() * 0.5 + 0.5).clamp(0.0, 1.0)
}

pub fn ambient_particles(sim: &GameSim, frame_alpha: f32, sun: Vec3) -> Vec<EInst> {
    let world = &sim.level.world;
    let terran = world.theme == PlanetTheme::Terran;
    let oceanic = world.theme == PlanetTheme::Archipelago;
    let volcanic = world.theme == PlanetTheme::VolcanicIron;
    let cryo = world.theme == PlanetTheme::FrozenAlpine;
    let desert = world.theme == PlanetTheme::AetherDesert;
    if !terran && !oceanic && !volcanic && !cryo && !desert {
        return Vec::new();
    }
    let pod_up = sim.level.pod_tile.normal();
    let mut corridor: Vec<TileCoord> = sim.level.revealed.iter().copied()
        .filter(|tile| tile.normal().dot(pod_up) > 0.998 && (!terran || !world.is_water(*tile)))
        .collect();
    corridor.sort_by_key(|tile| tile.index());
    if corridor.is_empty() {
        return Vec::new();
    }
    let time = sim.tick as f32 + frame_alpha;
    let count = if terran || oceanic { 12 } else { 16 };
    (0..count).map(|mote| {
        let tile = corridor[(mote * 11) % corridor.len()];
        let a = particle_hash(tile, mote);
        let b = particle_hash(tile, mote + 31);
        let c = particle_hash(tile, mote + 67);
        let phase = (time * (0.10 + a * 0.08) + b).fract();
        let base = frame(world, tile, (1, 0), 0.0, 1.0);
        let (offset, color, glow) = if terran {
            let y = 0.75 + (time * (0.55 + a * 0.35) + b * std::f32::consts::TAU).sin() * 0.40;
            let glow = if tile.normal().dot(sun) < 0.15 {
                2.2 + (time * 3.0 + b * std::f32::consts::TAU).sin() * 0.8
            } else {
                0.9
            };
            (Vec3::new((phase - 0.5) * 0.7, y, (c - 0.5) * 0.55), [0.82, 0.98, 0.42], glow)
        } else if oceanic {
            (Vec3::new((b - 0.5) * 0.35, 0.25 + phase * 0.70, (c - 0.5) * 0.35), [0.62, 0.94, 1.0], 1.8)
        } else if volcanic {
            (Vec3::new((b - 0.5) * 0.45, 0.12 + phase * 1.25, (c - 0.5) * 0.45), [1.0, 0.32, 0.06], 2.8)
        } else if desert {
            (Vec3::new((phase - 0.5) * 1.4, 0.08 + a * 0.18 + (time + b).sin() * 0.04, (c - 0.5) * 0.35), [1.0, 0.78, 0.36], 1.6)
        } else {
            (Vec3::new((phase - 0.5) * 1.4, 0.18 + a * 0.75 + (time + b).sin() * 0.10, (c - 0.5) * 0.7), [0.55, 0.85, 1.0], 2.8)
        };
        let fade = (phase * std::f32::consts::PI).sin().max(0.15);
        cube(base * Mat4::from_translation(offset) * Mat4::from_scale(Vec3::splat(0.025 + 0.018 * (1.0 - phase))),
            color, if terran || desert { glow } else { glow * fade })
    }).collect()
}
pub fn biome_weather_particles(world: &World, sim: &GameSim, frame_alpha: f32) -> Vec<EInst> {
    if world.cutaway_mode.is_active() {
        return Vec::new();
    }
    let time = sim.tick as f32 + frame_alpha;
    let anchor = sim.bots.iter().find(|bot| bot.alive())
        .map(|bot| bot.tile.normal())
        .unwrap_or_else(|| sim.level.pod_tile.normal());
    let mut corridor: Vec<TileCoord> = sim.level.revealed.iter().copied()
        .filter(|tile| tile.normal().dot(anchor) > 0.995)
        .collect();
    if corridor.is_empty() {
        corridor = sim.level.revealed.iter().copied().collect();
    }
    corridor.sort_by_key(|tile| tile.index());
    if corridor.is_empty() {
        return Vec::new();
    }
    let pick = |mote: usize| corridor[(mote * 11) % corridor.len()];
    let mut out = Vec::new();
    match world.theme {
        PlanetTheme::Terran => {
            for mote in 0..26 {
                let tile = pick(mote);
                let a = particle_hash(tile, mote);
                let b = particle_hash(tile, mote + 31);
                let c = particle_hash(tile, mote + 67);
                let flicker = 0.5 + 0.5 * (time * 2.4 + b * std::f32::consts::TAU).sin();
                let offset = Vec3::new(
                    (time * (0.22 + a * 0.18) + b * std::f32::consts::TAU).sin() * 0.34,
                    0.42 + b * 0.40 + (time * 0.9 + c * 6.0).sin() * 0.10,
                    (time * (0.17 + c * 0.14) + a * std::f32::consts::TAU).cos() * 0.28,
                );
                out.push(cube(frame(world, tile, (1, 0), 0.0, 1.0)
                    * Mat4::from_translation(offset)
                    * Mat4::from_scale(Vec3::splat(0.026 + 0.012 * flicker)),
                    [0.86, 0.94, 0.38], 1.0 + flicker * 0.7));
            }
            for streak in 0..8 {
                let tile = pick(streak + 100);
                let a = particle_hash(tile, streak + 131);
                let phase = (time * (0.55 + a * 0.30) + a * 3.0).fract();
                out.push(cube(frame(world, tile, (1, 0), 0.0, 1.0)
                    * Mat4::from_translation(Vec3::new((a - 0.5) * 0.5, 0.92 - phase * 0.78, 0.0))
                    * Mat4::from_scale(Vec3::new(0.013, 0.11, 0.013)),
                    [0.62, 0.80, 0.94], 1.5));
            }
        }
        PlanetTheme::Archipelago => {
            let coastal: Vec<TileCoord> = corridor.iter().copied()
                .filter(|tile| crate::sim::CARDINALS.iter().any(|(du, dv)| {
                    let (next, _) = crate::voxel::step_tile_with_dir(*tile, *du, *dv);
                    world.is_water(next)
                }))
                .collect();
            let coastal = if coastal.is_empty() { corridor.clone() } else { coastal };
            for mote in 0..28 {
                let tile = coastal[(mote * 7) % coastal.len()];
                let a = particle_hash(tile, mote);
                let b = particle_hash(tile, mote + 41);
                let c = particle_hash(tile, mote + 83);
                let phase = (time * (0.16 + a * 0.10) + b).fract();
                let shimmer = 0.5 + 0.5 * (time * 5.0 + c * std::f32::consts::TAU).sin();
                out.push(cube(frame(world, tile, (1, 0), 0.0, 1.0)
                    * Mat4::from_translation(Vec3::new((phase - 0.5) * 0.9,
                        0.16 + b * 0.34 + shimmer * 0.05, (c - 0.5) * 0.5))
                    * Mat4::from_scale(Vec3::splat(0.024 + shimmer * 0.012)),
                    [0.66, 0.95, 1.0], 1.4 + shimmer));
            }
        }
        PlanetTheme::FrozenAlpine => {
            for flake in 0..32 {
                let tile = pick(flake);
                let a = particle_hash(tile, flake);
                let b = particle_hash(tile, flake + 29);
                let c = particle_hash(tile, flake + 61);
                let phase = (time * (0.10 + a * 0.08) + b).fract();
                let swirl = (time * 1.6 + c * std::f32::consts::TAU).sin() * 0.16;
                let glint = 0.5 + 0.5 * (time * 3.0 + b * std::f32::consts::TAU).sin();
                out.push(cube(frame(world, tile, (1, 0), 0.0, 1.0)
                    * Mat4::from_translation(Vec3::new((phase - 0.5) * 0.6 + swirl,
                        0.88 - phase * 0.80, (c - 0.5) * 0.5 + swirl * 0.5))
                    * Mat4::from_scale(Vec3::splat(0.026 + glint * 0.010)),
                    [0.88, 0.95, 1.0], 1.8 + glint));
            }
        }
        PlanetTheme::VolcanicIron => {
            for mote in 0..30 {
                let tile = pick(mote);
                let a = particle_hash(tile, mote);
                let b = particle_hash(tile, mote + 23);
                let c = particle_hash(tile, mote + 59);
                let phase = (time * (0.14 + a * 0.12) + b).fract();
                let ember = mote % 3 == 0;
                let wobble = (time * 2.2 + c * std::f32::consts::TAU).sin() * (0.10 + phase * 0.10);
                let offset = Vec3::new((b - 0.5) * 0.4 + wobble, 0.06 + phase * 1.15,
                    (c - 0.5) * 0.4 + wobble * 0.6);
                let color = if ember { [1.0, 0.42, 0.08] } else { [0.96, 0.62, 0.20] };
                let glow = if ember { 2.6 + phase * 1.2 } else { 1.2 + (1.0 - phase) * 0.6 };
                let scale = if ember { 0.030 } else { 0.055 - phase * 0.018 };
                out.push(cube(frame(world, tile, (1, 0), 0.0, 1.0)
                    * Mat4::from_translation(offset) * Mat4::from_scale(Vec3::splat(scale)),
                    color, glow));
            }
        }
        PlanetTheme::AetherDesert => {
            for gust in 0..24 {
                let tile = pick(gust);
                let a = particle_hash(tile, gust);
                let b = particle_hash(tile, gust + 17);
                let phase = (time * (0.30 + a * 0.22) + b).fract();
                out.push(cube(frame(world, tile, (1, 0), 0.0, 1.0)
                    * Mat4::from_translation(Vec3::new((phase - 0.5) * 1.5,
                        0.05 + b * 0.14, (a - 0.5) * 0.30))
                    * Mat4::from_scale(Vec3::new(0.20 + a * 0.10, 0.016, 0.030)),
                    [0.93, 0.73, 0.34], 1.3 + b * 0.5));
            }
        }
    }
    out
}
pub fn bot_footstep_wake(world: &World, bot: &Bot, frame_alpha: f32) -> Option<EInst> {
    if bot.state != BotState::Marching
        || bot.prev_tile == bot.tile
        || bot.skills.contains(&SkillKind::Blocker)
        || bot.depth != 0
    {
        return None;
    }
    let (color, glow) = match world.theme {
        PlanetTheme::Terran => ([0.65, 0.56, 0.38], 0.4),
        PlanetTheme::Archipelago => ([0.55, 0.85, 0.92], 0.6),
        PlanetTheme::FrozenAlpine => ([0.82, 0.94, 1.0], 0.8),
        PlanetTheme::VolcanicIron => ([1.0, 0.42, 0.12], 1.4),
        PlanetTheme::AetherDesert => ([0.95, 0.78, 0.42], 0.6),
    };
    let position = bot_position(world, bot, frame_alpha);
    let base = bot_frame(position, position.normalize(), bot, frame_alpha, 0.0, 1.0);
    Some(cube(
        base * Mat4::from_translation(Vec3::new(0.0, 0.05 + frame_alpha * 0.08, -0.26 - frame_alpha * 0.14))
            * Mat4::from_scale(Vec3::splat(0.042 * (1.0 - frame_alpha * 0.6))),
        color,
        glow,
    ))
}
pub fn route_preview_markers(world: &World, sim: &GameSim, route_preview: &[TileCoord]) -> Vec<EInst> {
    route_preview
        .iter()
        .filter(|tile| sim.level.revealed.contains(tile))
        .map(|&tile| {
            cube(
                frame(world, tile, (1, 0), 0.06, 1.0)
                    * Mat4::from_scale(Vec3::new(0.14, 0.04, 0.14)),
                [0.15, 0.85, 1.0],
                2.2,
            )
        })
        .collect()
}

pub fn skill_preview_markers(
    world: &World,
    sim: &GameSim,
    skill_preview: &[TileCoord],
    time: f32,
) -> Vec<EInst> {
    let pulse = 0.5 + 0.5 * (time * 3.2).sin();
    skill_preview
        .iter()
        .filter(|tile| sim.level.revealed.contains(tile))
        .map(|&tile| {
            cube(
                frame(world, tile, (1, 0), 0.18 + pulse * 0.08, 1.0)
                    * Mat4::from_rotation_y(std::f32::consts::FRAC_PI_4)
                    * Mat4::from_scale(Vec3::splat(0.22 + pulse * 0.04)),
                [1.0, 0.72, 0.14],
                2.8 + pulse * 0.8,
            )
        })
        .collect()
}

pub fn skill_blueprint_markers(
    world: &World,
    sim: &GameSim,
    blueprint: &[(TileCoord, SkillKind)],
    time: f32,
) -> Vec<EInst> {
    let pulse = 0.5 + 0.5 * (time * 3.6).sin();
    blueprint
        .iter()
        .filter(|(tile, _)| sim.level.revealed.contains(tile))
        .enumerate()
        .map(|(index, (tile, skill))| {
            let color = match skill {
                SkillKind::Builder => [0.15, 0.90, 1.0],
                SkillKind::Bomber => [1.0, 0.20, 0.28],
                _ => [1.0, 0.72, 0.14],
            };
            let mut marker = cube(
                frame(world, *tile, (1, 0), 0.16 + pulse * 0.09, 1.0)
                    * Mat4::from_rotation_y(time * 1.4 + index as f32 * 0.55)
                    * Mat4::from_scale(Vec3::splat(0.20 + pulse * 0.045)),
                color,
                2.6 + pulse * 1.0,
            );
            marker.anim[3] = 0.42 + pulse * 0.16;
            marker
        })
        .collect()
}

pub fn dynamic_trap_vfx(world: &World, sim: &GameSim, frame_alpha: f32) -> Vec<EInst> {
    let mut out = Vec::new();
    let time = sim.tick as f32 + frame_alpha;
    for (&tile, trap) in &sim.level.traps {
        if !sim.level.revealed.contains(&tile) {
            continue;
        }
        let state = trap.state(sim.tick);
        let base = frame(world, tile, (1, 0), 0.0, 1.0);
        match trap.hazard {
            Hazard::Geyser => {
                let color = match world.theme {
                    PlanetTheme::Terran => [0.42, 0.95, 0.58],
                    PlanetTheme::Archipelago => [0.20, 0.88, 1.0],
                    PlanetTheme::FrozenAlpine => [0.72, 0.90, 1.0],
                    PlanetTheme::VolcanicIron => [1.0, 0.48, 0.12],
                    PlanetTheme::AetherDesert => [1.0, 0.80, 0.38],
                };
                let count = match state {
                    TrapState::Safe => 3,
                    TrapState::Warning => 8,
                    TrapState::Active => 14,
                };
                let height = match state {
                    TrapState::Safe => 0.34,
                    TrapState::Warning => 0.72,
                    TrapState::Active => 1.55,
                };
                for wisp in 0..count {
                    let phase = (wisp as f32 / count as f32 + time * 0.32).fract();
                    let angle = wisp as f32 * 2.399_963 + time * (2.0 + phase * 2.0);
                    let radius = 0.08 + phase * 0.22;
                    let offset = Vec3::new(angle.cos() * radius, 0.06 + phase * height, angle.sin() * radius);
                    let glow = match state {
                        TrapState::Safe => 0.45,
                        TrapState::Warning => 1.8 + phase * 1.8,
                        TrapState::Active => 2.8 + phase * 2.2,
                    };
                    out.push(cube(base * Mat4::from_translation(offset)
                        * Mat4::from_scale(Vec3::new(0.055, 0.075 + phase * 0.11, 0.055)), color, glow));
                }
            }
            Hazard::TeslaPylon => {
                for segment in 0..4 {
                    out.push(cube(base * Mat4::from_translation(Vec3::new(0.0, 0.12 + segment as f32 * 0.22, 0.0))
                        * Mat4::from_scale(Vec3::new(0.16 - segment as f32 * 0.025, 0.12, 0.16)),
                        [0.075, 0.085, 0.12], 0.15));
                }
                if state != TrapState::Safe {
                    for bolt in 0..7 {
                        let spin = if bolt % 2 == 0 { 3.0 } else { -2.0 };
                        let angle = bolt as f32 * 2.399_963 + time * spin;
                        let y = 0.30 + bolt as f32 * 0.13;
                        let radius = 0.10 + 0.09 * (time * 11.0 + bolt as f32).sin().abs();
                        let offset = Vec3::new(angle.cos() * radius, y, angle.sin() * radius);
                        let color = if bolt % 2 == 0 { [0.12, 0.92, 1.0] } else { [0.62, 0.30, 1.0] };
                        out.push(cube(base * Mat4::from_rotation_y(angle) * Mat4::from_translation(offset)
                            * Mat4::from_scale(Vec3::new(0.035, 0.12, 0.035)), color, 3.4));
                    }
                }
            }
            Hazard::Crusher => {
                let tremble = if state == TrapState::Warning { (time * 38.0).sin() * 0.025 } else { 0.0 };
                let lift = match state {
                    TrapState::Safe => 0.95,
                    TrapState::Warning => 0.82 + tremble,
                    TrapState::Active => 0.10,
                };
                let color = if state == TrapState::Warning { [0.22, 0.18, 0.15] } else { [0.12, 0.14, 0.17] };
                let glow = if state == TrapState::Warning { 1.4 + 0.8 * (time * 12.0).sin().abs() } else { 0.0 };
                out.push(cube(base * Mat4::from_translation(Vec3::new(tremble, lift, -tremble))
                    * Mat4::from_scale(Vec3::new(0.72, 0.20, 0.72)), color, glow));
                if state != TrapState::Safe {
                    out.push(cube(base * Mat4::from_translation(Vec3::new(0.0, lift - 0.11, 0.0))
                        * Mat4::from_scale(Vec3::new(0.60, 0.018, 0.60)),
                        if state == TrapState::Warning { [1.0, 0.55, 0.08] } else { [0.80, 0.25, 0.10] },
                        if state == TrapState::Warning { 2.8 } else { 1.2 }));
                }
            }
            Hazard::Spike | Hazard::Vent => {}
        }
    }
    out
}

fn conduit_path(from: TileCoord, to: TileCoord) -> Vec<TileCoord> {
    let mut queue = std::collections::VecDeque::from([from]);
    let mut parents = std::collections::HashMap::from([(from, from)]);
    while let Some(tile) = queue.pop_front() {
        if tile == to {
            let mut path = vec![to];
            let mut cursor = to;
            while cursor != from {
                cursor = parents[&cursor];
                path.push(cursor);
            }
            path.reverse();
            return path;
        }
        if parents.len() >= 6_000 {
            break;
        }
        for dir in crate::sim::CARDINALS {
            let (next, _) = crate::voxel::step_tile_with_dir(tile, dir.0, dir.1);
            if parents.contains_key(&next) {
                continue;
            }
            parents.insert(next, tile);
            queue.push_back(next);
        }
    }
    Vec::new()
}

pub fn gate_conduit_traces(world: &World, sim: &GameSim, frame_alpha: f32) -> Vec<EInst> {
    let mut out = Vec::new();
    let time = sim.tick as f32 + frame_alpha;
    for gate in &sim.level.gates {
        if !sim.level.revealed.contains(&gate.plate) {
            continue;
        }
        let path = conduit_path(gate.plate, gate.barrier);
        for pair in path.windows(2) {
            let (from, to) = (pair[0], pair[1]);
            let position = surface_pos_for(from, world.height(from));
            let forward = surface_pos_for(to, world.height(to)) - position;
            let pulse = 0.5 + 0.5 * (time * 4.0 + from.index() as f32 * 0.3).sin();
            let color = if gate.open {
                if from.index() % 2 == 0 { [0.12, 1.0, 0.55] } else { [0.12, 0.85, 1.0] }
            } else {
                [1.0, 0.55 + pulse * 0.20, 0.08]
            };
            out.push(cube(frame_at_forward(position, from.normal(), forward, 0.035, 1.0)
                * Mat4::from_scale(Vec3::new(0.16, 0.012, 0.035)), color, if gate.open { 3.2 } else { 1.4 + pulse }));
        }
    }
    out
}

/// M147: animated instanced VFX for every revealed biome physics zone.
/// Local frame: x = right, y = up (surface normal), z = forward (direction).
pub fn physics_zone_vfx(world: &World, sim: &GameSim, frame_alpha: f32) -> Vec<EInst> {
    if world.cutaway_mode.is_active() {
        return Vec::new();
    }
    let time = crate::render::render_time(sim.tick, frame_alpha);
    let mut out = Vec::new();
    for (&tile, &zone) in &sim.level.zones {
        if !sim.level.revealed.contains(&tile) {
            continue;
        }
        let base = frame(world, tile, (1, 0), 0.0, 1.0);
        let seed = tile.index() as f32 * 0.37;
        match zone {
            ZoneKind::IceSlide => {
                let shimmer = 0.5 + 0.5 * (time * 3.0 + seed).sin();
                for bar in 0..2 {
                    out.push(cube(
                        base * Mat4::from_translation(Vec3::new((bar as f32 - 0.5) * 0.34, 0.03, 0.0))
                            * Mat4::from_scale(Vec3::new(0.05, 0.016, 0.72)),
                        [0.55, 0.92, 1.0],
                        1.4 + shimmer * 0.5,
                    ));
                }
            }
            ZoneKind::SpeedBoost => {
                for chevron in 0..3 {
                    let phase = (time * 0.9 + chevron as f32 / 3.0 + seed * 0.1).fract();
                    out.push(cube(
                        base * Mat4::from_translation(Vec3::new(0.0, 0.05, (phase - 0.5) * 0.9))
                            * Mat4::from_scale(Vec3::new(0.42, 0.02, 0.10)),
                        [0.18, 0.96, 1.0],
                        2.6 * (1.0 - phase * 0.4),
                    ));
                }
            }
            ZoneKind::SlowZone => {
                let pulse = 0.5 + 0.5 * (time * 1.2 + seed).sin();
                out.push(cube(
                    base * Mat4::from_translation(Vec3::new(0.0, 0.03, 0.0))
                        * Mat4::from_scale(Vec3::new(0.58 + pulse * 0.10, 0.02, 0.58 + pulse * 0.10)),
                    [0.88, 0.56, 0.14],
                    1.2 + pulse * 0.4,
                ));
            }
            ZoneKind::Wind { dir } => {
                let wind_base = frame(world, tile, dir, 0.0, 1.0);
                for ribbon in 0..3 {
                    let phase = (time * (0.55 + ribbon as f32 * 0.12) + seed * 0.2 + ribbon as f32 / 3.0).fract();
                    out.push(cube(
                        wind_base * Mat4::from_translation(Vec3::new((ribbon as f32 - 1.0) * 0.22, 0.14 + ribbon as f32 * 0.08, (phase - 0.5) * 1.1))
                            * Mat4::from_scale(Vec3::new(0.035, 0.014, 0.34)),
                        [0.78, 0.95, 1.0],
                        1.8,
                    ));
                }
            }
            ZoneKind::AntiGravity => {
                for ring in 0..8 {
                    let phase = (time * 0.45 + ring as f32 / 8.0 + seed * 0.1).fract();
                    let angle = ring as f32 / 8.0 * std::f32::consts::TAU + time * 0.8;
                    let radius = 0.30 - phase * 0.10;
                    let offset = Vec3::new(angle.cos() * radius, 0.12 + phase * 0.75, angle.sin() * radius);
                    out.push(cube(
                        base * Mat4::from_translation(offset) * Mat4::from_scale(Vec3::splat(0.045)),
                        [0.68, 0.36, 1.0],
                        2.6 * (1.0 - phase * 0.5),
                    ));
                }
            }
            ZoneKind::HighGravity => {
                let pulse = 0.5 + 0.5 * (time * 2.0 + seed).sin();
                out.push(cube(
                    base * Mat4::from_translation(Vec3::new(0.0, 0.04, 0.0))
                        * Mat4::from_scale(Vec3::new(0.62 + pulse * 0.08, 0.03, 0.62 + pulse * 0.08)),
                    [1.0, 0.52, 0.08],
                    2.2 + pulse * 0.6,
                ));
            }
            ZoneKind::EmpDeadZone => {
                if sim.emp_active_at(tile) {
                    for spark in 0..5 {
                        let jitter = (time * 13.0 + spark as f32 * 2.1 + seed).sin();
                        let angle = spark as f32 * 2.399_963 + time * 6.0;
                        let radius = 0.14 + jitter.abs() * 0.16;
                        let offset = Vec3::new(angle.cos() * radius, 0.10 + jitter.abs() * 0.30, angle.sin() * radius);
                        out.push(cube(
                            base * Mat4::from_translation(offset) * Mat4::from_scale(Vec3::splat(0.035)),
                            [0.42, 0.22, 0.95],
                            2.8,
                        ));
                    }
                } else {
                    out.push(cube(
                        base * Mat4::from_translation(Vec3::new(0.0, 0.03, 0.0))
                            * Mat4::from_scale(Vec3::new(0.55, 0.018, 0.55)),
                        [0.20, 0.95, 0.45],
                        1.2,
                    ));
                }
            }
            ZoneKind::MagneticField { .. } => {
                let pulse = 0.5 + 0.5 * (time * 3.4 + seed).sin();
                for (side, color) in [(-1.0, [1.0, 0.22, 0.32]), (1.0, [0.22, 0.55, 1.0])] {
                    out.push(cube(
                        base * Mat4::from_translation(Vec3::new(side * 0.30, 0.26, 0.0))
                            * Mat4::from_scale(Vec3::new(0.06, 0.44 + pulse * 0.08, 0.06)),
                        color,
                        2.4,
                    ));
                    out.push(cube(
                        base * Mat4::from_translation(Vec3::new(side * 0.30, 0.50 + pulse * 0.04, 0.0))
                            * Mat4::from_scale(Vec3::splat(0.09 + pulse * 0.02)),
                        color,
                        2.8,
                    ));
                }
            }
            ZoneKind::EnergyShield { allow_dir } => {
                let shield_base = frame(world, tile, allow_dir, 0.0, 1.0);
                let shimmer = 0.5 + 0.5 * (time * 2.6 + seed).sin();
                out.push(cube(
                    shield_base * Mat4::from_translation(Vec3::new(0.0, 0.42, 0.0))
                        * Mat4::from_scale(Vec3::new(0.72, 0.85, 0.03)),
                    [0.16, 0.88, 1.0],
                    2.5 + shimmer,
                ));
                out.push(cube(
                    shield_base * Mat4::from_translation(Vec3::new(0.0, 0.86, 0.0))
                        * Mat4::from_scale(Vec3::new(0.72, 0.03, 0.05)),
                    [0.16, 0.88, 1.0],
                    2.8,
                ));
            }
        }
    }
    out
}

/// M148: animated dynamic-hazard VFX. Boulders roll as tumbling glowing
/// clusters along their lane; arc fences get twin metallic pylons plus a
/// crackling plasma beam when active; plasma turrets show an armoured
/// pedestal, a pulsing crimson lock-on laser line and a blazing firing bolt;
/// rogue sentinels are crimson-tinted bomber models with a pulsing visor.
pub fn dynamic_hazards_vfx(
    world: &World,
    sim: &GameSim,
    frame_alpha: f32,
) -> (Vec<EInst>, Vec<(ModelId, EInst)>) {
    if world.cutaway_mode.is_active() {
        return (Vec::new(), Vec::new());
    }
    let time = crate::render::render_time(sim.tick, frame_alpha);
    let mut cubes: Vec<EInst> = Vec::new();
    let mut models: Vec<(ModelId, EInst)> = Vec::new();

    for boulder in &sim.level.dynamics.boulders {
        if boulder.disabled {
            continue;
        }
        let Some((tile, idx)) = boulder.active_tile(sim.tick) else {
            continue;
        };
        if !sim.level.revealed.contains(&tile) {
            continue;
        }
        let base = frame(world, tile, (1, 0), 0.0, 1.0);
        let color = match world.theme {
            PlanetTheme::VolcanicIron => [1.0, 0.36, 0.06],
            PlanetTheme::FrozenAlpine => [0.55, 0.88, 1.0],
            _ => [0.72, 0.55, 0.34],
        };
        // Tumbling chunky cluster: spin about the lane axis as it rolls.
        let spin = time * 6.0 + idx as f32 * 1.7;
        for chunk in 0..5 {
            let angle = chunk as f32 * 2.399_963 + spin;
            let radius = 0.10 + (chunk % 2) as f32 * 0.05;
            let offset = Vec3::new(
                angle.cos() * radius,
                0.14 + angle.sin().abs() * 0.10,
                angle.sin() * radius,
            );
            cubes.push(cube(
                base * Mat4::from_rotation_y(spin)
                    * Mat4::from_translation(offset)
                    * Mat4::from_scale(Vec3::splat(0.11 + (chunk % 3) as f32 * 0.02)),
                color,
                2.4 + 0.8 * spin.sin(),
            ));
        }
        // Grinding dust ring under the rolling mass.
        cubes.push(cube(
            base * Mat4::from_translation(Vec3::new(0.0, 0.02, 0.0))
                * Mat4::from_scale(Vec3::new(0.42, 0.015, 0.42)),
            color,
            1.2 + (time * 9.0).sin().abs(),
        ));
    }

    for fence in &sim.level.dynamics.arc_fences {
        if fence.disabled || !sim.level.revealed.contains(&fence.tile) {
            continue;
        }
        let active = fence.is_active(sim.tick);
        let beam_base = frame(world, fence.tile, fence.dir, 0.0, 1.0);
        // Twin metallic pylons on the perpendicular sides of the corridor.
        let perp = (-fence.dir.1, fence.dir.0);
        for side in [1.0_f32, -1.0] {
            let pylon_base = frame(world, fence.tile, perp, 0.0, 1.0);
            cubes.push(cube(
                pylon_base * Mat4::from_translation(Vec3::new(side * 0.44, 0.0, 0.0))
                    * Mat4::from_scale(Vec3::new(0.07, 0.52, 0.07)),
                [0.42, 0.46, 0.55],
                if active { 1.6 } else { 0.4 },
            ));
            cubes.push(cube(
                pylon_base * Mat4::from_translation(Vec3::new(side * 0.44, 0.42, 0.0))
                    * Mat4::from_scale(Vec3::splat(0.09)),
                [0.20, 0.85, 1.0],
                if active { 3.2 } else { 0.6 },
            ));
        }
        if active {
            let flicker = 0.5 + 0.5 * (time * 17.0 + fence.offset as f32).sin();
            // Crackling cyan-white plasma beam spanning the corridor.
            for segment in 0..6 {
                let jitter = (time * 23.0 + segment as f32 * 2.7 + fence.offset as f32).sin();
                cubes.push(cube(
                    beam_base * Mat4::from_translation(Vec3::new(
                        (segment as f32 - 2.5) * 0.16,
                        0.18 + jitter * 0.05,
                        jitter * 0.04,
                    )) * Mat4::from_scale(Vec3::new(0.15, 0.022 + flicker * 0.014, 0.035)),
                    if segment % 2 == 0 { [0.72, 0.96, 1.0] } else { [0.22, 0.88, 1.0] },
                    3.0 + flicker * 1.4,
                ));
            }
        }
    }

    for turret in &sim.level.dynamics.turrets {
        if turret.destroyed || !sim.level.revealed.contains(&turret.pos) {
            continue;
        }
        let pos_base = frame(world, turret.pos, turret.fire_dir, 0.0, 1.0);
        // Dark armoured pedestal + rotating plasma head.
        cubes.push(cube(
            pos_base * Mat4::from_translation(Vec3::new(0.0, 0.14, 0.0))
                * Mat4::from_scale(Vec3::new(0.26, 0.24, 0.26)),
            [0.10, 0.11, 0.15],
            0.5,
        ));
        cubes.push(cube(
            pos_base * Mat4::from_translation(Vec3::new(0.0, 0.30, 0.0))
                * Mat4::from_rotation_y(time * 1.5)
                * Mat4::from_scale(Vec3::new(0.16, 0.10, 0.22)),
            [0.22, 0.24, 0.30],
            0.8,
        ));
        match turret.phase(sim.tick) {
            TurretPhase::Locking => {
                let pulse = 0.5 + 0.5 * (time * 9.0 + turret.offset as f32).sin();
                // Pulsing crimson lock-on sightline down the whole lane.
                for (i, lane_tile) in turret.lane.iter().enumerate() {
                    let seg_base = frame(world, *lane_tile, turret.fire_dir, 0.0, 1.0);
                    cubes.push(cube(
                        seg_base * Mat4::from_translation(Vec3::new(0.0, 0.16, 0.0))
                            * Mat4::from_scale(Vec3::new(0.55, 0.012 + pulse * 0.010, 0.03)),
                        [1.0, 0.10, 0.16],
                        2.2 + pulse * 1.8,
                    ));
                    cubes.push(cube(
                        seg_base * Mat4::from_translation(Vec3::new(0.0, 0.16, 0.0))
                            * Mat4::from_scale(Vec3::splat(0.05 + pulse * 0.03)),
                        [1.0, 0.22, 0.20],
                        2.6 + pulse,
                    ));
                    let _ = i;
                }
            }
            TurretPhase::Firing(idx) => {
                let Some(bolt_tile) = turret.lane.get(idx).copied() else {
                    continue;
                };
                let bolt_base = frame(world, bolt_tile, turret.fire_dir, 0.0, 1.0);
                // Blazing orange-red HDR plasma bolt impact.
                cubes.push(cube(
                    bolt_base * Mat4::from_translation(Vec3::new(0.0, 0.12, 0.0))
                        * Mat4::from_scale(Vec3::new(0.48, 0.10, 0.48)),
                    [1.0, 0.34, 0.05],
                    4.4,
                ));
                cubes.push(cube(
                    bolt_base * Mat4::from_translation(Vec3::new(0.0, 0.24, 0.0))
                        * Mat4::from_scale(Vec3::splat(0.15)),
                    [1.0, 0.72, 0.18],
                    5.0,
                ));
                for spark in 0..6 {
                    let angle = spark as f32 * std::f32::consts::FRAC_PI_3 + time * 12.0;
                    let radius = 0.18 + (time * 7.0 + spark as f32).sin().abs() * 0.14;
                    cubes.push(cube(
                        bolt_base * Mat4::from_translation(Vec3::new(
                            angle.cos() * radius,
                            0.10 + spark as f32 * 0.05,
                            angle.sin() * radius,
                        )) * Mat4::from_scale(Vec3::splat(0.04)),
                        [1.0, 0.55, 0.10],
                        3.8,
                    ));
                }
            }
            TurretPhase::Idle => {}
        }
    }

    for sentinel in &sim.level.dynamics.sentinels {
        if !sentinel.alive {
            continue;
        }
        let Some(tile) = sentinel.current_tile() else {
            continue;
        };
        if !sim.level.revealed.contains(&tile) {
            continue;
        }
        let pos = frame(world, tile, (1, 0), 0.05, 0.85);
        let pulse = 0.5 + 0.5 * (time * 4.0 + tile.index() as f32 * 0.7).sin();
        models.push((
            ModelId::BotBomber,
            EInst {
                model: pos,
                color: [1.0, 0.08, 0.14, 1.0],
                emissive: [1.0 * pulse, 0.08 * pulse, 0.14 * pulse, 0.0],
                anim: [2.0, time * 0.25, 0.0, 0.0],
            },
        ));
        // Pulsing crimson visor glow above the chassis.
        cubes.push(cube(
            frame(world, tile, (1, 0), 0.34, 1.0)
                * Mat4::from_translation(Vec3::new(0.0, 0.0, 0.14))
                * Mat4::from_scale(Vec3::new(0.14, 0.03, 0.05)),
            [1.0, 0.12, 0.18],
            1.6 + pulse * 1.2,
        ));
    }

    // M149: planetary weather & orbital events + jump pads & hover shuttles.
    for meteor in &sim.level.dynamics.meteors {
        if !sim.level.revealed.contains(&meteor.tile) {
            continue;
        }
        let base = frame(world, meteor.tile, (1, 0), 0.0, 1.0);
        match meteor.phase(sim.tick) {
            MeteorPhase::Dormant => {
                // Faint smouldering reticle so the impact zone reads before launch.
                let pulse = 0.5 + 0.5 * (time * 2.0 + meteor.offset as f32).sin();
                cubes.push(cube(
                    base
                        * Mat4::from_translation(Vec3::new(0.0, 0.015, 0.0))
                        * Mat4::from_scale(Vec3::splat(0.34)),
                    [0.9, 0.25, 0.08],
                    0.5 + pulse * 0.4,
                ));
            }
            MeteorPhase::Telegraph(p) => {
                let t = p as f32 / 7.0;
                let pulse = 0.5 + 0.5 * (time * 12.0).sin();
                // Pulsing red-orange ground target ring brightening toward impact.
                cubes.push(cube(
                    base
                        * Mat4::from_translation(Vec3::new(0.0, 0.02, 0.0))
                        * Mat4::from_scale(Vec3::new(0.42 + t * 0.1, 0.02, 0.42 + t * 0.1)),
                    [1.0, 0.30, 0.06],
                    2.0 + pulse * 1.5 + t * 1.5,
                ));
                // Reticle crosshair.
                cubes.push(cube(
                    base
                        * Mat4::from_translation(Vec3::new(0.0, 0.03, 0.0))
                        * Mat4::from_scale(Vec3::new(0.30, 0.012, 0.05)),
                    [1.0, 0.45, 0.10],
                    2.4 + pulse,
                ));
                cubes.push(cube(
                    base
                        * Mat4::from_translation(Vec3::new(0.0, 0.03, 0.0))
                        * Mat4::from_scale(Vec3::new(0.05, 0.012, 0.30)),
                    [1.0, 0.45, 0.10],
                    2.4 + pulse,
                ));
                // Descending fiery meteor cube with a glowing tail.
                let lift = (8.0 - p as f32) * 1.4;
                let wob = (time * 9.0 + meteor.offset as f32).sin() * 0.06;
                cubes.push(cube(
                    base
                        * Mat4::from_translation(Vec3::new(wob, lift, 0.0))
                        * Mat4::from_rotation_y(time * 7.0)
                        * Mat4::from_scale(Vec3::splat(0.22)),
                    [1.0, 0.42, 0.08],
                    4.6,
                ));
                for tail in 0..4 {
                    let tl = lift + 0.35 + tail as f32 * 0.42;
                    cubes.push(cube(
                        base
                            * Mat4::from_translation(Vec3::new(wob * 0.5, tl, 0.0))
                            * Mat4::from_scale(Vec3::new(0.07, 0.30, 0.07)),
                        [1.0, 0.55 + tail as f32 * 0.1, 0.12],
                        3.0 + tail as f32 * 0.4,
                    ));
                }
            }
            MeteorPhase::Impact => {
                // Blazing orange-white flash burst at the fresh crater.
                cubes.push(cube(
                    base
                        * Mat4::from_translation(Vec3::new(0.0, 0.10, 0.0))
                        * Mat4::from_scale(Vec3::new(0.60, 0.22, 0.60)),
                    [1.0, 0.55, 0.12],
                    5.4,
                ));
                cubes.push(cube(
                    base
                        * Mat4::from_translation(Vec3::new(0.0, 0.26, 0.0))
                        * Mat4::from_scale(Vec3::splat(0.24)),
                    [1.0, 0.85, 0.45],
                    6.0,
                ));
                for spark in 0..8 {
                    let angle = spark as f32 * std::f32::consts::FRAC_PI_4 + time * 10.0;
                    let radius = 0.22 + (time * 8.0 + spark as f32).sin().abs() * 0.20;
                    cubes.push(cube(
                        base
                            * Mat4::from_translation(Vec3::new(
                                angle.cos() * radius,
                                0.12 + spark as f32 * 0.06,
                                angle.sin() * radius,
                            ))
                            * Mat4::from_scale(Vec3::splat(0.05)),
                        [1.0, 0.60, 0.14],
                        4.4,
                    ));
                }
            }
        }
    }

    for whirl in &sim.level.dynamics.whirlwinds {
        let Some(tile) = whirl.current_tile() else {
            continue;
        };
        if !sim.level.revealed.contains(&tile) {
            continue;
        }
        let base = frame(world, tile, (1, 0), 0.0, 1.0);
        let tint = match world.theme {
            PlanetTheme::AetherDesert => [0.95, 0.78, 0.32],
            PlanetTheme::FrozenAlpine => [0.82, 0.94, 1.0],
            PlanetTheme::Archipelago => [0.25, 0.80, 0.92],
            _ => [0.70, 0.62, 0.45],
        };
        // Tall spinning stack of 5 widening vortex rings.
        let spin = time * 11.0 + tile.index() as f32;
        for ring in 0..5 {
            let radius = 0.16 + ring as f32 * 0.11;
            let height = 0.18 + ring as f32 * 0.34;
            let wobble = (spin + ring as f32 * 1.3).sin() * 0.05;
            cubes.push(cube(
                base
                    * Mat4::from_translation(Vec3::new(wobble, height, 0.0))
                    * Mat4::from_rotation_y(spin + ring as f32 * 0.9)
                    * Mat4::from_scale(Vec3::new(radius, 0.035, radius)),
                tint,
                1.8 + ring as f32 * 0.5 + (time * 6.0).sin().abs(),
            ));
        }
        // Central updraft column.
        cubes.push(cube(
            base
                * Mat4::from_translation(Vec3::new(0.0, 0.9, 0.0))
                * Mat4::from_scale(Vec3::new(0.08, 1.7, 0.08)),
            tint,
            1.4,
        ));
    }

    for bolt in &sim.level.dynamics.lightning {
        if !sim.level.revealed.contains(&bolt.tile) {
            continue;
        }
        let base = frame(world, bolt.tile, (1, 0), 0.0, 1.0);
        match bolt.phase(sim.tick) {
            LightningPhase::Charging => {
                // Jittering blue-white ground sparks + charging glow.
                let flick = (time * 26.0 + bolt.offset as f32).sin();
                for spark in 0..6 {
                    let angle = spark as f32 * std::f32::consts::FRAC_PI_3 + time * 15.0;
                    let radius = 0.14 + (time * 11.0 + spark as f32).sin().abs() * 0.16;
                    cubes.push(cube(
                        base
                            * Mat4::from_translation(Vec3::new(
                                angle.cos() * radius,
                                0.06 + flick.abs() * 0.10,
                                angle.sin() * radius,
                            ))
                            * Mat4::from_scale(Vec3::splat(0.04)),
                        [0.55, 0.85, 1.0],
                        3.2 + flick.abs() * 1.5,
                    ));
                }
                cubes.push(cube(
                    base
                        * Mat4::from_translation(Vec3::new(0.0, 0.02, 0.0))
                        * Mat4::from_scale(Vec3::splat(0.30)),
                    [0.35, 0.70, 1.0],
                    1.6 + flick.abs() * 1.2,
                ));
            }
            LightningPhase::Strike => {
                // Tall jagged vertical HDR cyan-white bolt, 6 zig-zag segments.
                for seg in 0..6 {
                    let height = 0.5 + seg as f32 * 1.0;
                    let jitter = (time * 30.0 + seg as f32 * 2.3 + bolt.offset as f32).sin();
                    cubes.push(cube(
                        base
                            * Mat4::from_translation(Vec3::new(jitter * 0.14, height, jitter * 0.05))
                            * Mat4::from_scale(Vec3::new(0.07, 0.55, 0.07)),
                        if seg % 2 == 0 {
                            [0.80, 0.95, 1.0]
                        } else {
                            [0.30, 0.82, 1.0]
                        },
                        4.6 + (time * 18.0).sin().abs() * 1.6,
                    ));
                }
                // Blinding ground strike point.
                cubes.push(cube(
                    base
                        * Mat4::from_translation(Vec3::new(0.0, 0.08, 0.0))
                        * Mat4::from_scale(Vec3::new(0.44, 0.14, 0.44)),
                    [0.70, 0.92, 1.0],
                    5.2,
                ));
            }
            LightningPhase::Calm => {}
        }
    }

    for sat in &sim.level.dynamics.satellites {
        if !sim.level.revealed.contains(&sat.target) {
            continue;
        }
        let base = frame(world, sat.target, (1, 0), 0.0, 1.0);
        match sat.phase(sim.tick) {
            SatellitePhase::Reentry(p) => {
                let prog = p as f32 / 15.0;
                let lift = 6.0 - prog * 5.6;
                // Blazing white-orange orbital streak descending toward target.
                cubes.push(cube(
                    base
                        * Mat4::from_translation(Vec3::new(0.0, lift, 0.0))
                        * Mat4::from_rotation_y(time * 5.0)
                        * Mat4::from_scale(Vec3::new(0.16, 0.30, 0.16)),
                    [1.0, 0.72, 0.30],
                    5.0,
                ));
                for tail in 0..5 {
                    let tl = lift + 0.4 + tail as f32 * 0.5;
                    cubes.push(cube(
                        base
                            * Mat4::from_translation(Vec3::new(0.0, tl, 0.0))
                            * Mat4::from_scale(Vec3::new(0.06, 0.36, 0.06)),
                        [1.0, 0.45 + tail as f32 * 0.08, 0.10],
                        3.2 + tail as f32 * 0.5,
                    ));
                }
                // Red warning ring tightening as impact nears.
                let pulse = 0.5 + 0.5 * (time * 10.0).sin();
                cubes.push(cube(
                    base
                        * Mat4::from_translation(Vec3::new(0.0, 0.02, 0.0))
                        * Mat4::from_scale(Vec3::new(0.50 - prog * 0.24, 0.02, 0.50 - prog * 0.24)),
                    [1.0, 0.14, 0.16],
                    2.2 + pulse * 1.6,
                ));
            }
            SatellitePhase::Impact => {
                cubes.push(cube(
                    base
                        * Mat4::from_translation(Vec3::new(0.0, 0.12, 0.0))
                        * Mat4::from_scale(Vec3::new(0.66, 0.26, 0.66)),
                    [1.0, 0.60, 0.18],
                    5.6,
                ));
                cubes.push(cube(
                    base
                        * Mat4::from_translation(Vec3::new(0.0, 0.30, 0.0))
                        * Mat4::from_scale(Vec3::splat(0.26)),
                    [1.0, 0.88, 0.50],
                    6.2,
                ));
            }
            SatellitePhase::Wreckage => {
                // Tilted dark-metal satellite hull resting on the crater.
                let wreck_base = base
                    * Mat4::from_translation(Vec3::new(0.0, 0.16, 0.0))
                    * Mat4::from_rotation_z(0.5)
                    * Mat4::from_rotation_y(0.8);
                cubes.push(cube(
                    wreck_base * Mat4::from_scale(Vec3::new(0.34, 0.10, 0.22)),
                    [0.20, 0.21, 0.26],
                    0.5,
                ));
                for side in [-0.30_f32, 0.30] {
                    cubes.push(cube(
                        wreck_base
                            * Mat4::from_translation(Vec3::new(side, 0.0, 0.0))
                            * Mat4::from_scale(Vec3::new(0.22, 0.02, 0.16)),
                        [0.16, 0.30, 0.55],
                        0.7,
                    ));
                }
                // Glowing orange embers + smouldering ground ring.
                let ember = 0.5 + 0.5 * (time * 3.0 + sat.target.index() as f32).sin();
                cubes.push(cube(
                    base
                        * Mat4::from_translation(Vec3::new(0.0, 0.10, 0.0))
                        * Mat4::from_scale(Vec3::splat(0.10)),
                    [1.0, 0.45, 0.10],
                    2.0 + ember * 1.4,
                ));
                cubes.push(cube(
                    base
                        * Mat4::from_translation(Vec3::new(0.0, 0.015, 0.0))
                        * Mat4::from_scale(Vec3::splat(0.40)),
                    [0.8, 0.30, 0.10],
                    0.8 + ember * 0.6,
                ));
            }
            SatellitePhase::Orbiting => {}
        }
    }

    for pad in &sim.level.dynamics.jump_pads {
        if !sim.level.revealed.contains(&pad.tile) {
            continue;
        }
        let base = frame(world, pad.tile, pad.dir, 0.0, 1.0);
        let pulse = 0.5 + 0.5 * (time * 5.0 + pad.tile.index() as f32).sin();
        // Cyan-gold chevron launch pad pointing along pad.dir (local +z forward).
        for chevron in 0..3 {
            let zoff = -0.16 + chevron as f32 * 0.16;
            cubes.push(cube(
                base
                    * Mat4::from_translation(Vec3::new(0.0, 0.03, zoff))
                    * Mat4::from_scale(Vec3::new(0.34 - chevron as f32 * 0.08, 0.02, 0.10)),
                if chevron % 2 == 0 {
                    [0.20, 0.85, 0.95]
                } else {
                    [0.95, 0.78, 0.20]
                },
                2.0 + pulse * 1.2,
            ));
        }
        // Rising energy rings.
        for ring in 0..3 {
            let phase = (time * 1.4 + ring as f32 * 0.33).fract();
            let ry = 0.10 + phase * 0.9;
            let rr = 0.30 - phase * 0.16;
            cubes.push(cube(
                base
                    * Mat4::from_translation(Vec3::new(0.0, ry, 0.0))
                    * Mat4::from_scale(Vec3::new(rr, 0.02, rr)),
                [0.30, 0.90, 1.0],
                1.6 + (1.0 - phase) * 1.6,
            ));
        }
    }

    for shuttle in &sim.level.dynamics.shuttles {
        let Some(tile) = shuttle.current_tile() else {
            continue;
        };
        if !sim.level.revealed.contains(&tile) {
            continue;
        }
        let base = frame(world, tile, (1, 0), 0.0, 1.0);
        let hover = 0.30 + (time * 2.2 + tile.index() as f32).sin() * 0.05;
        // Sleek floating hover deck with cyan trim.
        cubes.push(cube(
            base
                * Mat4::from_translation(Vec3::new(0.0, hover, 0.0))
                * Mat4::from_scale(Vec3::new(0.62, 0.06, 0.34)),
            [0.22, 0.26, 0.34],
            0.7,
        ));
        cubes.push(cube(
            base
                * Mat4::from_translation(Vec3::new(0.0, hover + 0.05, 0.0))
                * Mat4::from_scale(Vec3::new(0.64, 0.02, 0.36)),
            [0.25, 0.88, 1.0],
            2.2 + (time * 6.0).sin().abs() * 0.8,
        ));
        // Blue underside thruster glow.
        for thruster in [-0.20_f32, 0.20] {
            cubes.push(cube(
                base
                    * Mat4::from_translation(Vec3::new(thruster, hover - 0.10, 0.0))
                    * Mat4::from_scale(Vec3::new(0.10, 0.05, 0.10)),
                [0.20, 0.55, 1.0],
                3.0 + (time * 9.0 + thruster).sin().abs() * 1.2,
            ));
        }
    }

    (cubes, models)
}
