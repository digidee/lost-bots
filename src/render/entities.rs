//! Lean Lost Bots instance batching: bots, landmarks, hazards and scanner FX.

use bytemuck::{Pod, Zeroable};
use glam::{Mat3, Mat4, Vec3};

use std::collections::HashMap;

use crate::sim::{Bot, BotState, GameSim, GameStatus, Redirect, SkillKind, TrapState};
use crate::voxel::block::Block;
use crate::voxel::mesher::MeshVertex;
use crate::voxel::{step_tile, surface_pos_for, sphere_to_tile, tile_normal, PlanetTheme, TileCoord, UndergroundCell, World, LAYER_H, PLANET_R};

use super::models::ModelId;

pub const MAX_ENTITIES: usize = 8192;
pub const CUBE_INDICES: u32 = 36;
pub const SCANNER_DURATION_TICKS: u32 = 16;
pub const SCANNER_RADIUS_TILES: f32 = 24.0;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable, PartialEq, Debug)]
pub struct EInst {
    pub model: Mat4,
    pub color: [f32; 4],
    pub emissive: [f32; 4],
    /// x = bot pose (1 idle, 2 walk, 3 skill, 4 fall, 5 blocker, 6 floater, 7 bomber), y = animation phase.
    pub anim: [f32; 4],
}

pub fn cube_mesh() -> (Vec<MeshVertex>, Vec<u32>) {
    let faces = [
        ([1.0, 0.0, 0.0], [[0.5,-0.5,-0.5],[0.5,0.5,-0.5],[0.5,0.5,0.5],[0.5,-0.5,0.5]]),
        ([-1.0, 0.0, 0.0], [[-0.5,-0.5,0.5],[-0.5,0.5,0.5],[-0.5,0.5,-0.5],[-0.5,-0.5,-0.5]]),
        ([0.0, 1.0, 0.0], [[-0.5,0.5,-0.5],[-0.5,0.5,0.5],[0.5,0.5,0.5],[0.5,0.5,-0.5]]),
        ([0.0, -1.0, 0.0], [[-0.5,-0.5,0.5],[-0.5,-0.5,-0.5],[0.5,-0.5,-0.5],[0.5,-0.5,0.5]]),
        ([0.0, 0.0, 1.0], [[-0.5,-0.5,0.5],[-0.5,0.5,0.5],[0.5,0.5,0.5],[-0.5,0.5,0.5]]),
        ([0.0, 0.0, -1.0], [[0.5,-0.5,-0.5],[-0.5,-0.5,-0.5],[-0.5,0.5,-0.5],[0.5,0.5,-0.5]]),
    ];
    let mut vertices = Vec::new();
    let mut indices = Vec::new();
    for (normal, corners) in faces {
        let base = vertices.len() as u32;
        vertices.extend(corners.into_iter().map(|pos| MeshVertex { pos, color: [1.0; 3], normal, emissive: 0.0, aux: 0.0 }));
        indices.extend_from_slice(&[base, base+1, base+2, base, base+2, base+3]);
    }
    (vertices, indices)
}

fn frame_at(position: Vec3, up: Vec3, tile: TileCoord, direction: (i32, i32), lift: f32, scale: f32) -> Mat4 {
    let up = up.normalize_or(tile_normal(tile));
    let tangent = tile.face.u_axis() * direction.0 as f32 + tile.face.v_axis() * direction.1 as f32;
    let forward = (tangent - up * tangent.dot(up)).normalize_or(up.cross(Vec3::X).normalize());
    let right = up.cross(forward).normalize();
    Mat4::from_translation(position + up * lift)
        * Mat4::from_mat3(Mat3::from_cols(right, up, forward)) * Mat4::from_scale(Vec3::splat(scale))
}

fn frame(world: &World, tile: TileCoord, direction: (i32, i32), lift: f32, scale: f32) -> Mat4 {
    frame_at(surface_pos_for(tile, world.height(tile)), tile_normal(tile), tile, direction, lift, scale)
}

/// Forward direction on the tangent plane at `tile`, smoothly turned between the
/// previous and current directions by `frame_alpha`.
pub(crate) fn bot_forward(tile: TileCoord, prev_dir: (i32, i32), dir: (i32, i32), frame_alpha: f32) -> Vec3 {
    let up = tile_normal(tile).normalize();
    let project = |d: (i32, i32)| -> Vec3 {
        let v = tile.face.u_axis() * d.0 as f32 + tile.face.v_axis() * d.1 as f32;
        let p = v - up * v.dot(up);
        if p.length_squared() < 1e-12 { up.cross(Vec3::X).normalize() } else { p.normalize() }
    };
    let prev_fwd = project(prev_dir);
    let curr_fwd = project(dir);
    let dot = prev_fwd.dot(curr_fwd);
    if prev_dir == dir || dot > 0.9999 {
        return curr_fwd;
    }
    let t = frame_alpha.clamp(0.0, 1.0);
    if dot < -0.999 {
        // 180-degree reversal: rotate prev_fwd around `up` by PI * t so the turn
        // never pitches or degenerates.
        let q = glam::Quat::from_axis_angle(up, std::f32::consts::PI * t);
        (q * prev_fwd).normalize()
    } else {
        prev_fwd.slerp(curr_fwd, t).normalize()
    }
}

pub(crate) fn frame_at_forward(position: Vec3, up: Vec3, forward: Vec3, lift: f32, scale: f32) -> Mat4 {
    let up = up.normalize_or_zero();
    let tangent = forward - up * forward.dot(up);
    let forward = if tangent.length_squared() < 1e-12 {
        up.cross(Vec3::X).normalize()
    } else {
        tangent.normalize()
    };
    let right = up.cross(forward).normalize();
    Mat4::from_translation(position + up * lift)
        * Mat4::from_mat3(Mat3::from_cols(right, up, forward)) * Mat4::from_scale(Vec3::splat(scale))
}

pub(crate) fn bot_frame(position: Vec3, up: Vec3, bot: &Bot, frame_alpha: f32, lift: f32, scale: f32) -> Mat4 {
    if bot.prev_direction == bot.direction {
        return frame_at(position, up, bot.tile, bot.direction, lift, scale);
    }
    let forward = bot_forward(bot.tile, bot.prev_direction, bot.direction, frame_alpha);
    frame_at_forward(position, up, forward, lift, scale)
}

fn cube(model: Mat4, color: [f32; 3], glow: f32) -> EInst {
    EInst { model, color: [color[0], color[1], color[2], glow], emissive: [color[0]*glow, color[1]*glow, color[2]*glow, 0.0], anim: [0.0; 4] }
}

const ORBITAL_SATELLITE_ORBITS: [(f32, f32, f32, f32, f32); 3] = [
    (86.0, 0.72, 0.25, 0.18, 0.85),
    (85.0, -0.58, 2.25, -0.14, 2.40),
    (87.5, 0.88, 4.10, 0.22, 4.35),
];

fn orbital_satellite_basis(time: f32, orbit: (f32, f32, f32, f32, f32)) -> Mat4 {
    let (radius, inclination, ascending_node, speed, phase0) = orbit;
    let theta = phase0 + time * speed;
    let rotation = Mat3::from_rotation_y(ascending_node) * Mat3::from_rotation_x(inclination);
    let pos = rotation * Vec3::new(theta.cos(), 0.0, theta.sin()) * radius;
    let vel = rotation * Vec3::new(-theta.sin(), 0.0, theta.cos()) * speed.signum();
    let up = pos.normalize();
    let forward = vel.normalize();
    let right = up.cross(forward).normalize();
    Mat4::from_translation(pos) * Mat4::from_mat3(Mat3::from_cols(right, up, forward))
}

pub fn orbital_satellite_models(time: f32) -> Vec<(ModelId, Mat4, [f32; 3], f32)> {
    ORBITAL_SATELLITE_ORBITS
        .into_iter()
        .map(|orbit| (ModelId::OrbitalSatellite,
            orbital_satellite_basis(time, orbit) * Mat4::from_scale(Vec3::splat(3.2)),
            [1.0; 3], 0.0))
        .collect()
}

pub fn orbital_rescue_station(time: f32) -> (ModelId, Mat4, [f32; 3], f32) {
    let orbit = (96.0, 0.62, 0.95, 0.035, 1.15);
    let matrix = orbital_satellite_basis(time, orbit)
        * Mat4::from_rotation_y(time * 0.45)
        * Mat4::from_scale(Vec3::splat(3.8));
    (ModelId::OrbitalStation, matrix, [1.0; 3], 0.0)
}

pub fn cassini_shepherd_asteroids(time: f32, theme: PlanetTheme) -> Vec<(ModelId, Mat4, [f32; 3], f32)> {
    let ring_n = Vec3::new(-0.371572, 0.834565, 0.406737).normalize();
    let ring_u = ring_n.cross(Vec3::Y).normalize();
    let ring_v = ring_n.cross(ring_u).normalize();
    let tint = match theme {
        PlanetTheme::Terran => [0.76, 0.84, 0.96],
        PlanetTheme::Archipelago => [0.64, 0.90, 0.98],
        PlanetTheme::FrozenAlpine => [0.84, 0.95, 1.0],
        PlanetTheme::VolcanicIron => [0.62, 0.44, 0.36],
        PlanetTheme::AetherDesert => [0.94, 0.78, 0.54],
    };
    (0..18)
        .map(|i| {
            let radius = 126.5 + ((i * 7) % 11) as f32 * 0.28;
            let theta = i as f32 / 18.0 * std::f32::consts::TAU + time * 0.019;
            let pos = (ring_u * theta.cos() + ring_v * theta.sin()) * radius
                + ring_n * (((i % 5) as f32 - 2.0) * 0.45);
            let scale = 0.85 + ((i * 5) % 7) as f32 * 0.18;
            let tumble = Mat4::from_rotation_y(time * 0.14 + i as f32 * 1.3)
                * Mat4::from_rotation_x(time * 0.09 + i as f32 * 0.7);
            (ModelId::ShepherdAsteroid,
                Mat4::from_translation(pos) * tumble * Mat4::from_scale(Vec3::splat(scale)),
                tint, 0.0)
        })
        .collect()
}

pub fn orbital_satellite_beacons(time: f32) -> Vec<EInst> {
    ORBITAL_SATELLITE_ORBITS
        .into_iter()
        .enumerate()
        .map(|(idx, orbit)| {
            let color = if idx % 2 == 0 { [0.18, 0.95, 1.0] } else { [1.0, 0.72, 0.18] };
            let glow = 1.6 + 3.2 * (0.5 + 0.5 * (time * 3.2 + idx as f32 * 2.1).sin()).powi(2);
            let matrix = orbital_satellite_basis(time, orbit)
                * Mat4::from_translation(Vec3::new(0.0, 1.8, 0.0))
                * Mat4::from_scale(Vec3::splat(0.32));
            let mut beacon = cube(matrix, color, glow);
            beacon.emissive[3] = 1.0;
            beacon
        })
        .collect()
}

pub fn orbital_satellite_scan_beams(time: f32) -> Vec<EInst> {
    let mut beams = Vec::with_capacity(9);
    for (idx, orbit) in ORBITAL_SATELLITE_ORBITS.into_iter().enumerate() {
        let color = if idx % 2 == 0 { [0.16, 0.90, 1.0] } else { [1.0, 0.72, 0.22] };
        for step in 0..3 {
            let phase = (time * 0.85 + idx as f32 * 0.37 + step as f32 / 3.0).fract();
            let y = -1.2 - phase * 4.4;
            let width = 0.22 + phase * 1.15;
            let glow = (2.2 * (1.0 - phase * 0.72)).max(0.45);
            let matrix = orbital_satellite_basis(time, orbit)
                * Mat4::from_translation(Vec3::new(0.0, y, 0.0))
                * Mat4::from_scale(Vec3::new(width, 0.08, width));
            let mut beam = cube(matrix, color, glow);
            beam.emissive[3] = 1.0;
            beams.push(beam);
        }
    }
    beams
}

pub fn orbital_satellite_thruster_trails(time: f32) -> Vec<EInst> {
    let mut trails = Vec::with_capacity(9);
    for (idx, &orbit) in ORBITAL_SATELLITE_ORBITS.iter().enumerate() {
        let color = if idx % 2 == 0 { [0.22, 0.92, 1.0] } else { [0.75, 0.88, 1.0] };
        for step in 0..3 {
            let phase = (time * 1.15 + idx as f32 * 0.29 + step as f32 / 3.0).fract();
            let z = -1.2 - phase * 3.4;
            let scale = Vec3::new(0.24 * (1.0 - phase * 0.55), 0.24 * (1.0 - phase * 0.55), 0.55 + phase * 0.35);
            let glow = (3.0 * (1.0 - phase * 0.72)).max(0.55);
            let matrix = orbital_satellite_basis(time, orbit)
                * Mat4::from_translation(Vec3::new(0.0, 0.0, z))
                * Mat4::from_scale(scale);
            let mut mote = cube(matrix, color, glow);
            mote.emissive[3] = 1.0;
            trails.push(mote);
        }
    }
    trails
}

pub struct SceneInstances {
    pub models: Vec<(ModelId, EInst)>,
    pub cubes: Vec<EInst>,
}

impl SceneInstances {
    fn model(&mut self, id: ModelId, matrix: Mat4, tint: [f32; 3]) {
        self.model_glow(id, matrix, tint, 0.0);
    }

    fn model_glow(&mut self, id: ModelId, matrix: Mat4, tint: [f32; 3], glow: f32) {
        self.models.push((id, EInst {
            model: matrix,
            color: [tint[0], tint[1], tint[2], 1.0],
            emissive: [tint[0] * glow, tint[1] * glow, tint[2] * glow, 0.0],
            anim: [0.0; 4],
        }));
    }
}

/// Interpolate across the cube-sphere rather than through its centre. At a
/// simulation tick the bot is at prev_tile; by the next tick it is at tile.
pub fn bot_position(world: &World, bot: &Bot, frame_alpha: f32) -> Vec3 {
    let t = if bot.prev_tile == bot.tile { 0.0 } else { frame_alpha.clamp(0.0, 1.0) };
    let a = bot.prev_tile.normal();
    let b = bot.tile.normal();
    let omega = a.dot(b).clamp(-1.0, 1.0).acos();
    let up = if omega < 1e-5 {
        a
    } else {
        (a * ((1.0 - t) * omega).sin() + b * (t * omega).sin()) / omega.sin()
    };
    let height = world.height(bot.prev_tile) as f32 * (1.0 - t) + world.height(bot.tile) as f32 * t;
    let radius = if bot.depth == 0 {
        PLANET_R + height * crate::voxel::LAYER_H
    } else {
        PLANET_R - bot.depth as f32 * crate::voxel::LAYER_H * 2.0
    };
    up * radius
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum BotAnimation {
    Idle,
    Walk,
    Skill,
    Fall,
    Blocker,
    Floater,
    Bomber,
}

fn bot_animation(bot: &Bot) -> BotAnimation {
    if bot.bomb_ticks.is_some() {
        return BotAnimation::Bomber;
    }
    if bot.state == BotState::Falling && bot.skills.contains(&SkillKind::Floater) {
        return BotAnimation::Floater;
    }
    match bot.state {
        BotState::Falling | BotState::Splatted | BotState::LostToHazard => BotAnimation::Fall,
        BotState::Marching if bot.skills.contains(&SkillKind::Blocker) => BotAnimation::Blocker,
        BotState::Marching
            if [
                SkillKind::Builder,
                SkillKind::Basher,
                SkillKind::Digger,
                SkillKind::Miner,
                SkillKind::Climber,
            ]
            .into_iter()
            .any(|skill| bot.skills.contains(&skill)) =>
        {
            BotAnimation::Skill
        }
        BotState::Marching if bot.prev_tile != bot.tile => BotAnimation::Walk,
        BotState::Marching | BotState::Rescued => BotAnimation::Idle,
    }
}

fn skill_particles(world: &World, bot: &Bot, frame_alpha: f32, phase: f32) -> Vec<EInst> {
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

fn skill_active_accents(world: &World, bot: &Bot, tick: u32, frame_alpha: f32) -> Vec<EInst> {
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

fn ship_launch_offset(position: Vec3, won: bool, frame_alpha: f32) -> Vec3 {
    if !won { return Vec3::ZERO; }
    let t = frame_alpha.clamp(0.0, 1.0);
    position.normalize() * (12.0 * t)
}

fn ship_idle_ion_wisps(world: &World, sim: &GameSim, frame_alpha: f32) -> Vec<EInst> {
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

fn ship_liftoff_plume(world: &World, sim: &GameSim, frame_alpha: f32) -> Vec<EInst> {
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

fn ship_liftoff_shockwave(world: &World, sim: &GameSim, frame_alpha: f32) -> Vec<EInst> {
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

pub fn bot_tint(state: BotState) -> [f32; 3] {
    match state {
        BotState::Marching => [0.25, 0.85, 1.0],
        BotState::Falling => [1.0, 0.82, 0.16],
        BotState::Splatted | BotState::LostToHazard => [1.0, 0.16, 0.08],
        BotState::Rescued => [0.35, 1.0, 0.45],
    }
}

fn redirect_arrow(world: &World, bot: &Bot, frame_alpha: f32, redirect: Redirect) -> (ModelId, EInst) {
    let direction = redirect.apply(bot.direction);
    let up = bot_position(world, bot, frame_alpha).normalize();
    let center = bot_position(world, bot, frame_alpha);
    let base = frame_at(center, up, bot.tile, direction, 1.15, 0.85);
    (ModelId::HoloArrow, cube(base, [1.0, 0.72, 0.08], 1.8))
}

fn scanner_pulse(world: &World, sim: &GameSim, scanner_until_tick: u32) -> Vec<EInst> {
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

fn selection_ring(position: Vec3, bot: &Bot, frame_alpha: f32) -> Vec<EInst> {
    let up = position.normalize();
    let base = bot_frame(position, up, bot, frame_alpha, 0.04, 1.0);
    (0..24).map(|i| {
        let angle = i as f32 / 24.0 * std::f32::consts::TAU;
        let matrix = base * Mat4::from_rotation_y(angle)
            * Mat4::from_translation(Vec3::new(0.72, 0.0, 0.0))
            * Mat4::from_scale(Vec3::new(0.13, 0.035, 0.13));
        cube(matrix, [1.0, 0.72, 0.08], 3.0)
    }).collect()
}

fn underground_depth_tether(world: &World, bot: &Bot, frame_alpha: f32) -> Vec<EInst> {
    if world.cutaway_mode == crate::voxel::CutawayMode::Off || bot.depth == 0 {
        return Vec::new();
    }
    let position = bot_position(world, bot, frame_alpha);
    let up = position.normalize();
    let base = bot_frame(position, up, bot, frame_alpha, 0.0, 1.0);
    (0..3).map(|i| {
        let matrix = base * Mat4::from_translation(Vec3::new(0.0, 0.38 + i as f32 * 0.24, 0.0))
            * Mat4::from_scale(Vec3::new(0.09, 0.045, 0.09));
        cube(matrix, [0.08, 0.75, 1.0], 3.4)
    }).collect()
}

fn blocker_ground_halo(world: &World, bot: &Bot, tick: u32, frame_alpha: f32) -> Vec<EInst> {
    if bot.state != BotState::Marching || !bot.skills.contains(&SkillKind::Blocker) {
        return Vec::new();
    }
    let position = bot_position(world, bot, frame_alpha);
    let base = bot_frame(position, position.normalize(), bot, frame_alpha, 0.04, 1.0);
    let pulse = 0.9 + 0.1 * ((tick as f32 + frame_alpha) * 3.0).sin();
    (0..12).map(|i| {
        let angle = i as f32 / 12.0 * std::f32::consts::TAU;
        let matrix = base * Mat4::from_rotation_y(angle)
            * Mat4::from_translation(Vec3::new(0.44, 0.0, 0.0))
            * Mat4::from_scale(Vec3::new(0.12, 0.025, 0.055) * pulse);
        cube(matrix, [1.0, 0.68, 0.12], 2.6)
    }).collect()
}

fn bomber_warning_ring(world: &World, bot: &Bot, tick: u32, frame_alpha: f32) -> Vec<EInst> {
    let Some(bomb_ticks) = bot.bomb_ticks else { return Vec::new(); };
    let progress = (1.0 - bomb_ticks as f32 / crate::sim::BOMB_DURATION_TICKS as f32).clamp(0.0, 1.0);
    let position = bot_position(world, bot, frame_alpha);
    let base = bot_frame(position, position.normalize(), bot, frame_alpha, 0.06 + progress * 0.08, 1.0);
    let pulse = 0.5 + 0.5 * ((tick as f32 + frame_alpha) * 4.0).sin();
    let color = [1.0, 0.12 + 0.58 * progress, 0.04 * (1.0 - progress)];
    (0..16).map(|i| {
        let angle = i as f32 / 16.0 * std::f32::consts::TAU;
        let matrix = base * Mat4::from_rotation_y(angle)
            * Mat4::from_translation(Vec3::new(0.32 + progress * 0.72, 0.0, 0.0))
            * Mat4::from_scale(Vec3::new(0.12, 0.035, 0.055 * (0.8 + pulse * 0.4)));
        cube(matrix, color, 2.4 + pulse * 1.8)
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

fn ship_boarding_beam(world: &World, sim: &GameSim, frame_alpha: f32) -> Vec<EInst> {
    if sim.status != GameStatus::Running
        || sim.saved == 0
        || !sim.level.revealed.contains(&sim.level.ship_tile)
    {
        return Vec::new();
    }
    let time = super::render_time(sim.tick, frame_alpha);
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

fn gate_open_halo(world: &World, tile: TileCoord, tick: u32, frame_alpha: f32) -> Vec<EInst> {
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

fn gate_closed_curtain(world: &World, tile: TileCoord, tick: u32, frame_alpha: f32) -> Vec<EInst> {
    let time = tick as f32 + frame_alpha;
    (0..3).map(|segment| {
        let shimmer = 0.5 + 0.5 * (time * 4.0 + segment as f32 * 0.8).sin();
        let color = if segment % 2 == 0 { [0.12, 0.90, 1.0] } else { [1.0, 0.34, 0.22] };
        let barrier = frame(world, tile, (1, 0), 0.35 + segment as f32 * 0.42, 1.0)
            * Mat4::from_scale(Vec3::new(0.65, 0.020 + shimmer * 0.010, 0.065));
        cube(barrier, color, 2.4 + shimmer * 1.2)
    }).collect()
}

fn trap_active_flare(world: &World, tile: TileCoord, frame_alpha: f32) -> Vec<EInst> {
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

fn pressure_plate_state_ring(world: &World, tile: TileCoord, open: bool, tick: u32, frame_alpha: f32) -> Vec<EInst> {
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

fn scanner_beacon(world: &World, sim: &GameSim, scanner_until_tick: u32) -> Vec<(ModelId, EInst)> {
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

fn portal_ring(world: &World, tile: TileCoord, color: [f32; 3], phase: f32) -> Vec<EInst> {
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

fn portal_sparks(world: &World, tile: TileCoord, color: [f32; 3], phase: f32) -> Vec<EInst> {
    let phase = phase.fract();
    let base = frame(world, tile, (1, 0), 0.0, 1.0);
    (0..4).map(|i| {
        let angle = i as f32 / 4.0 * std::f32::consts::TAU + phase * std::f32::consts::TAU;
        let radius = 0.20 - 0.06 * phase;
        let offset = Vec3::new(angle.cos() * radius, 0.08 + phase * 0.62, angle.sin() * radius);
        cube(base * Mat4::from_translation(offset) * Mat4::from_scale(Vec3::splat(0.035)), color, 2.4)
    }).collect()
}

fn particle_hash(tile: TileCoord, mote: usize) -> f32 {
    let n = (tile.index() as u32).wrapping_mul(17) ^ (mote as u32 + 1).wrapping_mul(101);
    ((n as f32 * 0.0001 + 0.37).sin() * 0.5 + 0.5).clamp(0.0, 1.0)
}

fn ambient_particles(sim: &GameSim, frame_alpha: f32, sun: Vec3) -> Vec<EInst> {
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

fn bot_headlight(world: &World, bot: &Bot, frame_alpha: f32, sun: Vec3) -> Option<EInst> {
    if bot.state != BotState::Marching {
        return None;
    }
    let position = bot_position(world, bot, frame_alpha);
    if bot.depth == 0 && position.normalize().dot(sun) >= 0.05 {
        return None;
    }
    let base = bot_frame(position, position.normalize(), bot, frame_alpha, 0.05, 1.0);
    let color = if bot.depth > 0 { [0.55, 0.88, 1.0] } else { [1.0, 0.88, 0.65] };
    Some(cube(base * Mat4::from_translation(Vec3::new(0.0, 0.20, 0.50))
        * Mat4::from_scale(Vec3::new(0.14, 0.10, 0.07)), color, 4.0))
}

fn bot_footstep_wake(world: &World, bot: &Bot, frame_alpha: f32) -> Option<EInst> {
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

fn bot_model_id(bot: &Bot) -> ModelId {
    if bot.skills.contains(&SkillKind::Bomber) {
        ModelId::BotBomber
    } else if bot.skills.contains(&SkillKind::Blocker) {
        ModelId::BotBlocker
    } else if bot.skills.contains(&SkillKind::Climber) {
        ModelId::BotClimber
    } else if bot.skills.contains(&SkillKind::Floater) {
        ModelId::BotFloater
    } else if bot.skills.contains(&SkillKind::Digger)
        || bot.skills.contains(&SkillKind::Miner)
    {
        ModelId::BotDeepMiner
    } else if bot.skills.contains(&SkillKind::Basher) {
        ModelId::BotMiner
    } else if bot.skills.contains(&SkillKind::Builder) {
        ModelId::BotHauler
    } else {
        ModelId::BotResearcher
    }
}

fn route_preview_markers(world: &World, sim: &GameSim, route_preview: &[TileCoord]) -> Vec<EInst> {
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

fn skill_preview_markers(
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

type LandmarkEntry = (TileCoord, ModelId, Mat4, [f32; 3], f32);

thread_local! {
    static LANDMARK_CACHE: std::cell::RefCell<Option<(u64, Vec<LandmarkEntry>)>> = const { std::cell::RefCell::new(None) };
}

fn biome_landmark_fingerprint(sim: &GameSim) -> u64 {
    let level = &sim.level;
    let world = &level.world;
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    let mut mix = |x: u64| { hash ^= x; hash = hash.wrapping_mul(0x1000_0000_01b3); };
    mix(world.theme as u64);
    for &height in &world.heights { mix(height as u64); }
    mix(world.overlay.len() as u64);
    let mut overlay_hash: u64 = 0;
    for (tile, block) in &world.overlay {
        overlay_hash ^= tile.index() as u64 ^ (*block as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15);
    }
    mix(overlay_hash);
    mix(level.revealed.len() as u64);
    let mut revealed_hash: u64 = 0;
    for tile in &level.revealed {
        revealed_hash ^= tile.index() as u64 ^ (tile.face as u64).wrapping_mul(0x85eb_ca6b_27bb_91a2);
    }
    mix(revealed_hash);
    mix(level.pod_tile.index() as u64);
    mix(level.ship_tile.index() as u64);
    mix(level.gates.len() as u64);
    for gate in &level.gates { mix(gate.plate.index() as u64); mix(gate.barrier.index() as u64); mix(gate.open as u64); }
    mix(level.teleporters.len() as u64);
    for &(entry, exit) in &level.teleporters { mix(entry.index() as u64); mix(exit.index() as u64); }
    mix(level.traps.len() as u64);
    mix(level.built_tiles.len() as u64);
    mix(level.tunnel_tiles.len() as u64);
    hash
}

fn biome_landmark_candidates(sim: &GameSim) -> Vec<LandmarkEntry> {
    let fingerprint = biome_landmark_fingerprint(sim);
    if let Some(cached) = LANDMARK_CACHE.with(|cache| cache.borrow().as_ref().cloned())
        && cached.0 == fingerprint
    {
        return cached.1;
    }
    let candidates = biome_landmark_candidates_uncached(sim);
    LANDMARK_CACHE.with(|cache| *cache.borrow_mut() = Some((fingerprint, candidates.clone())));
    candidates
}

fn biome_landmark_candidates_uncached(sim: &GameSim) -> Vec<LandmarkEntry> {
    let world = &sim.level.world;
    let terran = world.theme == PlanetTheme::Terran;
    let volcanic = world.theme == PlanetTheme::VolcanicIron;
    let arid = world.theme == PlanetTheme::AetherDesert;
    let cryo = world.theme == PlanetTheme::FrozenAlpine;
    if !terran && !volcanic && !arid && !cryo && world.theme != PlanetTheme::Archipelago {
        return Vec::new();
    }
    let (id, tint, glow) = if terran {
        (ModelId::AetherSpire, [0.22, 0.96, 0.78], 0.85)
    } else if volcanic {
        (ModelId::GeothermalVent, [1.0, 0.35, 0.05], 1.2)
    } else if arid {
        (ModelId::SolarObelisk, [1.0, 0.78, 0.22], 0.9)
    } else if cryo {
        (ModelId::CryoPrism, [0.42, 0.88, 1.0], 0.95)
    } else {
        (ModelId::TidalBeacon, [0.1, 0.75, 1.0], 0.6)
    };
    let pod = sim.level.pod_tile;
    let mut candidates: Vec<TileCoord> = sim.level.revealed.iter().copied().filter(|&tile| {
        let hash = tile.u.wrapping_mul(73_856_093)
            ^ tile.v.wrapping_mul(19_349_663)
            ^ (tile.face as u32).wrapping_mul(83_492_791);
        let interval = if terran || cryo { 31 } else if arid { 29 } else { 37 };
        if !hash.is_multiple_of(interval)
            || tile == sim.level.ship_tile
            || pod == tile
            || [(1, 0), (-1, 0), (0, 1), (0, -1)].into_iter().any(|(du, dv)| step_tile(tile, du, dv) == pod)
            || sim.level.gates.iter().any(|gate| gate.plate == tile || gate.barrier == tile)
            || sim.level.teleporters.iter().any(|&(entry, exit)| entry == tile || exit == tile)
            || sim.level.traps.contains_key(&tile)
            || sim.level.built_tiles.contains(&tile)
            || sim.level.tunnel_tiles.contains(&tile)
            || world.is_water(tile)
        {
            return false;
        }
        let surface_valid = if terran {
            matches!(world.surface_block(tile), Block::Grass | Block::Stone)
        } else if arid {
            matches!(world.surface_block(tile), Block::Sand | Block::Stone)
        } else if volcanic {
            world.surface_block(tile) == Block::Obsidian
        } else if cryo {
            matches!(world.surface_block(tile), Block::Snow | Block::Ice | Block::Stone)
        } else {
            true
        };
        if !surface_valid {
            return false;
        }
        terran || arid || cryo || [(1, 0), (-1, 0), (0, 1), (0, -1)].into_iter().any(|(du, dv)| {
            let adjacent = world.surface_block(step_tile(tile, du, dv));
            if volcanic { adjacent == Block::Lava }
            else { matches!(adjacent, Block::Water | Block::Ice) }
        })
    }).collect();
    candidates.sort_by_key(|tile| tile.index());
    candidates.into_iter().take(8)
        .map(|tile| (tile, id, frame(world, tile, (1, 0), 0.0, 0.65), tint, glow))
        .collect()
}

fn biome_landmarks(sim: &GameSim) -> Vec<(ModelId, Mat4, [f32; 3], f32)> {
    biome_landmark_candidates(sim)
        .into_iter()
        .map(|(_, id, matrix, tint, glow)| (id, matrix, tint, glow))
        .collect()
}

pub fn revealed_landmark_lights(sim: &GameSim) -> Vec<(Vec3, [f32; 4], f32)> {
    let mut lights = Vec::new();
    for (tile, id, _, _, _) in biome_landmark_candidates(sim) {
        if !sim.level.revealed.contains(&tile) { continue; }
        let (lift, color, radius) = match id {
            ModelId::TidalBeacon => (0.85, [0.14, 0.92, 1.0, 1.25], 7.0),
            ModelId::GeothermalVent => (0.45, [1.0, 0.45, 0.12, 1.35], 7.5),
            ModelId::SolarObelisk => (1.05, [1.0, 0.76, 0.24, 1.30], 7.5),
            ModelId::AetherSpire => (1.08, [0.20, 0.95, 0.78, 1.25], 7.2),
            ModelId::CryoPrism => (1.05, [0.44, 0.78, 1.0, 1.30], 7.4),
            _ => continue,
        };
        let position = tile.surface_pos(sim.level.world.height(tile)) + tile.normal() * lift;
        lights.push((position, color, radius));
    }
    lights
}

fn biome_landmark_vfx(sim: &GameSim, time: f32) -> Vec<EInst> {
    let mut out = Vec::new();
    for (tile, id, base, _, _) in biome_landmark_candidates(sim) {
        if !sim.level.revealed.contains(&tile) { continue; }
        match id {
            ModelId::TidalBeacon => {
                out.extend((0..2).map(|beam| {
                    let angle = time * 0.9 + beam as f32 * std::f32::consts::PI;
                    let matrix = base * Mat4::from_rotation_y(angle)
                        * Mat4::from_translation(Vec3::new(0.42, 0.92, 0.0))
                        * Mat4::from_scale(Vec3::new(0.44, 0.018, 0.028));
                    cube(matrix, [0.14, 0.92, 1.0], 3.2)
                }));
            }
            ModelId::GeothermalVent => {
                let hash = tile.u.wrapping_mul(73_856_093)
                    ^ tile.v.wrapping_mul(19_349_663)
                    ^ (tile.face as u32).wrapping_mul(83_492_791);
                let seed = hash as f32 / u32::MAX as f32;
                out.extend((0..3).map(|mote| {
                    let phase = (time * 0.24 + seed + mote as f32 / 3.0).fract();
                    let offset = Vec3::new((mote as f32 - 1.0) * 0.12, 0.52 + phase * 0.70, 0.08);
                    let scale = 0.045 * (1.0 - phase * 0.35);
                    let matrix = base * Mat4::from_translation(offset) * Mat4::from_scale(Vec3::splat(scale));
                    cube(matrix, [1.0, 0.52, 0.14], 2.6)
                }));
            }
            ModelId::SolarObelisk => {
                out.extend((0..2).map(|mote| {
                    let angle = time * 1.15 + mote as f32 * std::f32::consts::PI;
                    let matrix = base * Mat4::from_rotation_y(angle)
                        * Mat4::from_translation(Vec3::new(0.26, 1.05, 0.0))
                        * Mat4::from_scale(Vec3::splat(0.036));
                    cube(matrix, [1.0, 0.82, 0.28], 3.0)
                }));
            }
            ModelId::AetherSpire => {
                out.extend((0..2).map(|mote| {
                    let phase = (time * 0.18 + mote as f32 * 0.5).fract();
                    let angle = time * 1.1 + mote as f32 * std::f32::consts::PI;
                    let matrix = base * Mat4::from_rotation_y(angle)
                        * Mat4::from_translation(Vec3::new(0.24, 0.45 + phase * 0.75, 0.0))
                        * Mat4::from_scale(Vec3::splat(0.034));
                    cube(matrix, [0.24, 0.98, 0.80], 2.9)
                }));
            }
            ModelId::CryoPrism => {
                out.extend((0..2).map(|shard| {
                    let i = shard as f32;
                    let angle = time * 0.95 * (1.0 - 2.0 * i);
                    let y = 0.85 + 0.14 * (time * 1.4 + i * std::f32::consts::PI).sin();
                    let matrix = base * Mat4::from_rotation_y(angle)
                        * Mat4::from_translation(Vec3::new(0.25, y, 0.0))
                        * Mat4::from_scale(Vec3::new(0.045, 0.10, 0.035));
                    let color = if shard == 0 { [0.36, 0.96, 0.82] } else { [0.66, 0.44, 1.0] };
                    cube(matrix, color, 3.1)
                }));
            }
            _ => {}
        }
    }
    out
}

#[allow(clippy::too_many_arguments)]
pub fn build_scene(sim: &GameSim, route_preview: &[TileCoord], skill_preview: &[TileCoord], scanner_until_tick: u32, redirects: &HashMap<u64, Redirect>, selected_id: u64, frame_alpha: f32, sun: Vec3) -> SceneInstances {
    let mut out = SceneInstances { models: Vec::new(), cubes: Vec::new() };
    let world = &sim.level.world;
    for (id, matrix, tint, glow) in orbital_satellite_models(super::render_time(sim.tick, frame_alpha)) {
        let mut instance = cube(matrix, tint, glow);
        instance.emissive[3] = 1.0;
        out.models.push((id, instance));
    }
    let (id, matrix, tint, glow) = orbital_rescue_station(super::render_time(sim.tick, frame_alpha));
    let mut instance = cube(matrix, tint, glow);
    instance.emissive[3] = 1.0;
    out.models.push((id, instance));
    for (id, matrix, tint, glow) in cassini_shepherd_asteroids(
        super::render_time(sim.tick, frame_alpha), world.theme)
    {
        let mut instance = cube(matrix, tint, glow);
        instance.emissive[3] = 1.0;
        out.models.push((id, instance));
    }
    out.cubes.extend(orbital_satellite_beacons(super::render_time(sim.tick, frame_alpha)));
    out.cubes.extend(orbital_satellite_scan_beams(super::render_time(sim.tick, frame_alpha)));
    out.cubes.extend(orbital_satellite_thruster_trails(super::render_time(sim.tick, frame_alpha)));
    out.cubes.extend(route_preview_markers(world, sim, route_preview));
    out.cubes.extend(skill_preview_markers(world, sim, skill_preview, super::render_time(sim.tick, frame_alpha)));
    out.cubes.extend(ambient_particles(sim, frame_alpha, sun));
    out.cubes.extend(victory_fireworks(world, sim, frame_alpha));
    out.cubes.extend(ship_liftoff_plume(world, sim, frame_alpha));
    out.cubes.extend(ship_liftoff_shockwave(world, sim, frame_alpha));
    let revealed = |tile| sim.level.revealed.contains(&tile);
    out.model_glow(ModelId::DropPodPad, frame(world, sim.level.pod_tile, sim.level.initial_direction, 0.0, 1.0), [0.95, 0.85, 0.65], 0.40);
    out.model_glow(ModelId::DropPod, Mat4::from_translation(sim.level.pod_tile.normal() * 0.03) * frame(world, sim.level.pod_tile, sim.level.initial_direction, 0.0, 1.0), [1.0, 0.75, 0.35], 0.6);
    out.cubes.extend(drop_pod_deploy_pulse(world, sim, frame_alpha));
    out.cubes.extend(drop_pod_hatch_sparks(world, sim, frame_alpha));
    if revealed(sim.level.ship_tile) {
        out.model_glow(ModelId::StarshipPad,
            frame(world, sim.level.ship_tile, (1, 0), 0.0, 1.0),
            [0.85, 0.92, 1.0], 0.45);
        let launch = ship_launch_offset(surface_pos_for(sim.level.ship_tile, world.height(sim.level.ship_tile)),
            sim.status == GameStatus::Won, frame_alpha);
        out.model(ModelId::Spaceship, Mat4::from_translation(launch)
            * frame(world, sim.level.ship_tile, (1, 0), 0.06, 1.0), [0.8, 0.9, 1.0]);
        out.cubes.extend(ship_boarding_beam(world, sim, frame_alpha));
        out.cubes.extend(ship_idle_ion_wisps(world, sim, frame_alpha));
        if sim.status == GameStatus::Won {
            let ship_base = frame(world, sim.level.ship_tile, (1, 0), 0.0, 1.0);
            let exhaust_phase = frame_alpha;
            for i in 0..12 {
                let angle = i as f32 * 2.399963;
                let radius = 0.025 + 0.11 * exhaust_phase;
                let offset = Vec3::new(angle.cos() * radius, -0.12 - exhaust_phase * (0.8 + (i % 4) as f32 * 0.2),
                    angle.sin() * radius);
                out.cubes.push(cube(ship_base * Mat4::from_translation(offset)
                    * Mat4::from_scale(Vec3::splat(0.055 * (1.0 - exhaust_phase * 0.6))),
                    [1.0, 0.32 + 0.35 * (1.0 - exhaust_phase), 0.06], 4.0));
            }
        }
    }
    for bot in &sim.bots {
        let position = bot_position(world, bot, frame_alpha);
        let up = position.normalize();
        let id = bot_model_id(bot);
        let (tint, glow) = if bot.bomb_ticks.is_some() {
            let pulse = 0.5 + 0.5 * (sim.tick as f32 * 2.4).sin();
            ([1.0, 1.0 - 0.88 * pulse, 1.0 - 0.92 * pulse], 3.0 + pulse * 2.0)
        } else {
            (bot_tint(bot.state), 0.5)
        };
        out.model_glow(id, bot_frame(position, up, bot, frame_alpha, 0.05, 1.0), tint, glow);
        if let Some(wake) = bot_footstep_wake(world, bot, frame_alpha) {
            out.cubes.push(wake);
        }
        if let Some(headlight) = bot_headlight(world, bot, frame_alpha, sun) {
            out.cubes.push(headlight);
        }
        out.cubes.extend(blocker_ground_halo(world, bot, sim.tick, frame_alpha));
        out.cubes.extend(bomber_warning_ring(world, bot, sim.tick, frame_alpha));
        out.cubes.extend(underground_depth_tether(world, bot, frame_alpha));
        let pose = match bot_animation(bot) {
            BotAnimation::Idle => 1.0,
            BotAnimation::Walk => 2.0,
            BotAnimation::Skill => 3.0,
            BotAnimation::Fall => 4.0,
            BotAnimation::Blocker => 5.0,
            BotAnimation::Floater => 6.0,
            BotAnimation::Bomber => 7.0,
        };
        out.models.last_mut().unwrap().1.anim = [pose, sim.tick as f32 / 4.0 + frame_alpha, 0.0, 0.0];
        if matches!(bot_animation(bot), BotAnimation::Skill) {
            let phase = ((sim.tick as f32 + frame_alpha) * 0.75) % 1.0;
            out.cubes.extend(skill_particles(world, bot, frame_alpha, phase));
        }
        if revealed(bot.tile)
            && (bot.state == BotState::Marching
                || bot.state == BotState::Falling && bot.skills.contains(&SkillKind::Floater))
        {
            out.cubes.extend(skill_active_accents(world, bot, sim.tick, frame_alpha));
        }
        if bot.id == selected_id {
            out.cubes.extend(selection_ring(position, bot, frame_alpha));
        }
        if bot.skills.contains(&SkillKind::Blocker) {
            let redirect = redirects.get(&bot.id).copied().unwrap_or(Redirect::Left);
            out.models.push(redirect_arrow(world, bot, frame_alpha, redirect));
        }
    }
    for &tile in &sim.level.built_tiles {
        if revealed(tile) {
            let model = if world.is_water(tile) { ModelId::BridgeDeck } else { ModelId::RampWedge };
            out.model_glow(model, frame(world, tile, (1, 0), 0.1, 1.0), [0.8, 0.65, 0.35], 0.25);
        }
    }
    for &tile in &sim.level.tunnel_tiles {
        if revealed(tile) {
            out.model_glow(ModelId::TunnelArch, frame(world, tile, (1, 0), 0.05, 0.8), [0.25, 0.85, 1.0], 0.8);
        }
    }
    for (id, matrix, tint, glow) in biome_landmarks(sim) {
        out.model_glow(id, matrix, tint, glow);
    }
    out.cubes.extend(biome_landmark_vfx(sim, sim.tick as f32 + frame_alpha));
    if world.cutaway_mode == crate::voxel::CutawayMode::CoreXRay {
        for ((tile, depth), cell) in &world.underground.overrides {
            if *cell == UndergroundCell::Tunnel {
                let position = tile.normal() * (PLANET_R - *depth as f32 * LAYER_H * 2.0 + LAYER_H * 0.5);
                out.cubes.push(cube(Mat4::from_translation(position) * Mat4::from_scale(Vec3::splat(0.24)), [0.18, 0.9, 1.0], 3.2));
            }
        }
    }
    for (tile, trap) in &sim.level.traps {
        if !revealed(*tile) { continue; }
        let state = trap.state(sim.tick);
        let id = ModelId::HazardTrap;
        let (tint, glow, scale) = match state {
            TrapState::Safe => ([0.12, 0.13, 0.15], 0.0, 0.55),
            TrapState::Warning => {
                let pulse = 0.5 + 0.5 * (sim.tick as f32 * 2.4).sin();
                ([1.0, 0.48, 0.05], 0.8 + pulse * 1.8, 0.62)
            }
            TrapState::Active => ([1.0, 0.18, 0.12], 3.2, 0.72),
        };
        out.model_glow(id, frame(world, *tile, (1, 0), 0.0, scale), tint, glow);
        if state == TrapState::Active {
            out.cubes.extend(trap_active_flare(world, *tile, frame_alpha));
        }
    }
    for gate in &sim.level.gates {
        let xray = world.cutaway_mode == crate::voxel::CutawayMode::CoreXRay;
        if revealed(gate.plate) {
            out.cubes.extend(pressure_plate_state_ring(world, gate.plate, gate.open, sim.tick, frame_alpha));
        }
        if revealed(gate.plate) || xray {
            let tint = if gate.open { [0.15, 1.0, 0.4] } else { [1.0, 0.55, 0.08] };
            out.model_glow(ModelId::PressurePlate, frame(world, gate.plate, (1, 0), 0.02, 1.0), tint, if gate.open { 3.5 } else { 2.0 });
        }
        if revealed(gate.barrier) || xray {
            if gate.open {
                out.model_glow(ModelId::EnergyGate, frame(world, gate.barrier, (1, 0), 0.05, 0.8), [0.15, 1.0, 0.4], 2.5);
                out.cubes.extend(portal_ring(world, gate.barrier, [0.15, 1.0, 0.45],
                    ((sim.tick as f32 + frame_alpha) * 0.5) % 1.0));
                if revealed(gate.barrier) {
                    out.cubes.extend(gate_open_halo(world, gate.barrier, sim.tick, frame_alpha));
                }
            } else {
                out.model_glow(ModelId::EnergyGate, frame(world, gate.barrier, (1, 0), 0.05, 0.8), [1.0, 0.12, 0.16], 2.5);
                if revealed(gate.barrier) {
                    out.cubes.extend(gate_closed_curtain(world, gate.barrier, sim.tick, frame_alpha));
                }
            }
        }
    }
    for &(entry, exit) in &sim.level.teleporters {
        let xray = world.cutaway_mode == crate::voxel::CutawayMode::CoreXRay;
        if revealed(entry) || xray {
            out.model_glow(ModelId::PortalGate, frame(world, entry, (1, 0), 0.0, 0.75), [0.15, 0.95, 1.0], 3.0);
        }
        if revealed(exit) || xray {
            out.model_glow(ModelId::PortalGate, frame(world, exit, (1, 0), 0.0, 0.75), [1.0, 0.25, 0.95], 3.0);
        }
        let phase = ((sim.tick as f32 + frame_alpha) * 0.5) % 1.0;
        if revealed(entry) || xray {
            out.cubes.extend(portal_ring(world, entry, [0.12, 0.9, 1.0], phase));
        }
        if revealed(entry) {
            out.cubes.extend(portal_sparks(world, entry, [0.12, 0.9, 1.0], phase));
        }
        if revealed(exit) || xray {
            out.cubes.extend(portal_ring(world, exit, [1.0, 0.2, 0.9], 1.0 - phase));
        }
        if revealed(exit) {
            out.cubes.extend(portal_sparks(world, exit, [1.0, 0.2, 0.9], 1.0 - phase));
        }
    }
    out.cubes.extend(scanner_pulse(world, sim, scanner_until_tick));
    out.models.extend(scanner_beacon(world, sim, scanner_until_tick));
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sim::{Gate, Hazard, Trap};
    use crate::voxel::{Face, FACE_N};

    #[test]
    fn orbital_satellite_models_and_beacons_orbit_and_animate() {
        let first = orbital_satellite_models(0.0);
        let first_beacons = orbital_satellite_beacons(0.0);
        assert_eq!(first.len(), 3);
        assert_eq!(first_beacons.len(), 3);
        assert!(first.iter().all(|(_, matrix, _, _)| {
            (80.0..90.5).contains(&matrix.w_axis.truncate().length())
                && (matrix.x_axis.truncate().length() - 3.2).abs() < 0.0001
        }));
        assert!(first[0].1.w_axis.truncate().length() > 80.0);
        assert!(first_beacons.iter().all(|beacon| {
            (1.6..=4.8).contains(&beacon.color[3])
                && (beacon.model.x_axis.truncate().length() - 0.32).abs() < 0.0001
        }));

        let later = orbital_satellite_models(2.5);
        let later_beacons = orbital_satellite_beacons(2.5);
        assert!(first.iter().zip(&later).all(|(a, b)| {
            a.1.w_axis.truncate() != b.1.w_axis.truncate()
                && (80.0..90.5).contains(&b.1.w_axis.truncate().length())
        }));
        assert!(first_beacons.iter().zip(&later_beacons).all(|(a, b)| {
            a.model.w_axis.truncate() != b.model.w_axis.truncate() && a.color[3] != b.color[3]
        }));

        let sim = GameSim::new(crate::voxel::r#gen::generate_level(1, 1));
        let scene = build_scene(&sim, &[], &[], 0, &HashMap::new(), u64::MAX, 0.0, Vec3::Y);
        assert!(first.iter().all(|(id, matrix, _, _)| {
            scene.models.iter().any(|(scene_id, instance)| *scene_id == *id && instance.model == *matrix)
        }));
        assert!(first_beacons.iter().all(|beacon| scene.cubes.contains(beacon)));
    }

    #[test]
    fn orbital_satellite_scan_beams_descend_in_space_mode_and_animate() {
        let first = orbital_satellite_scan_beams(0.0);
        assert_eq!(first.len(), 9);
        assert!(first.iter().all(|beam| beam.emissive[3] == 1.0
            && (75.5..88.0).contains(&beam.model.w_axis.truncate().length())));

        let later = orbital_satellite_scan_beams(0.1);
        assert!(first.iter().zip(&later).all(|(a, b)| {
            a.model.w_axis.truncate() != b.model.w_axis.truncate()
                && (75.5..88.0).contains(&b.model.w_axis.truncate().length())
        }));

        let sim = GameSim::new(crate::voxel::r#gen::generate_level(1, 1));
        let scene = build_scene(&sim, &[], &[], 0, &HashMap::new(), u64::MAX, 0.0, Vec3::Y);
        assert!(first.iter().all(|beam| scene.cubes.contains(beam)));
    }

    #[test]
    fn orbital_satellite_thruster_trails_stream_aft_in_space_mode() {
        let first = orbital_satellite_thruster_trails(0.0);
        assert_eq!(first.len(), 9);
        assert!(first.iter().all(|mote| mote.emissive[3] == 1.0
            && (80.0..91.0).contains(&mote.model.w_axis.truncate().length())));
        assert!(first.as_chunks::<3>().0.iter().zip(ORBITAL_SATELLITE_ORBITS.iter()).all(|(motes, &orbit)| {
            let basis = orbital_satellite_basis(0.0, orbit).inverse();
            motes.iter().all(|mote| (basis * mote.model).w_axis.z < -1.0)
        }));

        let later = orbital_satellite_thruster_trails(0.1);
        assert!(first.iter().zip(&later).all(|(a, b)| a.model != b.model
            && a.color[3] != b.color[3]));

        let sim = GameSim::new(crate::voxel::r#gen::generate_level(1, 1));
        let scene = build_scene(&sim, &[], &[], 0, &HashMap::new(), u64::MAX, 0.0, Vec3::Y);
        assert_eq!(first.iter().filter(|mote| scene.cubes.contains(mote)).count(), 9);
    }

    #[test]
    fn orbital_rescue_station_orbits_rotates_and_ignores_surface_fog() {
        let (id, first, tint, glow) = orbital_rescue_station(0.0);
        assert_eq!(id, ModelId::OrbitalStation);
        assert!((95.5..96.5).contains(&first.w_axis.truncate().length()));
        assert!((first.x_axis.length() - 3.8).abs() < 0.0001);
        assert_eq!(tint, [1.0; 3]);
        assert_eq!(glow, 0.0);

        let (_, later, _, _) = orbital_rescue_station(2.5);
        assert!((95.5..96.5).contains(&later.w_axis.truncate().length()));
        assert_ne!(first.w_axis.truncate(), later.w_axis.truncate());
        assert_ne!(first.x_axis, later.x_axis);

        let sim = GameSim::new(crate::voxel::r#gen::generate_level(1, 1));
        let scene = build_scene(&sim, &[], &[], 0, &HashMap::new(), u64::MAX, 0.0, Vec3::Y);
        let (_, instance) = scene.models.iter()
            .find(|(scene_id, _)| *scene_id == ModelId::OrbitalStation)
            .expect("rescue station must be in the scene");
        assert_eq!(instance.emissive[3], 1.0);
        assert_eq!(instance.model, first);
    }

    #[test]
    fn cassini_shepherd_asteroids_orbit_tumble_and_ignore_surface_fog() {
        let ring_n = Vec3::new(-0.371572, 0.834565, 0.406737).normalize();
        let first = cassini_shepherd_asteroids(0.0, PlanetTheme::Terran);
        assert_eq!(first.len(), 18);
        assert!(first.iter().all(|(id, matrix, tint, glow)| {
            let pos = matrix.w_axis.truncate();
            *id == ModelId::ShepherdAsteroid
                && (125.0..131.0).contains(&pos.length())
                && pos.dot(ring_n).abs() < 1.5
                && *tint == [0.76, 0.84, 0.96]
                && *glow == 0.0
        }));
        let later = cassini_shepherd_asteroids(0.25, PlanetTheme::Terran);
        assert!(first.iter().zip(&later).all(|(a, b)| {
            a.1.w_axis.truncate() != b.1.w_axis.truncate()
                && a.1.x_axis != b.1.x_axis
        }));

        let sim = GameSim::new(crate::voxel::r#gen::generate_level(1, 1));
        let scene = build_scene(&sim, &[], &[], 0, &HashMap::new(), u64::MAX, 0.0, Vec3::Y);
        assert_eq!(scene.models.iter().filter(|(id, _)| *id == ModelId::ShepherdAsteroid).count(), 18);
        assert!(first.iter().all(|(id, matrix, _, _)| {
            scene.models.iter().any(|(scene_id, instance)| {
                *scene_id == *id && instance.model == *matrix && instance.emissive[3] == 1.0
            })
        }));
    }

    #[test]
    fn route_preview_marks_only_revealed_tiles_and_empty_is_empty() {
        let mut sim = GameSim::new(crate::voxel::r#gen::generate_level(1, 1));
        let revealed = TileCoord::new(Face::PosY, 20, 20);
        let hidden = TileCoord::new(Face::PosY, 21, 20);
        sim.level.revealed.insert(revealed);
        let markers = route_preview_markers(&sim.level.world, &sim, &[revealed, hidden]);
        assert_eq!(markers.len(), 1);
        assert_eq!(markers[0].color[3], 2.2);
        assert!(route_preview_markers(&sim.level.world, &sim, &[]).is_empty());
    }

    #[test]
    fn skill_action_waypoints_emit_gold_beacons_only_on_revealed_tiles() {
        let mut sim = GameSim::new(crate::voxel::r#gen::generate_level(1, 1));
        let revealed = TileCoord::new(Face::PosY, 20, 20);
        let hidden = TileCoord::new(Face::PosY, 21, 20);
        sim.level.revealed.insert(revealed);
        let markers = skill_preview_markers(&sim.level.world, &sim, &[revealed, hidden], 0.25);
        assert_eq!(markers.len(), 1);
        assert_eq!(markers[0].color[..3], [1.0, 0.72, 0.14]);
        assert!(skill_preview_markers(&sim.level.world, &sim, &[], 0.25).is_empty());
        assert!(skill_preview_markers(&sim.level.world, &sim, &[hidden], 0.25).is_empty());
        let later = skill_preview_markers(&sim.level.world, &sim, &[revealed], 0.75);
        assert_ne!(markers[0].model, later[0].model);
        assert_ne!(markers[0].color[3], later[0].color[3]);
    }

    #[test]
    fn skill_kinds_map_to_distinct_hero_bot_models() {
        let expected = [
            (SkillKind::Bomber, ModelId::BotBomber),
            (SkillKind::Blocker, ModelId::BotBlocker),
            (SkillKind::Climber, ModelId::BotClimber),
            (SkillKind::Floater, ModelId::BotFloater),
            (SkillKind::Digger, ModelId::BotDeepMiner),
            (SkillKind::Miner, ModelId::BotDeepMiner),
            (SkillKind::Basher, ModelId::BotMiner),
            (SkillKind::Builder, ModelId::BotHauler),
        ];
        let tile = TileCoord::new(Face::PosY, 20, 20);
        let mut bot = Bot::new(0, tile, (1, 0), 7);
        assert_eq!(bot_model_id(&bot), ModelId::BotResearcher);
        for (skill, model) in expected {
            bot.skills.clear();
            bot.skills.insert(skill);
            assert_eq!(bot_model_id(&bot), model, "{skill:?}");
        }
    }

    #[test]
    fn bot_motion_interpolates_endpoints_on_sphere() {
        let world = World::new(1);
        let previous = TileCoord::new(Face::PosY, 20, 20);
        let next = TileCoord::new(Face::PosY, 21, 20);
        let mut bot = Bot::new(0, next, (1, 0), 7);
        bot.prev_tile = previous;
        assert!((bot_position(&world, &bot, 0.0) - previous.surface_pos(7)).length() < 1e-4);
        assert!((bot_position(&world, &bot, 1.0) - next.surface_pos(7)).length() < 1e-4);
        let middle = bot_position(&world, &bot, 0.5);
        assert!(middle.is_finite());
        assert!(middle.length() > PLANET_R);
        bot.tile = bot.prev_tile;
        assert!((bot_position(&world, &bot, 0.75) - previous.surface_pos(7)).length() < 1e-4);
    }

    #[test]
    fn underground_and_falling_bots_have_real_positions_and_tints() {
        let world = World::new(1);
        let tile = TileCoord::new(Face::PosY, 20, 20);
        let mut bot = Bot::new(0, tile, (1, 0), 7);
        bot.depth = 2;
        assert!((bot_position(&world, &bot, 0.0) - World::underground_pos(tile, 2)).length() < 1e-4);
        bot.state = BotState::Falling;
        assert_eq!(bot_tint(bot.state), [1.0, 0.82, 0.16]);
    }

    #[test]
    fn underground_depth_tether_requires_cutaway_and_depth() {
        let mut world = World::new(1);
        let tile = TileCoord::new(Face::PosY, 20, 20);
        let mut bot = Bot::new(0, tile, (1, 0), 7);
        bot.depth = 2;
        assert!(underground_depth_tether(&world, &bot, 0.0).is_empty());

        for mode in [
            crate::voxel::CutawayMode::Crust,
            crate::voxel::CutawayMode::Mantle,
            crate::voxel::CutawayMode::CoreXRay,
        ] {
            world.cutaway_mode = mode;
            let pips = underground_depth_tether(&world, &bot, 0.0);
            assert_eq!(pips.len(), 3);
            assert!(pips.iter().all(|pip| pip.color[..3] == [0.08, 0.75, 1.0]));
        }

        bot.depth = 0;
        assert!(underground_depth_tether(&world, &bot, 0.0).is_empty());
    }

    #[test]
    fn terrain_actions_emit_deterministic_state_driven_particles() {
        let world = World::new(1);
        let tile = TileCoord::new(Face::PosY, 20, 20);
        let mut bot = Bot::new(0, tile, (1, 0), 7);
        bot.skills.insert(SkillKind::Digger);
        let first = skill_particles(&world, &bot, 0.25, 0.5);
        assert_eq!(first.len(), 6);
        assert_eq!(first, skill_particles(&world, &bot, 0.25, 0.5));
        let origin = bot_position(&world, &bot, 0.5);
        assert!(first.iter().any(|p| p.model.w_axis.truncate().y < origin.y));
        bot.skills.clear();
        bot.skills.insert(SkillKind::Builder);
        assert!(skill_particles(&world, &bot, 0.25, 0.5).iter()
            .any(|p| (p.model.w_axis.truncate() - bot_position(&world, &bot, 0.5)).length() > 0.2));
    }

    #[test]
    fn revealed_portal_and_plate_accents_are_bounded_deterministic_and_fog_safe() {
        let world = World::new(1);
        let entry = TileCoord::new(Face::PosY, 20, 20);
        let motes = portal_sparks(&world, entry, [0.12, 0.9, 1.0], 0.125);
        assert_eq!(motes.len(), 4);
        assert_eq!(motes, portal_sparks(&world, entry, [0.12, 0.9, 1.0], 0.125));
        let center = frame(&world, entry, (1, 0), 0.0, 1.0).w_axis.truncate();
        assert!(motes.iter().all(|mote| mote.model.w_axis.truncate().distance(center) < 0.75));
        assert!(motes.iter().zip(portal_sparks(&world, entry, [0.12, 0.9, 1.0], 0.75))
            .any(|(a, b)| a.model != b.model));

        let plate = TileCoord::new(Face::PosY, 22, 20);
        let closed = pressure_plate_state_ring(&world, plate, false, 0, 0.25);
        assert_eq!(closed.len(), 16);
        assert!(closed.iter().all(|ring| ring.color[..3] == [1.0, 0.55, 0.08]));
        assert!(closed.iter().zip(pressure_plate_state_ring(&world, plate, false, 2, 0.25))
            .any(|(a, b)| a.color[3] != b.color[3]));
        let open = pressure_plate_state_ring(&world, plate, true, 0, 0.25);
        assert!(open.iter().all(|ring| ring.color == [0.10, 1.0, 0.65, 2.8]));
        assert_eq!(open, pressure_plate_state_ring(&world, plate, true, 2, 0.25));

        let mut sim = GameSim::new(crate::voxel::r#gen::generate_level(1, 1));
        sim.bots.clear();
        sim.level.revealed.clear();
        sim.level.teleporters = vec![(entry, TileCoord::new(Face::PosY, 21, 20))];
        sim.level.gates = vec![Gate { plate, barrier: TileCoord::new(Face::PosY, 23, 20), open: false }];
        sim.level.world.cutaway_mode = crate::voxel::CutawayMode::CoreXRay;
        let hidden = build_scene(&sim, &[], &[], 0, &HashMap::new(), u64::MAX, 0.25, Vec3::Y);
        assert!(hidden.cubes.iter().all(|p| !motes.contains(p) && !closed.contains(p)));
        sim.level.revealed.extend([entry, plate]);
        sim.level.world.cutaway_mode = crate::voxel::CutawayMode::Off;
        let visible = build_scene(&sim, &[], &[], 0, &HashMap::new(), u64::MAX, 0.25, Vec3::Y);
        assert!(motes.iter().all(|mote| visible.cubes.contains(mote)));
        assert!(closed.iter().all(|ring| visible.cubes.contains(ring)));
    }

    #[test]
    fn active_skill_accents_are_deterministic_and_require_revealed_marching_bots() {
        let world = World::new(1);
        let tile = TileCoord::new(Face::PosY, 20, 20);
        let mut bot = Bot::new(0, tile, (1, 0), 7);
        bot.skills.insert(SkillKind::Builder);
        let builder = skill_active_accents(&world, &bot, 0, 0.25);
        assert_eq!(builder.len(), 2);
        assert_eq!(builder, skill_active_accents(&world, &bot, 0, 0.25));
        assert!(builder.iter().all(|spark| spark.color[..3] == [0.15, 0.85, 1.0]));
        for skill in [SkillKind::Basher, SkillKind::Digger, SkillKind::Miner] {
            bot.skills.clear();
            bot.skills.insert(skill);
            let sparks = skill_active_accents(&world, &bot, 3, 0.25);
            assert_eq!(sparks.len(), 2);
            assert!(sparks.iter().all(|spark| spark.color[..3] == [1.0, 0.62, 0.12]));
        }

        let mut sim = GameSim::new(crate::voxel::r#gen::generate_level(1, 1));
        bot.skills.clear();
        bot.skills.insert(SkillKind::Builder);
        sim.bots = vec![bot];
        sim.level.revealed.clear();
        let hidden = build_scene(&sim, &[], &[], 0, &HashMap::new(), u64::MAX, 0.25, Vec3::Y);
        assert!(hidden.cubes.iter().all(|spark| !builder.contains(spark)));
        sim.level.revealed.insert(tile);
        let visible = build_scene(&sim, &[], &[], 0, &HashMap::new(), u64::MAX, 0.25, Vec3::Y);
        assert!(builder.iter().all(|spark| visible.cubes.contains(spark)));
        sim.bots[0].state = BotState::Falling;
        let falling = build_scene(&sim, &[], &[], 0, &HashMap::new(), u64::MAX, 0.25, Vec3::Y);
        assert!(falling.cubes.iter().all(|spark| !builder.contains(spark)));
    }

    #[test]
    fn ship_boarding_beam_is_gated_animated_and_wired_into_scene() {
        let mut sim = GameSim::new(crate::voxel::r#gen::generate_level(1, 1));
        sim.bots.clear();
        sim.saved = 1;
        sim.level.revealed.clear();
        assert!(ship_boarding_beam(&sim.level.world, &sim, 0.25).is_empty());
        sim.level.revealed.insert(sim.level.ship_tile);
        let first = ship_boarding_beam(&sim.level.world, &sim, 0.25);
        assert_eq!(first.len(), 12);
        assert_eq!(first, ship_boarding_beam(&sim.level.world, &sim, 0.25));
        assert!(first.iter().all(|segment| segment.color[..3] == [0.22, 0.98, 0.62]));
        let time = crate::render::render_time(sim.tick, 0.25);
        let base = frame(&sim.level.world, sim.level.ship_tile, (1, 0), 0.0, 1.0);
        for (index, segment) in first.iter().enumerate() {
            let ring = index / 4;
            let seg = index % 4;
            let phase = (time * 0.9 + ring as f32 / 3.0).fract();
            let angle = seg as f32 * std::f32::consts::FRAC_PI_2 + time * 1.2 + ring as f32 * 0.5;
            let expected = cube(base * Mat4::from_rotation_y(angle)
                * Mat4::from_translation(Vec3::new(0.42 - phase * 0.14, 0.08 + phase * 0.62, 0.0))
                * Mat4::from_scale(Vec3::new(0.16, 0.024, 0.045)),
                [0.22, 0.98, 0.62], 2.8 * (1.0 - phase * 0.55));
            assert_eq!(*segment, expected);
        }
        assert!(first.iter().zip(ship_boarding_beam(&sim.level.world, &sim, 0.75))
            .all(|(a, b)| a.model != b.model && a.color[3] != b.color[3]));
        let scene = build_scene(&sim, &[], &[], 0, &HashMap::new(), u64::MAX, 0.25, Vec3::Y);
        assert!(first.iter().all(|segment| scene.cubes.contains(segment)));
        sim.saved = 0;
        assert!(ship_boarding_beam(&sim.level.world, &sim, 0.25).is_empty());
        sim.saved = 1;
        for status in [GameStatus::Won, GameStatus::Lost] {
            sim.status = status;
            assert!(ship_boarding_beam(&sim.level.world, &sim, 0.25).is_empty());
        }
        sim.status = GameStatus::Running;
        sim.level.revealed.remove(&sim.level.ship_tile);
        assert!(ship_boarding_beam(&sim.level.world, &sim, 0.25).is_empty());
    }

    #[test]
    fn climber_and_floater_active_accents_match_their_states() {
        let world = World::new(1);
        let tile = TileCoord::new(Face::PosY, 20, 20);
        let mut bot = Bot::new(0, tile, (1, 0), 7);
        bot.skills.insert(SkillKind::Climber);
        let sparks = skill_active_accents(&world, &bot, 0, 0.25);
        assert_eq!(sparks.len(), 2);
        assert_eq!(sparks, skill_active_accents(&world, &bot, 0, 0.25));
        assert!(sparks.iter().all(|spark| spark.color[..3] == [0.52, 0.78, 1.0]));
        let base = frame_at(bot_position(&world, &bot, 0.25), tile.normal(), tile, bot.direction, 0.0, 1.0);
        for (i, spark) in sparks.iter().enumerate() {
            let local = (base.inverse() * spark.model).w_axis.truncate();
            assert!((local.y - (0.22 + i as f32 * 0.10)).abs() < 1e-4);
            assert!((local.z - 0.34).abs() < 1e-4);
        }
        bot.state = BotState::Falling;
        assert!(skill_active_accents(&world, &bot, 0, 0.25).is_empty());

        bot.skills.clear();
        bot.skills.insert(SkillKind::Floater);
        let motes = skill_active_accents(&world, &bot, 0, 0.25);
        assert_eq!(motes.len(), 2);
        assert!(motes.iter().all(|mote| mote.color[..3] == [0.24, 0.94, 1.0]));
        let base = frame_at(bot_position(&world, &bot, 0.25), tile.normal(), tile, bot.direction, 0.0, 1.0);
        for mote in motes {
            assert!((base.inverse() * mote.model).w_axis.truncate().y < 0.0);
        }

        let mut sim = GameSim::new(crate::voxel::r#gen::generate_level(1, 1));
        sim.bots = vec![bot];
        sim.level.revealed.clear();
        let hidden = build_scene(&sim, &[], &[], 0, &HashMap::new(), u64::MAX, 0.25, Vec3::Y);
        assert!(hidden.cubes.iter().all(|cube| cube.color[..3] != [0.24, 0.94, 1.0]));
        sim.level.revealed.insert(tile);
        let visible = build_scene(&sim, &[], &[], 0, &HashMap::new(), u64::MAX, 0.25, Vec3::Y);
        assert_eq!(visible.cubes.iter().filter(|cube| cube.color[..3] == [0.24, 0.94, 1.0]).count(), 2);
    }

    #[test]
    fn bot_footstep_wake_is_deterministic_and_biome_tinted() {
        let previous = TileCoord::new(Face::PosY, 20, 20);
        let next = TileCoord::new(Face::PosY, 21, 20);
        let mut bot = Bot::new(0, next, (1, 0), 7);
        bot.state = BotState::Marching;
        bot.prev_tile = previous;
        let expected = [
            (PlanetTheme::Terran, [0.65, 0.56, 0.38], 0.4),
            (PlanetTheme::Archipelago, [0.55, 0.85, 0.92], 0.6),
            (PlanetTheme::FrozenAlpine, [0.82, 0.94, 1.0], 0.8),
            (PlanetTheme::VolcanicIron, [1.0, 0.42, 0.12], 1.4),
            (PlanetTheme::AetherDesert, [0.95, 0.78, 0.42], 0.6),
        ];
        for (theme, color, glow) in expected {
            let mut world = World::new(1);
            world.theme = theme;
            let first = bot_footstep_wake(&world, &bot, 0.25).unwrap();
            assert_eq!(first, bot_footstep_wake(&world, &bot, 0.25).unwrap());
            assert_eq!(first.color, [color[0], color[1], color[2], glow]);
            assert_eq!(first.emissive, [color[0] * glow, color[1] * glow, color[2] * glow, 0.0]);
            let base = frame_at(bot_position(&world, &bot, 0.25), bot_position(&world, &bot, 0.25).normalize(), bot.tile, bot.direction, 0.0, 1.0);
            let expected_model = base
                * Mat4::from_translation(Vec3::new(0.0, 0.07, -0.295))
                * Mat4::from_scale(Vec3::splat(0.042 * 0.85));
            assert_eq!(first.model, expected_model);
        }

        let world = World::new(1);
        bot.prev_tile = bot.tile;
        assert!(bot_footstep_wake(&world, &bot, 0.25).is_none());
        bot.prev_tile = previous;
        bot.state = BotState::Falling;
        assert!(bot_footstep_wake(&world, &bot, 0.25).is_none());
        bot.state = BotState::Marching;
        bot.skills.insert(SkillKind::Blocker);
        assert!(bot_footstep_wake(&world, &bot, 0.25).is_none());
        bot.skills.clear();
        bot.depth = 1;
        assert!(bot_footstep_wake(&world, &bot, 0.25).is_none());
    }

    #[test]
    fn real_bot_states_select_walk_idle_skill_and_fall_poses() {
        let tile = TileCoord::new(Face::PosY, 20, 20);
        let mut bot = Bot::new(0, tile, (1, 0), 7);
        assert_eq!(bot_animation(&bot), BotAnimation::Idle);
        bot.prev_tile = TileCoord::new(Face::PosY, 19, 20);
        assert_eq!(bot_animation(&bot), BotAnimation::Walk);
        bot.skills.insert(SkillKind::Digger);
        assert_eq!(bot_animation(&bot), BotAnimation::Skill);
        bot.state = BotState::Falling;
        assert_eq!(bot_animation(&bot), BotAnimation::Fall);
        bot.skills.clear();
        bot.skills.insert(SkillKind::Floater);
        assert_eq!(bot_animation(&bot), BotAnimation::Floater);
        bot.state = BotState::Marching;
        bot.prev_tile = tile;
        bot.skills.clear();
        bot.skills.insert(SkillKind::Blocker);
        assert_eq!(bot_animation(&bot), BotAnimation::Blocker);
        bot.bomb_ticks = Some(crate::sim::BOMB_DURATION_TICKS);
        assert_eq!(bot_animation(&bot), BotAnimation::Bomber);
    }

    #[test]
    fn revealed_running_ship_emits_two_pulsing_idle_ion_wisps() {
        let mut sim = GameSim::new(crate::voxel::r#gen::generate_level(1, 1));
        sim.level.revealed.clear();
        assert!(ship_idle_ion_wisps(&sim.level.world, &sim, 0.25).is_empty());
        sim.level.revealed.insert(sim.level.ship_tile);
        let first = ship_idle_ion_wisps(&sim.level.world, &sim, 0.25);
        assert_eq!(first.len(), 2);
        assert_eq!(first, ship_idle_ion_wisps(&sim.level.world, &sim, 0.25));
        assert!(first.iter().all(|wisp| wisp.color[..3] == [0.18, 0.90, 1.0]));
        let base = frame(&sim.level.world, sim.level.ship_tile, (1, 0), 0.0, 1.0);
        let local: Vec<_> = first.iter().map(|wisp| (base.inverse() * wisp.model).w_axis.truncate()).collect();
        assert!(local[0].x < 0.0 && local[1].x > 0.0);
        assert!(local.iter().all(|position| (position.y - 0.27).abs() < 1e-3 && position.z < -0.59), "{local:?}");
        assert!(first.iter().zip(ship_idle_ion_wisps(&sim.level.world, &sim, 0.75))
            .all(|(a, b)| a.model != b.model && a.color[3] != b.color[3]));
        let scene = build_scene(&sim, &[], &[], 0, &HashMap::new(), u64::MAX, 0.25, Vec3::Y);
        assert!(first.iter().all(|wisp| scene.cubes.contains(wisp)));
        sim.status = GameStatus::Won;
        assert!(ship_idle_ion_wisps(&sim.level.world, &sim, 0.25).is_empty());
    }

    #[test]
    fn drop_pod_pad_grounds_beneath_lifted_drop_pod() {
        let sim = GameSim::new(crate::voxel::r#gen::generate_level(1, 1));
        let scene = build_scene(&sim, &[], &[], 0, &HashMap::new(), u64::MAX, 0.0, Vec3::Y);
        let pad = frame(&sim.level.world, sim.level.pod_tile,
            sim.level.initial_direction, 0.0, 1.0);
        let pod = Mat4::from_translation(sim.level.pod_tile.normal() * 0.03) * pad;
        assert!(scene.models.iter().any(|(id, instance)|
            *id == ModelId::DropPodPad && instance.model == pad));
        assert!(scene.models.iter().any(|(id, instance)|
            *id == ModelId::DropPod && instance.model == pod));
    }

    #[test]
    fn active_drop_pod_emits_three_deterministic_hatch_sparks() {
        let mut sim = GameSim::new(crate::voxel::r#gen::generate_level(1, 1));
        sim.spawned = 0;
        sim.level.revealed.clear();
        assert!(drop_pod_hatch_sparks(&sim.level.world, &sim, 0.25).is_empty());
        sim.level.revealed.insert(sim.level.pod_tile);
        let first = drop_pod_hatch_sparks(&sim.level.world, &sim, 0.25);
        assert_eq!(first.len(), 3);
        assert_eq!(first, drop_pod_hatch_sparks(&sim.level.world, &sim, 0.25));
        assert!(first.iter().all(|spark| spark.color[..3] == [1.0, 0.78, 0.24]));
        assert!(first.iter().zip(drop_pod_hatch_sparks(&sim.level.world, &sim, 0.75))
            .any(|(a, b)| a.model != b.model));
        let scene = build_scene(&sim, &[], &[], 0, &HashMap::new(), u64::MAX, 0.25, Vec3::Y);
        assert!(first.iter().all(|spark| scene.cubes.contains(spark)));
        sim.spawned = sim.level.drop_count as u64;
        assert!(drop_pod_hatch_sparks(&sim.level.world, &sim, 0.25).is_empty());
        sim.spawned = 0;
        sim.status = GameStatus::Won;
        assert!(drop_pod_hatch_sparks(&sim.level.world, &sim, 0.25).is_empty());
    }

    #[test]
    fn victory_only_launches_the_ship_with_bounded_offset() {
        let base = Vec3::Y * PLANET_R;
        assert_eq!(ship_launch_offset(base, false, 1.0), Vec3::ZERO);
        assert_eq!(ship_launch_offset(base, true, 0.0), Vec3::ZERO);
        assert!(ship_launch_offset(base, true, 0.5).length() > 4.0);
        assert!(ship_launch_offset(base, true, 1.0).length() >= 12.0);
        assert!(ship_launch_offset(base, true, 4.0).length() <= 12.0);
    }

    #[test]
    fn starship_pad_stays_grounded_through_reveal_and_victory_liftoff() {
        let mut sim = GameSim::new(crate::voxel::r#gen::generate_level(1, 1));
        sim.bots.clear();
        sim.level.revealed.clear();
        let hidden = build_scene(&sim, &[], &[], 0, &HashMap::new(), u64::MAX, 0.75, Vec3::Y);
        assert!(hidden.models.iter().all(|(id, _)| *id != ModelId::StarshipPad));

        sim.level.revealed.insert(sim.level.ship_tile);
        let running = build_scene(&sim, &[], &[], 0, &HashMap::new(), u64::MAX, 0.75, Vec3::Y);
        let pad = running.models.iter().find(|(id, _)| *id == ModelId::StarshipPad).unwrap();
        assert_eq!(pad.1.model, frame(&sim.level.world, sim.level.ship_tile, (1, 0), 0.0, 1.0));
        let ship = running.models.iter().find(|(id, _)| *id == ModelId::Spaceship).unwrap();
        assert_eq!(ship.1.model, frame(&sim.level.world, sim.level.ship_tile, (1, 0), 0.06, 1.0));

        sim.status = GameStatus::Won;
        let won = build_scene(&sim, &[], &[], 0, &HashMap::new(), u64::MAX, 0.75, Vec3::Y);
        let won_pad = won.models.iter().find(|(id, _)| *id == ModelId::StarshipPad).unwrap();
        assert_eq!(won_pad.1, pad.1);
        let won_ship = won.models.iter().find(|(id, _)| *id == ModelId::Spaceship).unwrap();
        let launch = ship_launch_offset(
            surface_pos_for(sim.level.ship_tile, sim.level.world.height(sim.level.ship_tile)), true, 0.75);
        assert!(launch.length() > 8.0);
        assert_eq!(won_ship.1.model, Mat4::from_translation(launch)
            * frame(&sim.level.world, sim.level.ship_tile, (1, 0), 0.06, 1.0));

        sim.level.revealed.remove(&sim.level.ship_tile);
        let hidden = build_scene(&sim, &[], &[], 0, &HashMap::new(), u64::MAX, 0.75, Vec3::Y);
        assert!(hidden.models.iter().all(|(id, _)| *id != ModelId::StarshipPad));
    }

    #[test]
    fn victory_liftoff_plume_is_revealed_bounded_and_wired_into_the_scene() {
        let mut sim = GameSim::new(crate::voxel::r#gen::generate_level(1, 1));
        sim.level.revealed.clear();
        assert!(ship_liftoff_plume(&sim.level.world, &sim, 0.25).is_empty());
        sim.level.revealed.insert(sim.level.ship_tile);
        assert!(ship_liftoff_plume(&sim.level.world, &sim, 0.25).is_empty());
        sim.status = GameStatus::Won;
        assert!(ship_liftoff_plume(&sim.level.world, &sim, 0.01).is_empty());
        let plume = ship_liftoff_plume(&sim.level.world, &sim, 0.25);
        assert_eq!(plume.len(), 8);
        let base = surface_pos_for(sim.level.ship_tile, sim.level.world.height(sim.level.ship_tile));
        let up = sim.level.ship_tile.normal();
        assert!(plume.iter().all(|node| {
            let height = (node.model.w_axis.truncate() - base).dot(up);
            (0.15..3.0).contains(&height)
        }));
        let scene = build_scene(&sim, &[], &[], 0, &HashMap::new(), u64::MAX, 0.25, Vec3::Y);
        assert!(plume.iter().all(|node| scene.cubes.contains(node)));
        sim.level.revealed.remove(&sim.level.ship_tile);
        assert!(ship_liftoff_plume(&sim.level.world, &sim, 0.25).is_empty());
    }

    #[test]
    fn victory_liftoff_shockwave_expands_and_is_wired_into_the_scene() {
        let mut sim = GameSim::new(crate::voxel::r#gen::generate_level(1, 1));
        sim.level.revealed.clear();
        assert!(ship_liftoff_shockwave(&sim.level.world, &sim, 0.25).is_empty());
        sim.level.revealed.insert(sim.level.ship_tile);
        assert!(ship_liftoff_shockwave(&sim.level.world, &sim, 0.25).is_empty());
        sim.status = GameStatus::Won;
        let early = ship_liftoff_shockwave(&sim.level.world, &sim, 0.25);
        let late = ship_liftoff_shockwave(&sim.level.world, &sim, 0.75);
        assert_eq!(early.len(), 16);
        assert_eq!(late.len(), 16);
        let base = surface_pos_for(sim.level.ship_tile, sim.level.world.height(sim.level.ship_tile))
            + sim.level.ship_tile.normal() * 0.08;
        let radius = |ring: &[EInst]| ring.iter()
            .map(|segment| (segment.model.w_axis.truncate() - base).length())
            .sum::<f32>() / ring.len() as f32;
        assert!((radius(&early) - 1.35).abs() < 1e-4);
        assert!(radius(&late) > radius(&early));
        let scene = build_scene(&sim, &[], &[], 0, &HashMap::new(), u64::MAX, 0.25, Vec3::Y);
        assert!(early.iter().all(|segment| scene.cubes.contains(segment)));
        sim.level.revealed.remove(&sim.level.ship_tile);
        assert!(ship_liftoff_shockwave(&sim.level.world, &sim, 0.25).is_empty());
    }

    #[test]
    fn victory_fireworks_emit_only_when_won_and_revealed() {
        let mut sim = GameSim::new(crate::voxel::r#gen::generate_level(1, 1));
        sim.level.revealed.remove(&sim.level.ship_tile);
        assert!(victory_fireworks(&sim.level.world, &sim, 0.5).is_empty());
        sim.status = GameStatus::Won;
        assert!(victory_fireworks(&sim.level.world, &sim, 0.5).is_empty());
        sim.level.revealed.insert(sim.level.ship_tile);
        let first = victory_fireworks(&sim.level.world, &sim, 0.25);
        assert_eq!(first.len(), 18);
        assert_eq!(first, victory_fireworks(&sim.level.world, &sim, 0.25));
        assert!(first.iter().all(|spark| spark.color[3] == 3.8));
        for color in [[0.15, 0.92, 1.0], [1.0, 0.80, 0.14], [0.18, 1.0, 0.45]] {
            assert_eq!(first.iter().filter(|spark| spark.color[..3] == color).count(), 6);
        }
        let early = victory_fireworks(&sim.level.world, &sim, 0.0);
        let late = victory_fireworks(&sim.level.world, &sim, 1.0);
        assert!(early.iter().zip(late).all(|(a, b)| a.model.w_axis.truncate() != b.model.w_axis.truncate()));
        sim.status = GameStatus::Running;
        assert!(victory_fireworks(&sim.level.world, &sim, 0.5).is_empty());
    }

    #[test]
    fn drop_pod_deploy_pulse_emits_during_spawn_window() {
        let mut sim = GameSim::new(crate::voxel::r#gen::generate_level(1, 1));
        sim.bots.clear();
        sim.tick = 0;
        let early = drop_pod_deploy_pulse(&sim.level.world, &sim, 0.25);
        assert_eq!(early.len(), 10);
        assert_eq!(early, drop_pod_deploy_pulse(&sim.level.world, &sim, 0.25));
        assert_eq!(early.iter().filter(|p| p.color[..3] == [0.15, 0.9, 1.0]).count(), 5);
        assert_eq!(early.iter().filter(|p| p.color[..3] == [1.0, 0.78, 0.12]).count(), 5);
        let phase = 0.25 / 3.0;
        let glow = 2.6 * (1.0 - phase * 0.5);
        assert!(early.iter().all(|p| p.color[3] == glow));
        let center = frame(&sim.level.world, sim.level.pod_tile, (1, 0), 0.05, 1.0)
            .w_axis.truncate();
        let radius = |ring: &[EInst]| ring.iter()
            .map(|p| p.model.w_axis.truncate().distance(center)).sum::<f32>() / ring.len() as f32;
        assert!((radius(&early) - (0.42 + phase * 0.48)).abs() < 1e-4);
        let scene = build_scene(&sim, &[], &[], 0, &HashMap::new(), u64::MAX, 0.25, Vec3::Y);
        assert!(early.iter().all(|p| scene.cubes.contains(p)));

        sim.tick = 2;
        let late = drop_pod_deploy_pulse(&sim.level.world, &sim, 0.25);
        assert!(radius(&late) > radius(&early));
        sim.tick = 3;
        assert!(drop_pod_deploy_pulse(&sim.level.world, &sim, 0.25).is_empty());
        sim.tick = 8;
        assert_eq!(drop_pod_deploy_pulse(&sim.level.world, &sim, 0.25).len(), 10);
        sim.spawned = sim.level.drop_count as u64;
        assert!(drop_pod_deploy_pulse(&sim.level.world, &sim, 0.25).is_empty());
        sim.spawned = 1;
        sim.status = GameStatus::Won;
        assert!(drop_pod_deploy_pulse(&sim.level.world, &sim, 0.25).is_empty());
    }

    #[test]
    fn blocker_arrow_and_scanner_ring_are_instanced() {
        let world = World::new(1);
        let tile = TileCoord::new(Face::PosY, 20, 20);
        let mut bot = Bot::new(0, tile, (1, 0), 7);
        bot.skills.insert(SkillKind::Blocker);
        let (id, arrow) = redirect_arrow(&world, &bot, 0.0, Redirect::Right);
        assert_eq!(id, ModelId::HoloArrow);
        assert_eq!(arrow.color[..3], [1.0, 0.72, 0.08]);

        let mut sim = GameSim::new(crate::voxel::r#gen::generate_level(1, 1));
        let bearing = scanner_beacon(&sim.level.world, &sim, 16);
        assert_eq!(bearing.len(), 1);
        assert_eq!(bearing[0].0, ModelId::HoloArrow);
        assert!(scanner_pulse(&sim.level.world, &sim, 16).len() == 20);
        sim.tick = 8;
        let first = scanner_pulse(&sim.level.world, &sim, 16)[0].model.w_axis.truncate();
        sim.tick = 12;
        let later = scanner_pulse(&sim.level.world, &sim, 16)[0].model.w_axis.truncate();
        assert!(first.distance(later) > 0.01);
        assert!(scanner_pulse(&sim.level.world, &sim, 7).is_empty());
    }

    #[test]
    fn biome_particles_are_bounded_deterministic_and_animated() {
        for planet in [1, 2, 3, 4, 5] {
            let mut sim = GameSim::new(crate::voxel::r#gen::generate_level(planet, 1));
            let sun = sim.level.pod_tile.normal();
            let first = ambient_particles(&sim, 0.25, sun);
            assert_eq!(first.len(), if planet <= 2 { 12 } else { 16 });
            match sim.level.world.theme {
                PlanetTheme::Terran => {
                    assert!(first.iter().all(|mote| mote.color[..3] == [0.82, 0.98, 0.42]));
                    let night = ambient_particles(&sim, 0.25, -sun);
                    assert!(first.iter().zip(night).all(|(day, night)| night.color[3] > day.color[3]));
                }
                PlanetTheme::Archipelago => {
                    assert!(first.iter().all(|mote| mote.color[..3] == [0.62, 0.94, 1.0]));
                }
                PlanetTheme::AetherDesert => {
                    assert!(first.iter().all(|mote| mote.color == [1.0, 0.78, 0.36, 1.6]));
                }
                _ => {}
            }
            assert_eq!(first, ambient_particles(&sim, 0.25, sun));
            let revealed = sim.level.revealed.clone();
            sim.level.revealed.clear();
            assert!(ambient_particles(&sim, 0.25, sun).is_empty());
            sim.level.revealed = revealed;
            sim.tick = 4;
            assert!(first.iter().zip(ambient_particles(&sim, 0.25, sun)).any(|(a, b)|
                a.model.w_axis.truncate().distance(b.model.w_axis.truncate()) > 0.001));
        }
    }

    #[test]
    fn biome_landmarks_are_deterministic_bounded_and_non_gameplay() {
        for (planet, expected) in [(2, ModelId::TidalBeacon), (3, ModelId::CryoPrism), (4, ModelId::GeothermalVent)] {
            let mut sim = GameSim::new(crate::voxel::r#gen::generate_level(planet, 1));
            let volcanic = sim.level.world.theme == PlanetTheme::VolcanicIron;
            let cryo = sim.level.world.theme == PlanetTheme::FrozenAlpine;
            let mut all = Vec::new();
            for face in Face::ALL {
                for u in 0..FACE_N {
                    for v in 0..FACE_N {
                        all.push(TileCoord::new(face, u, v));
                    }
                }
            }
            sim.level.revealed = all.iter().copied().collect();
            if volcanic {
                let lava_spots: Vec<TileCoord> = all.iter().copied().filter(|tile| {
                    let hash = tile.u.wrapping_mul(73_856_093)
                        ^ tile.v.wrapping_mul(19_349_663)
                        ^ (tile.face as u32).wrapping_mul(83_492_791);
                    hash.is_multiple_of(37) && sim.level.world.surface_block(*tile) == Block::Obsidian
                }).map(|tile| step_tile(tile, 1, 0))
                .filter(|adjacent| sim.level.world.surface_block(*adjacent) == Block::Obsidian)
                .take(20)
                .collect();
                for adjacent in lava_spots {
                    sim.level.world.overlay.insert(adjacent, Block::Lava);
                }
            }
            let world = &sim.level.world;
            let mut candidates: Vec<TileCoord> = all.iter().copied().filter(|&tile| {
                let hash = tile.u.wrapping_mul(73_856_093)
                    ^ tile.v.wrapping_mul(19_349_663)
                    ^ (tile.face as u32).wrapping_mul(83_492_791);
                let interval = if cryo { 31 } else { 37 };
                if !hash.is_multiple_of(interval) || world.is_water(tile) { return false; }
                if volcanic && world.surface_block(tile) != Block::Obsidian { return false; }
                if cryo && !matches!(world.surface_block(tile), Block::Snow | Block::Ice | Block::Stone) { return false; }
                cryo || [(1, 0), (-1, 0), (0, 1), (0, -1)].into_iter().any(|(du, dv)| {
                    let block = world.surface_block(step_tile(tile, du, dv));
                    if volcanic { block == Block::Lava } else { matches!(block, Block::Water | Block::Ice) }
                })
            }).collect();
            candidates.sort_by_key(|tile| tile.index());
            assert!(candidates.len() > 12, "not enough test candidates on planet {planet}");
            sim.level.built_tiles.insert(candidates[0]);
            sim.level.built_tiles.insert(candidates[8]);
            sim.level.tunnel_tiles.insert(candidates[1]);
            sim.level.traps.insert(candidates[2], Trap { hazard: Hazard::Vent, period: 8, active_ticks: 1, offset: 0 });
            sim.level.gates.push(Gate { plate: candidates[3], barrier: candidates[4], open: false });
            sim.level.teleporters.push((candidates[5], candidates[6]));
            sim.level.ship_tile = candidates[7];
            sim.level.pod_tile = candidates[9];
            sim.level.revealed.remove(&candidates[10]);

            let first = biome_landmarks(&sim);
            assert_eq!(first, biome_landmarks(&sim));
            assert_eq!(first.len(), 8);
            assert!(first.iter().all(|landmark| landmark.0 == expected));
            let mut excluded = candidates[..9].to_vec();
            excluded.push(candidates[9]);
            excluded.push(candidates[10]);
            excluded.extend([(1, 0), (-1, 0), (0, 1), (0, -1)]
                .into_iter().map(|(du, dv)| step_tile(candidates[9], du, dv)));
            for (index, tile) in excluded.into_iter().enumerate() {
                let position = frame(world, tile, (1, 0), 0.0, 0.65).w_axis.truncate();
                assert!(first.iter().all(|(_, matrix, _, _)| matrix.w_axis.truncate().distance(position) > 0.001),
                    "gameplay or hidden tile spawned a landmark at exclusion {index}: {tile:?}");
            }
            for (id, matrix, tint, glow) in first {
                assert_eq!(id, expected);
                let tile = all.iter().copied().find(|tile| {
                    frame(world, *tile, (1, 0), 0.0, 0.65).w_axis.truncate().distance(matrix.w_axis.truncate()) < 0.001
                }).unwrap();
                assert!(sim.level.revealed.contains(&tile));
                assert!(!world.is_water(tile));
                assert!(tint == [0.1, 0.75, 1.0] && glow == 0.6 || tint == [1.0, 0.35, 0.05] && glow == 1.2 || tint == [0.42, 0.88, 1.0] && glow == 0.95);
            }
        }
    }

    #[test]
    fn cryo_glacial_prisms_emit_vfx_and_lights() {
        let mut sim = GameSim::new(crate::voxel::r#gen::generate_level(3, 1));
        assert_eq!(sim.level.world.theme, PlanetTheme::FrozenAlpine);
        let mut all = Vec::new();
        for face in Face::ALL {
            for u in 0..FACE_N {
                for v in 0..FACE_N {
                    all.push(TileCoord::new(face, u, v));
                }
            }
        }
        sim.level.revealed = all.iter().copied().collect();
        let landmarks = biome_landmark_candidates(&sim);
        assert!(!landmarks.is_empty());
        assert!(landmarks.iter().all(|(tile, id, _, tint, glow)| {
            let hash = tile.u.wrapping_mul(73_856_093)
                ^ tile.v.wrapping_mul(19_349_663)
                ^ (tile.face as u32).wrapping_mul(83_492_791);
            hash.is_multiple_of(31)
                && matches!(sim.level.world.surface_block(*tile), Block::Snow | Block::Ice | Block::Stone)
                && *id == ModelId::CryoPrism && *tint == [0.42, 0.88, 1.0] && *glow == 0.95
        }));
        assert!(landmarks.iter().any(|(tile, ..)| {
            ![(1, 0), (-1, 0), (0, 1), (0, -1)].into_iter().any(|(du, dv)| {
                matches!(sim.level.world.surface_block(step_tile(*tile, du, dv)), Block::Water | Block::Ice)
            })
        }), "expected at least one glacial plateau landmark without water or ice adjacency");

        let lights = revealed_landmark_lights(&sim);
        assert_eq!(lights.len(), landmarks.len());
        for ((tile, _, _, _, _), (position, color, radius)) in landmarks.iter().zip(&lights) {
            let expected = tile.surface_pos(sim.level.world.height(*tile)) + tile.normal() * 1.05;
            assert!(position.distance(expected) < 1e-4);
            assert_eq!(*color, [0.44, 0.78, 1.0, 1.30]);
            assert_eq!(*radius, 7.4);
        }

        let effects = biome_landmark_vfx(&sim, 0.25);
        assert_eq!(effects.len(), landmarks.len() * 2);
        for ((_, _, base, _, _), shards) in landmarks.iter().zip(effects.as_chunks::<2>().0) {
            for (i, shard) in shards.iter().enumerate() {
                let local = (base.inverse() * shard.model).w_axis.truncate();
                let i = i as f32;
                assert!((local.x * local.x + local.z * local.z - 0.25 * 0.25).abs() < 1e-4);
                let expected_y = 0.85 + 0.14 * (0.25 * 1.4 + i * std::f32::consts::PI).sin();
                assert!((local.y - expected_y).abs() < 1e-4);
                let color = if i == 0.0 { [0.36, 0.96, 0.82, 3.1] } else { [0.66, 0.44, 1.0, 3.1] };
                assert_eq!(shard.color, color);
            }
        }
        assert!(effects.iter().zip(biome_landmark_vfx(&sim, 1.25))
            .all(|(a, b)| a.model != b.model));

        sim.level.revealed.clear();
        assert!(biome_landmark_candidates(&sim).is_empty());
        assert!(revealed_landmark_lights(&sim).is_empty());
        assert!(biome_landmark_vfx(&sim, 0.25).is_empty());
    }

    #[test]
    fn terran_aether_spires_emit_vfx_and_emerald_lights_off_route() {
        let mut sim = GameSim::new(crate::voxel::r#gen::generate_level(1, 1));
        assert_eq!(sim.level.world.theme, PlanetTheme::Terran);
        let mut all = Vec::new();
        for face in Face::ALL {
            for u in 0..FACE_N {
                for v in 0..FACE_N {
                    all.push(TileCoord::new(face, u, v));
                }
            }
        }
        sim.level.revealed = all.iter().copied().collect();
        let landmarks = biome_landmark_candidates(&sim);
        assert!(!landmarks.is_empty());
        assert!(landmarks.iter().all(|(_, id, _, tint, glow)|
            *id == ModelId::AetherSpire && *tint == [0.22, 0.96, 0.78] && *glow == 0.85));

        let lights = revealed_landmark_lights(&sim);
        assert_eq!(lights.len(), landmarks.len());
        assert!(lights.iter().all(|(_, color, radius)|
            *color == [0.20, 0.95, 0.78, 1.25] && *radius == 7.2));

        let effects = biome_landmark_vfx(&sim, 0.25);
        assert_eq!(effects.len(), landmarks.len() * 2);
        assert!(effects.iter().all(|effect| effect.color == [0.24, 0.98, 0.80, 2.9]));
        for ((_, _, base, _, _), motes) in landmarks.iter().zip(effects.as_chunks::<2>().0) {
            for mote in motes {
                let local = (base.inverse() * mote.model).w_axis.truncate();
                assert!((0.45..=1.20).contains(&local.y));
                assert!(((local.x * local.x + local.z * local.z).sqrt() - 0.24).abs() < 1e-4);
            }
        }
        assert!(effects.iter().zip(biome_landmark_vfx(&sim, 1.25))
            .any(|(a, b)| a.model != b.model));

        sim.level.revealed.clear();
        assert!(biome_landmark_candidates(&sim).is_empty());
        assert!(revealed_landmark_lights(&sim).is_empty());
        assert!(biome_landmark_vfx(&sim, 0.25).is_empty());
    }

    #[test]
    fn aether_desert_solar_obelisks_emit_vfx_and_warm_lights() {
        let mut sim = GameSim::new(crate::voxel::r#gen::generate_level(5, 1));
        let mut all = Vec::new();
        for face in Face::ALL {
            for u in 0..FACE_N {
                for v in 0..FACE_N {
                    all.push(TileCoord::new(face, u, v));
                }
            }
        }
        sim.level.revealed = all.iter().copied().collect();
        let landmarks = biome_landmark_candidates(&sim);
        assert!(!landmarks.is_empty());
        assert!(landmarks.iter().all(|(_, id, _, tint, glow)|
            *id == ModelId::SolarObelisk && *tint == [1.0, 0.78, 0.22] && *glow == 0.9));

        let lights = revealed_landmark_lights(&sim);
        assert_eq!(lights.len(), landmarks.len());
        assert!(lights.iter().all(|(_, color, radius)|
            *color == [1.0, 0.76, 0.24, 1.30] && *radius == 7.5));

        let effects = biome_landmark_vfx(&sim, 0.25);
        assert_eq!(effects.len(), landmarks.len() * 2);
        assert!(effects.iter().all(|effect| effect.color == [1.0, 0.82, 0.28, 3.0]));
        for ((_, _, base, _, _), motes) in landmarks.iter().zip(effects.as_chunks::<2>().0) {
            for mote in motes {
                let local = (base.inverse() * mote.model).w_axis.truncate();
                assert!((local.y - 1.05).abs() < 1e-4);
                assert!(((local.x * local.x + local.z * local.z).sqrt() - 0.26).abs() < 1e-4);
            }
        }
        assert!(effects.iter().zip(biome_landmark_vfx(&sim, 1.25))
            .any(|(a, b)| a.model != b.model));

        sim.level.revealed.clear();
        assert!(biome_landmark_candidates(&sim).is_empty());
        assert!(revealed_landmark_lights(&sim).is_empty());
        assert!(biome_landmark_vfx(&sim, 0.25).is_empty());
    }

    #[test]
    fn biome_landmark_vfx_is_animated_bounded_and_fog_safe() {
        for (planet, id, per_landmark, color) in [
            (2, ModelId::TidalBeacon, 2, [0.14, 0.92, 1.0]),
            (4, ModelId::GeothermalVent, 3, [1.0, 0.52, 0.14]),
        ] {
            let mut sim = GameSim::new(crate::voxel::r#gen::generate_level(planet, 1));
            let mut all = Vec::new();
            for face in Face::ALL {
                for u in 0..FACE_N {
                    for v in 0..FACE_N {
                        all.push(TileCoord::new(face, u, v));
                    }
                }
            }
            sim.level.revealed = all.iter().copied().collect();
            if id == ModelId::GeothermalVent {
                let lava_spots: Vec<TileCoord> = all.iter().copied().filter(|tile| {
                    let hash = tile.u.wrapping_mul(73_856_093)
                        ^ tile.v.wrapping_mul(19_349_663)
                        ^ (tile.face as u32).wrapping_mul(83_492_791);
                    hash.is_multiple_of(37) && sim.level.world.surface_block(*tile) == Block::Obsidian
                }).map(|tile| step_tile(tile, 1, 0))
                .filter(|adjacent| sim.level.world.surface_block(*adjacent) == Block::Obsidian)
                .take(20)
                .collect();
                for adjacent in lava_spots {
                    sim.level.world.overlay.insert(adjacent, Block::Lava);
                }
            }
            let landmarks = biome_landmark_candidates(&sim);
            assert!(!landmarks.is_empty());
            let first = biome_landmark_vfx(&sim, 0.25);
            assert_eq!(first.len(), landmarks.len() * per_landmark);
            assert_eq!(first, biome_landmark_vfx(&sim, 0.25));
            assert!(first.iter().all(|effect| effect.color[..3] == color));
            for ((_, _, base, _, _), effects) in landmarks.iter().zip(first.chunks_exact(per_landmark)) {
                let local = |effect: &EInst| (base.inverse() * effect.model).w_axis.truncate();
                if id == ModelId::TidalBeacon {
                    assert!((0..2).all(|beam| (local(&effects[beam]) - Vec3::new(0.0, 0.92, 0.0)).length() < 0.5));
                    assert!(local(&effects[0]).x * local(&effects[1]).x < 0.0);
                } else {
                    assert!(effects.iter().all(|mote| (0.52 - 1e-4..=1.22 + 1e-4).contains(&local(mote).y)));
                }
            }
            sim.tick = 1;
            let later = biome_landmark_vfx(&sim, 1.25);
            assert!(first.iter().zip(&later).any(|(a, b)| a.model != b.model));
            sim.level.revealed.clear();
            assert!(biome_landmark_vfx(&sim, 1.25).is_empty());
        }
    }

    #[test]
    fn marching_bots_emit_headlights_only_on_night_or_underground() {
        let world = World::new(1);
        let tile = TileCoord::new(Face::PosY, 20, 20);
        let mut bot = Bot::new(0, tile, (1, 0), 7);
        assert!(bot_headlight(&world, &bot, 0.0, Vec3::Y).is_none());
        assert!(bot_headlight(&world, &bot, 0.0, Vec3::NEG_Y).is_some());
        bot.depth = 2;
        assert!(bot_headlight(&world, &bot, 0.0, Vec3::Y).is_some());
        bot.state = BotState::Falling;
        assert!(bot_headlight(&world, &bot, 0.0, Vec3::Y).is_none());
    }

    #[test]
    fn blocker_ground_halo_is_deterministic_instanced_geometry() {
        let mut sim = GameSim::new(crate::voxel::r#gen::generate_level(1, 1));
        let tile = TileCoord::new(Face::PosY, 20, 20);
        let mut bot = Bot::new(0, tile, (1, 0), 7);
        bot.skills.insert(SkillKind::Blocker);
        sim.bots = vec![bot.clone()];
        let first = build_scene(&sim, &[], &[], 0, &HashMap::new(), u64::MAX, 0.25, Vec3::Y);
        let second = build_scene(&sim, &[], &[], 0, &HashMap::new(), u64::MAX, 0.25, Vec3::Y);
        assert_eq!(first.cubes, second.cubes);
        let halo: Vec<_> = first.cubes.iter().filter(|p| p.color == [1.0, 0.68, 0.12, 2.6]).collect();
        assert_eq!(halo.len(), 12);
        assert_eq!(blocker_ground_halo(&sim.level.world, &bot, 3, 0.25),
            blocker_ground_halo(&sim.level.world, &bot, 3, 0.25));
        bot.state = BotState::Splatted;
        assert!(blocker_ground_halo(&sim.level.world, &bot, 3, 0.25).is_empty());
    }

    #[test]
    fn bomber_warning_ring_is_deterministic_and_expands() {
        let world = World::new(1);
        let tile = TileCoord::new(Face::PosY, 20, 20);
        let mut bot = Bot::new(0, tile, (1, 0), 7);
        bot.bomb_ticks = Some(crate::sim::BOMB_DURATION_TICKS);
        let early = bomber_warning_ring(&world, &bot, 3, 0.25);
        assert_eq!(early, bomber_warning_ring(&world, &bot, 3, 0.25));
        bot.bomb_ticks = Some(1);
        let late = bomber_warning_ring(&world, &bot, 3, 0.25);
        assert_eq!(late.len(), 16);
        let center = bot_position(&world, &bot, 0.25);
        let average_radius = |ring: &[EInst]| ring.iter()
            .map(|p| p.model.w_axis.truncate().distance(center)).sum::<f32>() / ring.len() as f32;
        assert!(average_radius(&late) > average_radius(&early));
        bot.bomb_ticks = None;
        assert!(bomber_warning_ring(&world, &bot, 3, 0.25).is_empty());
    }

    #[test]
    fn open_gate_halo_is_deterministic_instanced_geometry() {
        let mut sim = GameSim::new(crate::voxel::r#gen::generate_level(1, 1));
        sim.bots.clear();
        let barrier = TileCoord::new(Face::PosY, 22, 20);
        sim.level.gates.push(Gate { plate: TileCoord::new(Face::PosY, 21, 20), barrier, open: true });
        sim.level.revealed.insert(barrier);
        let first = build_scene(&sim, &[], &[], 0, &HashMap::new(), u64::MAX, 0.25, Vec3::Y);
        let second = build_scene(&sim, &[], &[], 0, &HashMap::new(), u64::MAX, 0.25, Vec3::Y);
        assert_eq!(first.cubes, second.cubes);
        assert_eq!(first.cubes.iter().filter(|p| p.color[..3] == [0.1, 1.0, 0.45]).count(), 6);
        sim.level.gates[0].open = false;
        assert!(build_scene(&sim, &[], &[], 0, &HashMap::new(), u64::MAX, 0.25, Vec3::Y)
            .cubes.iter().all(|p| p.color[..3] != [0.1, 1.0, 0.45]));
    }

    #[test]
    fn closed_gate_curtains_and_active_trap_flares_respect_state_and_reveal() {
        let mut sim = GameSim::new(crate::voxel::r#gen::generate_level(1, 1));
        sim.bots.clear();
        sim.level.revealed.clear();
        let plate = TileCoord::new(Face::PosY, 21, 20);
        let barrier = TileCoord::new(Face::PosY, 22, 20);
        let trap_tile = TileCoord::new(Face::PosY, 23, 20);
        sim.level.gates.push(Gate { plate, barrier, open: false });
        sim.level.traps.insert(trap_tile, Trap { hazard: Hazard::Spike, period: 4, active_ticks: 1, offset: 0 });

        let curtain_colors = [[0.12, 0.90, 1.0], [1.0, 0.34, 0.22]];
        let flare_colors = [[1.0, 0.24, 0.08], [1.0, 0.68, 0.12]];
        let counts = |scene: &SceneInstances, colors: &[[f32; 3]]| {
            colors.iter().map(|color| scene.cubes.iter().filter(|p| p.color[..3] == *color).count()).collect::<Vec<_>>()
        };

        sim.level.world.cutaway_mode = crate::voxel::CutawayMode::CoreXRay;
        let hidden = build_scene(&sim, &[], &[], 0, &HashMap::new(), u64::MAX, 0.25, Vec3::Y);
        assert_eq!(counts(&hidden, &curtain_colors), [0, 0]);
        assert_eq!(counts(&hidden, &flare_colors), [0, 0]);

        sim.level.revealed.extend([barrier, trap_tile]);
        sim.level.world.cutaway_mode = crate::voxel::CutawayMode::Off;
        let visible = build_scene(&sim, &[], &[], 0, &HashMap::new(), u64::MAX, 0.25, Vec3::Y);
        assert_eq!(counts(&visible, &curtain_colors), [2, 1]);
        assert_eq!(counts(&visible, &flare_colors), [1, 1]);
        let curtain = gate_closed_curtain(&sim.level.world, barrier, 0, 0.25);
        assert!(curtain.iter().zip(gate_closed_curtain(&sim.level.world, barrier, 1, 0.25))
            .any(|(a, b)| a.color[3] != b.color[3]));
        let flare = trap_active_flare(&sim.level.world, trap_tile, 0.0);
        assert!(flare.iter().zip(trap_active_flare(&sim.level.world, trap_tile, 0.5))
            .any(|(a, b)| a.color[3] != b.color[3]));
        let center = frame(&sim.level.world, trap_tile, (1, 0), 0.0, 1.0).w_axis.truncate();
        assert!(flare.iter().all(|p| p.model.w_axis.truncate().distance(center) < 0.75));

        sim.level.gates[0].open = true;
        let open = build_scene(&sim, &[], &[], 0, &HashMap::new(), u64::MAX, 0.25, Vec3::Y);
        assert_eq!(counts(&open, &curtain_colors), [0, 0]);
        sim.level.gates[0].open = false;

        sim.tick = 1;
        let dormant = build_scene(&sim, &[], &[], 0, &HashMap::new(), u64::MAX, 0.25, Vec3::Y);
        assert_eq!(counts(&dormant, &flare_colors), [0, 0]);
        sim.tick = 0;
        sim.level.revealed.remove(&trap_tile);
        let hidden_trap = build_scene(&sim, &[], &[], 0, &HashMap::new(), u64::MAX, 0.25, Vec3::Y);
        assert_eq!(counts(&hidden_trap, &flare_colors), [0, 0]);
    }

    #[test]
    fn bot_forward_slerps_smoothly_across_turns() {
        let tile = TileCoord::new(Face::PosY, 20, 20);
        let up = tile_normal(tile).normalize();

        // 0 degree turn: forward stays put.
        let straight = bot_forward(tile, (1, 0), (1, 0), 0.5);
        assert!((straight.length() - 1.0).abs() < 1e-4);
        assert!(straight.dot(up).abs() < 1e-4);
        assert!((straight - bot_forward(tile, (1, 0), (1, 0), 1.0)).length() < 1e-4);

        // 90 degree turn: midpoint bisects prev90 and end90 smoothly, orthogonal to up, unit length.
        let prev90 = bot_forward(tile, (1, 0), (0, 1), 0.0);
        let mid90 = bot_forward(tile, (1, 0), (0, 1), 0.5);
        let end90 = bot_forward(tile, (1, 0), (0, 1), 1.0);
        assert!((mid90.length() - 1.0).abs() < 1e-4);
        assert!(mid90.dot(up).abs() < 1e-4);
        let half_cos = (prev90.dot(end90).clamp(-1.0, 1.0).acos() * 0.5).cos();
        assert!((mid90.dot(prev90) - half_cos).abs() < 1e-3);
        assert!((mid90.dot(end90) - half_cos).abs() < 1e-3);
        assert!((end90 - bot_forward(tile, (0, 1), (0, 1), 1.0)).length() < 1e-4);

        // 180 degree turn: midpoint stays unit-length and orthogonal to up.
        let mid180 = bot_forward(tile, (1, 0), (-1, 0), 0.5);
        assert!((mid180.length() - 1.0).abs() < 1e-4);
        assert!(mid180.dot(up).abs() < 1e-4);
        assert!((bot_forward(tile, (1, 0), (-1, 0), 0.0) - bot_forward(tile, (1, 0), (1, 0), 1.0)).length() < 1e-4);
        let end180 = bot_forward(tile, (1, 0), (-1, 0), 1.0);
        let expected_end = bot_forward(tile, (-1, 0), (-1, 0), 1.0);
        assert!((end180 - expected_end).length() < 1e-4);
    }
}
