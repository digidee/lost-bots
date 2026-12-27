//! Lean Lost Bots instance batching: bots, landmarks, hazards and scanner FX.

use bytemuck::{Pod, Zeroable};
use glam::{Mat3, Mat4, Vec3};

use std::collections::HashMap;

use crate::sim::{Bot, BotState, GameSim, Hazard, Redirect, SkillKind};
use crate::voxel::mesher::MeshVertex;
use crate::voxel::{surface_pos_for, sphere_to_tile, tile_normal, TileCoord, World, PLANET_R};

use super::models::ModelId;

pub const MAX_ENTITIES: usize = 8192;
pub const CUBE_INDICES: u32 = 36;
pub const SCANNER_DURATION_TICKS: u32 = 16;
pub const SCANNER_RADIUS_TILES: f32 = 24.0;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct EInst {
    pub model: Mat4,
    pub color: [f32; 4],
    pub emissive: [f32; 4],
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

fn cube(model: Mat4, color: [f32; 3], glow: f32) -> EInst {
    EInst { model, color: [color[0], color[1], color[2], glow], emissive: [color[0]*glow, color[1]*glow, color[2]*glow, 0.0] }
}

pub struct SceneInstances {
    pub models: Vec<(ModelId, EInst)>,
    pub cubes: Vec<EInst>,
}

impl SceneInstances {
    fn model(&mut self, id: ModelId, matrix: Mat4, tint: [f32; 3]) {
        self.models.push((id, EInst { model: matrix, color: [tint[0], tint[1], tint[2], 1.0], emissive: [0.0; 4] }));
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

pub fn bot_tint(state: BotState) -> [f32; 3] {
    match state {
        BotState::Marching => [0.25, 0.85, 1.0],
        BotState::Falling => [1.0, 0.82, 0.16],
        BotState::Splatted | BotState::LostToHazard => [1.0, 0.16, 0.08],
        BotState::Rescued => [0.35, 1.0, 0.45],
    }
}

fn redirect_arrow(world: &World, bot: &Bot, frame_alpha: f32, redirect: Redirect) -> [EInst; 3] {
    let direction = redirect.apply(bot.direction);
    let up = bot_position(world, bot, frame_alpha).normalize();
    let center = bot_position(world, bot, frame_alpha);
    let base = frame_at(center, up, bot.tile, direction, 1.15, 1.0);
    let shaft = base * Mat4::from_scale(Vec3::new(0.16, 0.16, 0.85));
    let left = base * Mat4::from_translation(Vec3::new(-0.24, 0.0, 0.48))
        * Mat4::from_rotation_y(0.65) * Mat4::from_scale(Vec3::new(0.16, 0.16, 0.58));
    let right = base * Mat4::from_translation(Vec3::new(0.24, 0.0, 0.48))
        * Mat4::from_rotation_y(-0.65) * Mat4::from_scale(Vec3::new(0.16, 0.16, 0.58));
    [cube(shaft, [1.0, 0.72, 0.08], 1.8), cube(left, [1.0, 0.55, 0.04], 1.6), cube(right, [1.0, 0.55, 0.04], 1.6)]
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

pub fn build_scene(sim: &GameSim, scanner_until_tick: u32, redirects: &HashMap<u64, Redirect>, frame_alpha: f32) -> SceneInstances {
    let mut out = SceneInstances { models: Vec::new(), cubes: Vec::new() };
    let world = &sim.level.world;
    let revealed = |tile| sim.level.revealed.contains(&tile);
    out.model(ModelId::DropPod, frame(world, sim.level.pod_tile, sim.level.initial_direction, 0.0, 1.0), [1.0, 0.75, 0.35]);
    if revealed(sim.level.ship_tile) {
        out.model(ModelId::Spaceship, frame(world, sim.level.ship_tile, (1, 0), 0.0, 1.0), [0.8, 0.9, 1.0]);
    }
    for bot in &sim.bots {
        let position = bot_position(world, bot, frame_alpha);
        let up = position.normalize();
        let id = if bot.depth > 0 || bot.skills.contains(&SkillKind::Digger) || bot.skills.contains(&SkillKind::Basher) { ModelId::BotDeepMiner }
            else if bot.skills.contains(&SkillKind::Floater) { ModelId::BotHauler }
            else if bot.skills.contains(&SkillKind::Climber) { ModelId::BotResearcher }
            else { ModelId::BotMiner };
        out.model(id, frame_at(position, up, bot.tile, bot.direction, 0.05, 1.0), bot_tint(bot.state));
        if bot.skills.contains(&SkillKind::Blocker) {
            let redirect = redirects.get(&bot.id).copied().unwrap_or(Redirect::Left);
            out.cubes.extend(redirect_arrow(world, bot, frame_alpha, redirect));
        }
        if bot.skills.contains(&SkillKind::Builder) {
            let next = crate::voxel::step_tile_with_dir(bot.tile, bot.direction.0, bot.direction.1).0;
            let model = if world.is_water(next) { ModelId::BridgeDeck } else { ModelId::RampWedge };
            out.model(model, frame(world, next, bot.direction, 0.1, 1.0), [0.8, 0.65, 0.35]);
        }
    }
    for (tile, trap) in &sim.level.traps {
        if !revealed(*tile) { continue; }
        let active = sim.level.trap_active(*tile, sim.tick);
        let id = match trap.hazard { Hazard::Spike => ModelId::TidalBeacon, Hazard::Vent => ModelId::GeothermalVent };
        let tint = if active { [1.0, 0.12, 0.03] } else { [0.25, 0.18, 0.16] };
        out.model(id, frame(world, *tile, (1, 0), 0.0, 0.55), tint);
    }
    out.cubes.extend(scanner_pulse(world, sim, scanner_until_tick));
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::voxel::Face;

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
    fn blocker_arrow_and_scanner_ring_are_instanced() {
        let world = World::new(1);
        let tile = TileCoord::new(Face::PosY, 20, 20);
        let mut bot = Bot::new(0, tile, (1, 0), 7);
        bot.skills.insert(SkillKind::Blocker);
        assert_eq!(redirect_arrow(&world, &bot, 0.0, Redirect::Right).len(), 3);

        let mut sim = GameSim::new(crate::voxel::r#gen::generate_level(1, 1));
        assert!(scanner_pulse(&sim.level.world, &sim, 16).len() == 20);
        sim.tick = 8;
        let first = scanner_pulse(&sim.level.world, &sim, 16)[0].model.w_axis.truncate();
        sim.tick = 12;
        let later = scanner_pulse(&sim.level.world, &sim, 16)[0].model.w_axis.truncate();
        assert!(first.distance(later) > 0.01);
        assert!(scanner_pulse(&sim.level.world, &sim, 7).is_empty());
    }
}
