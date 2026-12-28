use glam::Vec3;

use crate::sim::{GameSim, GameStatus, Hazard};
use crate::voxel::TileCoord;
use super::entities;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SunMode { Day, Sunset, Orbit }

pub fn sun_direction(mode: SunMode, time_secs: f32) -> Vec3 {
    match mode {
        SunMode::Day => Vec3::new(0.45, 0.78, 0.42).normalize(),
        SunMode::Sunset => Vec3::new(0.92, 0.16, 0.36).normalize(),
        SunMode::Orbit => {
            let angle = time_secs * 0.08;
            Vec3::new(angle.cos() * 0.88, 0.25 + 0.55 * (angle * 0.5).sin(), angle.sin() * 0.88).normalize()
        }
    }
}
pub fn collect_dynamic_lights(sim: &GameSim, frame_alpha: f32, sun: Vec3) -> ([[f32; 4]; 16], [[f32; 4]; 16]) {
    let mut lights = [[0.0; 4]; 16];
    let mut colors = [[0.0; 4]; 16];
    let mut count = 0usize;
    let mut add_tile_light = |tile: TileCoord, lift: f32, color: [f32; 3], radius: f32, intensity: f32| {
        if count == 16 || !sim.level.revealed.contains(&tile) { return; }
        let position = tile.surface_pos(sim.level.world.height(tile)) + tile.normal() * lift;
        lights[count] = [position.x, position.y, position.z, radius];
        colors[count] = [color[0], color[1], color[2], intensity];
        count += 1;
    };

    add_tile_light(sim.level.pod_tile, 0.8, [1.0, 0.72, 0.25], 6.5, 1.3);
    let ship_color = if sim.status == GameStatus::Won { [1.0, 0.55, 0.14] } else { [0.25, 0.88, 1.0] };
    add_tile_light(sim.level.ship_tile, 1.2, ship_color, 8.0, 1.8);
    for bot in &sim.bots {
        if bot.bomb_ticks.is_some() {
            let pulse = 0.78 + 0.22 * (sim.tick as f32 * 0.55 + frame_alpha).sin();
            add_tile_light(bot.tile, 0.65, [1.0, 0.25, 0.08], 5.5, 2.2 * pulse);
        }
    }
    for &(entry, exit) in &sim.level.teleporters {
        add_tile_light(entry, 0.45, [0.12, 0.88, 1.0], 6.0, 1.5);
        add_tile_light(exit, 0.45, [1.0, 0.20, 0.78], 6.0, 1.5);
    }
    for gate in &sim.level.gates {
        let color = if gate.open { [0.15, 1.0, 0.45] } else { [1.0, 0.14, 0.18] };
        add_tile_light(gate.barrier, 0.5, color, 5.5, 1.4);
    }
    for gate in &sim.level.gates {
        let color = if gate.open { [0.15, 1.0, 0.45] } else { [1.0, 0.72, 0.12] };
        add_tile_light(gate.plate, 0.25, color, 4.0, 0.9);
    }
    for (&tile, trap) in &sim.level.traps {
        if trap.hazard == Hazard::TeslaPylon && trap.active(sim.tick) {
            add_tile_light(tile, 0.75, [0.14, 0.90, 1.0], 5.0, 1.6);
        }
    }

    for bot in &sim.bots {
        if count == 16 { break; }
        let position = entities::bot_position(&sim.level.world, bot, frame_alpha);
        let up = position.normalize_or(bot.tile.normal());
        if !sim.level.revealed.contains(&bot.tile) || bot.state != crate::sim::BotState::Marching || (up.dot(sun) >= 0.12 && bot.depth == 0) { continue; }
        let tangent = bot.tile.face.u_axis() * bot.direction.0 as f32 + bot.tile.face.v_axis() * bot.direction.1 as f32;
        let forward = (tangent - up * tangent.dot(up)).normalize_or(up.cross(Vec3::X).normalize());
        let position = position + forward * 0.5;
        lights[count] = [position.x, position.y, position.z, 4.8];
        colors[count] = [1.0, 0.86, 0.62, 1.4];
        count += 1;
    }
    for (position, color, radius) in entities::revealed_landmark_lights(sim) {
        if count == 16 { break; }
        lights[count] = [position.x, position.y, position.z, radius];
        colors[count] = color;
        count += 1;
    }
    (lights, colors)
}
