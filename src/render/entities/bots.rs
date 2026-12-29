use glam::{Mat4, Vec3};

use crate::sim::{Bot, BotState, Redirect, SkillKind};
use crate::voxel::{World, PLANET_R, TileCoord};
use crate::render::models::ModelId;
use super::{cube, frame_at, frame_at_forward, EInst};

/// Forward direction on the interpolated tangent plane, with each endpoint
/// projected in the face frame it was authored in so cube seams stay smooth.
pub(crate) fn bot_forward(bot: &Bot, frame_alpha: f32) -> Vec3 {
    let project = |tile: TileCoord, direction: (i32, i32)| -> Vec3 {
        let up = tile.normal().normalize();
        let v = tile.face.u_axis() * direction.0 as f32 + tile.face.v_axis() * direction.1 as f32;
        let p = v - up * v.dot(up);
        if p.length_squared() < 1e-12 { up.cross(Vec3::X).normalize() } else { p.normalize() }
    };
    let prev_fwd = project(bot.prev_tile, bot.prev_direction);
    let curr_fwd = project(bot.tile, bot.direction);
    let dot = prev_fwd.dot(curr_fwd);
    if bot.prev_tile == bot.tile && bot.prev_direction == bot.direction || dot > 0.9999 {
        return curr_fwd;
    }
    let t = if bot.prev_tile == bot.tile {
        frame_alpha.clamp(0.0, 1.0)
    } else {
        (bot.prev_move_progress
            + (bot.move_progress - bot.prev_move_progress) * frame_alpha.clamp(0.0, 1.0))
            .clamp(0.0, 1.0)
    };
    if dot < -0.999 {
        // 180-degree reversal: rotate around the surface normal so the turn
        // never pitches or degenerates.
        let up = bot.tile.normal().normalize();
        let q = glam::Quat::from_axis_angle(up, std::f32::consts::PI * t);
        (q * prev_fwd).normalize()
    } else {
        prev_fwd.slerp(curr_fwd, t).normalize()
    }
}
pub(crate) fn bot_frame(position: Vec3, up: Vec3, bot: &Bot, frame_alpha: f32, lift: f32, scale: f32) -> Mat4 {
    if bot.prev_tile.face == bot.tile.face && bot.prev_direction == bot.direction {
        return frame_at(position, up, bot.tile, bot.direction, lift, scale);
    }
    let forward = bot_forward(bot, frame_alpha);
    frame_at_forward(position, up, forward, lift, scale)
}
pub fn bot_position(world: &World, bot: &Bot, frame_alpha: f32) -> Vec3 {
    let t = if bot.prev_tile == bot.tile { 0.0 } else { (bot.prev_move_progress + (bot.move_progress - bot.prev_move_progress) * frame_alpha.clamp(0.0, 1.0)).clamp(0.0, 1.0) };
    let a = bot.prev_tile.normal();
    let b = bot.tile.normal();
    let omega = a.dot(b).clamp(-1.0, 1.0).acos();
    let up = if omega < 1e-5 {
        a
    } else {
        (a * ((1.0 - t) * omega).sin() + b * (t * omega).sin()) / omega.sin()
    };
    let h0 = if bot.prev_tile == bot.tile { world.height(bot.prev_tile) as f32 } else { bot.prev_elev as f32 };
    let h1 = if bot.prev_tile == bot.tile { world.height(bot.tile) as f32 } else { bot.elev as f32 };
    let u = ((t - 0.15) / 0.70).clamp(0.0, 1.0);
    let ht = u * u * (3.0 - 2.0 * u);
    let height = h0 * (1.0 - ht) + h1 * ht;
    let radius_for = |depth: u8, height: f32| {
        if depth == 0 {
            PLANET_R + height * crate::voxel::LAYER_H
        } else {
            PLANET_R - depth as f32 * crate::voxel::LAYER_H * 2.0
        }
    };
    let mut radius = radius_for(bot.depth, height);
    if bot.depth == 0 && bot.prev_depth == 0 {
        if (h1 - h0).abs() > 0.5 {
            radius += (std::f32::consts::PI * t).sin() * 0.14;
        }
    } else {
        let prev_radius = radius_for(bot.prev_depth, h0);
        radius = prev_radius * (1.0 - t) + radius * t;
    }
    up * radius
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BotAnimation {
    Idle,
    Walk,
    Skill,
    Fall,
    Blocker,
    Floater,
    Bomber,
}

pub fn bot_animation(bot: &Bot) -> BotAnimation {
    if bot.bomb_ticks.is_some() {
        return BotAnimation::Bomber;
    }
    if bot.state == BotState::Falling && bot.skills.contains(&SkillKind::Floater) {
        return BotAnimation::Floater;
    }
    match bot.state {
        BotState::Falling | BotState::Splatted | BotState::LostToHazard => BotAnimation::Fall,
        BotState::Marching if bot.prev_tile != bot.tile => BotAnimation::Walk,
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
        BotState::Marching | BotState::Rescued => BotAnimation::Idle,
    }
}
pub fn bot_tint(state: BotState) -> [f32; 3] {
    match state {
        BotState::Marching => [0.25, 0.85, 1.0],
        BotState::Falling => [1.0, 0.82, 0.16],
        BotState::Splatted | BotState::LostToHazard => [1.0, 0.16, 0.08],
        BotState::Rescued => [0.35, 1.0, 0.45],
    }
}

/// M145: vivid, high-saturation role-coded chassis tint so every specialist
/// pops sharply against all five biomes without milky additive washout.
pub fn bot_role_tint(bot: &Bot) -> [f32; 3] {
    if matches!(bot.state, BotState::Splatted | BotState::LostToHazard) {
        return [0.85, 0.14, 0.08];
    }
    if bot.bomb_ticks.is_some() || bot.skills.contains(&SkillKind::Bomber) {
        return [1.0, 0.18, 0.12];
    }
    for (skill, tint) in [
        (SkillKind::Blocker, [1.0, 0.52, 0.08]),
        (SkillKind::Builder, [1.0, 0.84, 0.14]),
        (SkillKind::Basher, [1.0, 0.28, 0.22]),
        (SkillKind::Climber, [0.22, 0.98, 0.44]),
        (SkillKind::Floater, [0.76, 0.42, 1.0]),
        (SkillKind::Digger, [0.98, 0.72, 0.18]),
        (SkillKind::Miner, [0.98, 0.72, 0.18]),
    ] {
        if bot.skills.contains(&skill) {
            return tint;
        }
    }
    [0.42, 0.86, 1.0]
}

pub fn redirect_arrow(world: &World, bot: &Bot, frame_alpha: f32, redirect: Redirect) -> (ModelId, EInst) {
    let direction = redirect.apply(bot.direction);
    let up = bot_position(world, bot, frame_alpha).normalize();
    let center = bot_position(world, bot, frame_alpha);
    let base = frame_at(center, up, bot.tile, direction, 1.15, 0.85);
    (ModelId::HoloArrow, cube(base, [1.0, 0.72, 0.08], 1.8))
}
pub fn selection_ring(position: Vec3, bot: &Bot, frame_alpha: f32) -> Vec<EInst> {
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

pub fn underground_depth_tether(world: &World, bot: &Bot, frame_alpha: f32) -> Vec<EInst> {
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

pub fn blocker_ground_halo(world: &World, bot: &Bot, tick: u32, frame_alpha: f32) -> Vec<EInst> {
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

pub fn bomber_warning_ring(world: &World, bot: &Bot, tick: u32, frame_alpha: f32) -> Vec<EInst> {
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
pub fn bot_headlight(world: &World, bot: &Bot, frame_alpha: f32, sun: Vec3) -> Option<EInst> {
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
pub fn bot_model_id(bot: &Bot) -> ModelId {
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
