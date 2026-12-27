#![cfg(test)]

//! Exact mouse ray to cube-sphere tile picking.

use glam::Vec3;
use super::{MAX_H, PLANET_R, SEA_LEVEL, TileCoord, World, sphere_to_tile};

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TileHit { pub tile: TileCoord, pub normal: Vec3, pub pos: Vec3, pub prev_tile: TileCoord }

fn target_radius(world: &World, tile: TileCoord) -> f32 {
    let mut radius = PLANET_R + world.height(tile) as f32 * super::LAYER_H;
    if world.height(tile) < SEA_LEVEL { radius = radius.max(PLANET_R + (SEA_LEVEL as f32 - 0.12) * super::LAYER_H); }
    radius
}

pub fn raycast(world: &World, origin: Vec3, dir: Vec3, max_dist: f32) -> Option<TileHit> {
    let direction = dir.normalize();
    let outer = PLANET_R + MAX_H as f32 * super::LAYER_H + 1.0;
    let b = origin.dot(direction);
    let c = origin.length_squared() - outer * outer;
    let discriminant = b * b - c;
    if discriminant < 0.0 { return None; }
    let root = discriminant.sqrt();
    let mut distance = (-b - root).max(0.0);
    let end = (-b + root).min(max_dist);
    if distance > end { return None; }
    let mut previous = distance;
    while distance <= end {
        let point = origin + direction * distance;
        let radius = point.length();
        let tile = sphere_to_tile(point / radius);
        if radius <= target_radius(world, tile) + 0.02 {
            let (mut low, mut high) = (previous, distance);
            for _ in 0..26 {
                let middle = (low + high) * 0.5;
                let sample = origin + direction * middle;
                let sample_radius = sample.length();
                let sample_tile = sphere_to_tile(sample / sample_radius);
                if sample_radius <= target_radius(world, sample_tile) { high = middle; } else { low = middle; }
            }
            let hit = origin + direction * high;
            let hit_tile = sphere_to_tile(hit / hit.length());
            return Some(TileHit { tile: hit_tile, normal: hit_tile.normal(), pos: hit, prev_tile: hit_tile });
        }
        previous = distance;
        distance += (0.30f32).max((radius - PLANET_R) * 0.25).min(1.2);
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::voxel::Face;
    #[test]
    fn picks_flat_tile_and_misses_tangent() {
        let world = World::new(1);
        let tile = TileCoord::new(Face::PosY, 20, 20);
        let center = tile.surface_pos(world.height(tile));
        let hit = raycast(&world, center + Vec3::Y * 30.0, Vec3::NEG_Y, 100.0).unwrap();
        assert_eq!(hit.tile, tile);
        assert!(raycast(&world, Vec3::new(300.0, 0.0, 0.0), Vec3::Y, 600.0).is_none());
    }
}
