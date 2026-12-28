use glam::{Mat3, Mat4, Vec3};

use crate::voxel::PlanetTheme;
use crate::render::models::ModelId;
use super::{cube, EInst};

pub(crate) const ORBITAL_SATELLITE_ORBITS: [(f32, f32, f32, f32, f32); 3] = [
    (86.0, 0.72, 0.25, 0.18, 0.85),
    (85.0, -0.58, 2.25, -0.14, 2.40),
    (87.5, 0.88, 4.10, 0.22, 4.35),
];

pub fn orbital_satellite_basis(time: f32, orbit: (f32, f32, f32, f32, f32)) -> Mat4 {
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
