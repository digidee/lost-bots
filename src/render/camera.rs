//! Smooth orbital camera over one spherical voxel planet.

use glam::camera::rh::proj::directx;
use glam::camera::rh::view::look_at_mat4;
use glam::{Mat4, Vec2, Vec3, Vec4};

use crate::voxel::{LAYER_H, PLANET_R};

pub const DIST_MIN: f32 = 12.0;
pub const DIST_MAX: f32 = 320.0;
pub const PRESET_SURFACE: f32 = 34.0;
pub const PRESET_GLOBE: f32 = 160.0;
pub const GLIDE_R: f32 = PLANET_R + 7.0 * LAYER_H;

#[derive(Clone, Copy, Debug)]
pub struct Frustum {
    planes: [Vec4; 6],
}

impl Frustum {
    pub fn from_view_proj(vp: Mat4) -> Self {
        let row0 = vp.row(0);
        let row1 = vp.row(1);
        let row2 = vp.row(2);
        let row3 = vp.row(3);
        let mut planes = [row3 + row0, row3 - row0, row3 + row1, row3 - row1, row2, row3 - row2];
        for plane in &mut planes {
            let length = plane.truncate().length();
            if length > 0.0 {
                *plane /= length;
            }
        }
        Self { planes }
    }

    pub fn intersects_sphere(&self, center: Vec3, radius: f32) -> bool {
        self.planes.iter().all(|p| p.truncate().dot(center) + p.w >= -radius)
    }
}

pub fn smoothstepf(a: f32, b: f32, x: f32) -> f32 {
    let t = ((x - a) / (b - a)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

pub fn halton_jitter(frame_index: u32, size: [u32; 2]) -> Vec2 {
    if size[0] == 0 || size[1] == 0 {
        return Vec2::ZERO;
    }
    fn radical_inverse(mut index: u32, base: u32) -> f32 {
        let mut fraction = 1.0;
        let mut value = 0.0;
        while index > 0 {
            fraction /= base as f32;
            value += fraction * (index % base) as f32;
            index /= base;
        }
        value
    }
    let index = frame_index % 8;
    let jx = radical_inverse(index, 2) - 0.5;
    let jy = radical_inverse(index, 3) - 0.5;
    Vec2::new(2.0 * jx / size[0] as f32, 2.0 * jy / size[1] as f32)
}

pub fn space_alpha(dist: f32) -> f32 { smoothstepf(80.0, 140.0, dist) }

pub struct OrbitCamera {
    pub focus_dir: Vec3,
    pub north: Vec3,
    pub east: Vec3,
    pub yaw: f32,
    pub pitch: f32,
    pub dist: f32,
    pub focus_target: Option<Vec3>,
    pub cinematic: bool,
    pub auto_orbit: bool,
    cinematic_time: f32,
    target_dist: Option<f32>,
    saved_surface_dist: f32,
}

impl Default for OrbitCamera {
    fn default() -> Self {
        Self { focus_dir: Vec3::Y, north: Vec3::NEG_Z, east: Vec3::X,
            yaw: std::f32::consts::FRAC_PI_4, pitch: 50f32.to_radians(),
            dist: PRESET_SURFACE, focus_target: None, cinematic: false, auto_orbit: false, cinematic_time: 0.0,
            target_dist: None, saved_surface_dist: PRESET_SURFACE }
    }
}

impl OrbitCamera {
    pub fn reorthonormalize(&mut self) {
        self.focus_dir = if self.focus_dir.is_finite() && self.focus_dir.length_squared() > 1e-8 { self.focus_dir.normalize() } else { Vec3::Y };
        let fallback = if self.focus_dir.y.abs() < 0.9 { Vec3::Y } else { Vec3::X };
        self.east = (self.east - self.focus_dir * self.east.dot(self.focus_dir)).normalize_or(fallback);
        self.north = self.focus_dir.cross(self.east).normalize();
    }

    pub fn set_focus_dir(&mut self, dir: Vec3) {
        if dir.is_finite() && dir.length_squared() > 1e-8 { self.focus_dir = dir.normalize(); self.reorthonormalize(); }
    }

    pub fn glide_to_dir(&mut self, dir: Vec3) {
        self.cinematic = false;
        if dir.length_squared() > 1e-9 { self.focus_target = Some(dir.normalize()); }
    }

    pub fn cinematic_glide_to_dir(&mut self, dir: Vec3) {
        self.cinematic = true;
        if dir.length_squared() > 1e-9 { self.focus_target = Some(dir.normalize()); }
    }

    pub fn set_cinematic(&mut self, enabled: bool) {
        self.cinematic = enabled;
        self.cinematic_time = 0.0;
    }

    pub fn toggle_auto_orbit(&mut self) {
        self.auto_orbit = !self.auto_orbit;
        if self.auto_orbit { self.cinematic = false; }
    }

    pub fn look_target(&self) -> Vec3 {
        self.focus_dir * GLIDE_R * (1.0 - smoothstepf(140.0, 240.0, self.dist))
    }

    pub fn eye(&self) -> Vec3 {
        let horiz = (self.north * self.yaw.cos() + self.east * self.yaw.sin()) * self.pitch.cos();
        self.look_target() + (horiz + self.focus_dir * self.pitch.sin()) * self.dist
    }

    pub fn view_proj(&self, aspect: f32) -> Mat4 {
        directx::perspective(0.9, aspect, 0.5, 2400.0) * look_at_mat4(self.eye(), self.look_target(), self.focus_dir)
    }

    pub fn jittered_view_proj(&self, aspect: f32, jitter_ndc: Vec2) -> Mat4 {
        Mat4::from_translation(Vec3::new(jitter_ndc.x, jitter_ndc.y, 0.0)) * self.view_proj(aspect)
    }

    pub fn frustum(&self, aspect: f32) -> Frustum {
        Frustum::from_view_proj(self.view_proj(aspect))
    }

    pub fn light_view_proj(&self, extent: f32, sun_dir: Vec3) -> Mat4 {
        let target = self.look_target();
        let view = look_at_mat4(target + sun_dir * extent * 1.6, target, self.focus_dir);
        directx::orthographic(-extent, extent, -extent, extent, 1.0, extent * 4.0) * view
    }

    pub fn project(&self, world: Vec3, aspect: f32, size: [u32; 2]) -> Option<glam::Vec2> {
        let clip = self.view_proj(aspect) * world.extend(1.0);
        if clip.w <= 0.0 || !clip.is_finite() { return None; }
        let ndc = clip.truncate() / clip.w;
        if ndc.x.abs() > 1.0 || ndc.y.abs() > 1.0 { return None; }
        Some(glam::Vec2::new((ndc.x * 0.5 + 0.5) * size[0] as f32, (0.5 - ndc.y * 0.5) * size[1] as f32))
    }

    pub fn orbit(&mut self, dx: f32, dy: f32) {
        self.cinematic = false;
        self.auto_orbit = false;
        self.yaw -= dx * 0.008;
        self.pitch = (self.pitch + dy * 0.008).clamp(22f32.to_radians(), 80f32.to_radians());
    }

    pub fn pan(&mut self, fwd: f32, right: f32, dt: f32) {
        self.cinematic = false;
        self.auto_orbit = false;
        let movement = -(self.north * self.yaw.cos() + self.east * self.yaw.sin()) * fwd
            + (self.north * self.yaw.sin() - self.east * self.yaw.cos()) * right;
        if movement.length_squared() < 1e-12 { return; }
        let axis = self.focus_dir.cross(movement.normalize()).normalize();
        let rotation = glam::Quat::from_axis_angle(axis, (self.dist * 0.55 + 8.0) * dt / GLIDE_R);
        self.focus_dir = (rotation * self.focus_dir).normalize();
        self.north = (rotation * self.north).normalize();
        self.east = (rotation * self.east).normalize();
    }

    pub fn zoom(&mut self, delta: f32) {
        self.cinematic = false;
        self.target_dist = None;
        self.dist = (self.dist * (-delta * 0.002).exp()).clamp(DIST_MIN, DIST_MAX);
    }

    pub fn toggle_globe_view(&mut self) {
        if self.dist < PRESET_GLOBE * 0.72 {
            self.saved_surface_dist = self.dist;
            self.target_dist = Some(PRESET_GLOBE);
        } else {
            self.target_dist = Some(self.saved_surface_dist);
        }
    }

    pub fn zoom_preset(&mut self, dist: f32) { self.dist = dist.clamp(DIST_MIN, DIST_MAX); }

    pub fn tick(&mut self, dt: f32) {
        if self.cinematic {
            self.cinematic_time += dt;
            self.yaw += dt * 0.10;
            self.pitch += (33f32.to_radians() - self.pitch) * (1.0 - (-dt * 1.4).exp());
            self.dist += (16.0 - self.dist) * (1.0 - (-dt * 1.2).exp());
        } else if self.auto_orbit {
            self.yaw += dt * 0.14;
        }
        if let Some(target) = self.target_dist {
            self.dist += (target - self.dist) * (1.0 - (-dt * 8.0).exp());
            if (target - self.dist).abs() <= 0.15 {
                self.dist = target;
                self.target_dist = None;
            }
        }
        let Some(target) = self.focus_target else { return };
        let cross = self.focus_dir.cross(target);
        let axis = if cross.length_squared() < 1e-8 { self.north } else { cross.normalize() };
        let angle = self.focus_dir.dot(target).clamp(-1.0, 1.0).acos();
        let rotation = glam::Quat::from_axis_angle(axis, angle * (1.0 - (-dt * 6.0).exp()));
        self.focus_dir = (rotation * self.focus_dir).normalize();
        self.north = (rotation * self.north).normalize();
        self.east = (rotation * self.east).normalize();
        self.reorthonormalize();
        if self.focus_dir.dot(target) > 0.9999 { self.focus_target = None; }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn halton_jitter_is_distinct_bounded_and_zero_sized_safe() {
        let size = [1600, 900];
        let offsets: Vec<Vec2> = (0..8).map(|frame| halton_jitter(frame, size)).collect();
        for (index, offset) in offsets.iter().enumerate() {
            assert!(offset.x.abs() <= 1.0 / size[0] as f32);
            assert!(offset.y.abs() <= 1.0 / size[1] as f32);
            assert!(offsets[..index].iter().all(|previous| *previous != *offset));
        }
        assert_eq!(halton_jitter(8, size), offsets[0]);
        assert_eq!(halton_jitter(7, [0, 900]), Vec2::ZERO);
        assert_eq!(halton_jitter(7, [1600, 0]), Vec2::ZERO);
    }

    #[test]
    fn cinematic_motion_is_smooth_and_manual_input_takes_over() {
        let mut camera = OrbitCamera::default();
        camera.cinematic_glide_to_dir(Vec3::X);
        let yaw = camera.yaw;
        camera.tick(0.25);
        assert!(camera.cinematic);
        assert!(camera.yaw > yaw);
        assert!(camera.dist < PRESET_SURFACE);
        camera.orbit(1.0, 0.0);
        assert!(!camera.cinematic);
    }

    #[test]
    fn globe_toggle_glides_and_manual_zoom_cancels() {
        let mut camera = OrbitCamera::default();
        camera.zoom(50.0);
        let surface_dist = camera.dist;

        camera.toggle_globe_view();
        camera.tick(1.0 / 60.0);
        assert!(camera.dist > surface_dist && camera.dist < PRESET_GLOBE);
        for _ in 0..120 { camera.tick(1.0 / 60.0); }
        assert_eq!(camera.dist, PRESET_GLOBE);
        assert_eq!(camera.target_dist, None);

        camera.toggle_globe_view();
        camera.tick(1.0 / 60.0);
        assert!(camera.dist < PRESET_GLOBE && camera.dist > surface_dist);
        for _ in 0..120 { camera.tick(1.0 / 60.0); }
        assert_eq!(camera.dist, surface_dist);

        camera.toggle_globe_view();
        camera.zoom(100.0);
        let manual_dist = camera.dist;
        assert_eq!(camera.target_dist, None);
        camera.tick(1.0 / 60.0);
        assert_eq!(camera.dist, manual_dist);
    }

    #[test]
    fn auto_orbit_rotates_smoothly_and_yields_to_manual_control() {
        let mut camera = OrbitCamera { cinematic: true, ..OrbitCamera::default() };
        camera.toggle_auto_orbit();
        assert!(camera.auto_orbit);
        assert!(!camera.cinematic);

        let yaw = camera.yaw;
        let dist = camera.dist;
        let pitch = camera.pitch;
        camera.tick(0.5);
        assert!((camera.yaw - (yaw + 0.07)).abs() < 1e-5);
        assert_eq!(camera.dist, dist);
        assert_eq!(camera.pitch, pitch);

        camera.zoom(50.0);
        let zoomed_dist = camera.dist;
        camera.tick(0.5);
        assert!(camera.auto_orbit);
        assert_eq!(camera.dist, zoomed_dist);

        camera.orbit(1.0, 0.0);
        assert!(!camera.auto_orbit);
        camera.toggle_auto_orbit();
        camera.pan(0.0, 0.0, 1.0 / 60.0);
        assert!(!camera.auto_orbit);
    }

    #[test]
    fn projection_matches_screen_picking_coordinates() {
        let camera = OrbitCamera::default();
        let point = camera.look_target();
        let screen = camera.project(point, 16.0 / 9.0, [1600, 900]).unwrap();
        assert!((screen - glam::Vec2::new(800.0, 450.0)).length() < 1e-3);
    }

    #[test]
    fn frustum_culls_planet_far_side_and_spheres_behind_camera() {
        let camera = OrbitCamera::default();
        let frustum = camera.frustum(16.0 / 9.0);
        assert!(frustum.intersects_sphere(camera.look_target(), 1.0));
        assert!(!frustum.intersects_sphere(-camera.focus_dir * PLANET_R, 1.0));

        let backward = (camera.eye() - camera.look_target()).normalize();
        assert!(!frustum.intersects_sphere(camera.eye() + backward * 10.0, 1.0));
        assert!(frustum.intersects_sphere(camera.eye() + backward * 10.0, 20.0));
    }

    #[test]
    fn surface_chunk_bounds_cull_opposite_side_and_keep_target() {
        let camera = OrbitCamera::default();
        let frustum = camera.frustum(16.0 / 9.0);
        assert!(frustum.intersects_sphere(camera.look_target(), 4.0));
        assert!(!frustum.intersects_sphere(-camera.look_target(), 4.0));
    }
}
