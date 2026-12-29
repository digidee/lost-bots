//! Small procedural CPAL voice bank; no samples or external audio files.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};

const SAMPLE_RATE: f32 = 48_000.0;
const TAU: f32 = std::f32::consts::TAU;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Sfx {
    Deploy,
    Skill,
    Block,
    Climb,
    Float,
    Dig,
    Build,
    Bash,
    Scanner,
    Rescue,
    BotLost,
    Win,
    Loss,
    Teleport,
    GateOpen,
    BombDetonate,
    AutoToggle,
    Shutter,
    BridgeBuild,
    RockDebris,
    FragileCollapse,
    TeslaZap,
    CrusherSlam,
    GeyserWhoosh,
    /// M150: sharp downward plasma frequency-sweep pew for turret fire.
    LaserFire,
    /// M150: crisp high-voltage snap over a low thunder roll for lightning.
    LightningCrack,
    /// M150: deep sub-bass boom with a filtered debris tail for impacts.
    MeteorImpact,
    /// M150: bright upward harmonic chirp for magnetic jump pads.
    JumpBounce,
    /// M150: short electric hum pulse for arc fence activation.
    ArcBuzz,
}

struct Voice {
    samples: Vec<f32>,
    cursor: usize,
}

pub struct Audio {
    _stream: Option<cpal::Stream>,
    voices: Arc<Mutex<Vec<Voice>>>,
    muted: Arc<AtomicBool>,
}

fn envelope(t: f32) -> f32 {
    if t <= 0.0 || t >= 1.0 {
        return 0.0;
    }
    let attack = (t / 0.04).min(1.0);
    let release = ((1.0 - t) / 0.30).min(1.0);
    attack * attack * (3.0 - 2.0 * attack) * release * release * (3.0 - 2.0 * release)
}

fn sweep(duration: f32, start: f32, end: f32, amplitude: f32) -> Vec<f32> {
    let count = (duration * SAMPLE_RATE).round() as usize;
    let mut phase = 0.0;
    (0..count)
        .map(|index| {
            let t = index as f32 / (count - 1) as f32;
            let frequency = start + (end - start) * t;
            phase += frequency * TAU / SAMPLE_RATE;
            (phase.sin() * amplitude * envelope(t)).clamp(-1.0, 1.0)
        })
        .collect()
}

fn teleport() -> Vec<f32> {
    let count = (0.48 * SAMPLE_RATE) as usize;
    let mut phase = 0.0;
    (0..count)
        .map(|index| {
            let t = index as f32 / (count - 1) as f32;
            let frequency = 320.0 + 960.0 * t;
            phase += frequency * TAU / SAMPLE_RATE;
            let fm = (phase * 2.01).sin() * 1.4;
            let carrier = (phase + fm).sin();
            let shimmer = (phase * 1.5 + t * 31.0).sin() * 0.22;
            ((carrier + shimmer) * 0.24 * envelope(t)).clamp(-1.0, 1.0)
        })
        .collect()
}

fn gate_open() -> Vec<f32> {
    let count = (0.42 * SAMPLE_RATE) as usize;
    let mut phase = 0.0;
    (0..count)
        .map(|index| {
            let t = index as f32 / (count - 1) as f32;
            let frequency = if t < 0.5 { 523.0 } else { 784.0 };
            phase += frequency * TAU / SAMPLE_RATE;
            let note_t = if t < 0.5 { t * 2.0 } else { (t - 0.5) * 2.0 };
            let note_envelope = (std::f32::consts::PI * note_t).sin().powi(2);
            (phase.sin() * 0.26 * envelope(t) * note_envelope).clamp(-1.0, 1.0)
        })
        .collect()
}

fn bomb_detonate() -> Vec<f32> {
    let count = (0.55 * SAMPLE_RATE) as usize;
    let mut phase = 0.0;
    let mut noise_state = 0x6d2b_79f5_u32;
    let mut filtered_noise = 0.0;
    (0..count)
        .map(|index| {
            let t = index as f32 / (count - 1) as f32;
            let frequency = 140.0 - 102.0 * t;
            phase += frequency * TAU / SAMPLE_RATE;
            noise_state = noise_state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            let white_noise = (noise_state >> 8) as f32 / 16_777_216.0 - 1.0;
            filtered_noise += (white_noise - filtered_noise) * 0.22;
            let transient = filtered_noise * (-12.0 * t).exp() * 0.65;
            ((phase.sin() * 0.72 + transient) * envelope(t)).clamp(-1.0, 1.0)
        })
        .collect()
}

fn build() -> Vec<f32> {
    let count = (0.140 * SAMPLE_RATE).round() as usize;
    let mut arc_phase = 0.0;
    let mut ping_phase = 0.0;
    let mut noise_state = 0xa511_e9b3_u32;
    (0..count)
        .map(|index| {
            let t = index as f32 / (count - 1) as f32;
            arc_phase += (1_450.0 + 650.0 * t) * TAU / SAMPLE_RATE;
            ping_phase += (880.0 + 1_120.0 * t) * TAU / SAMPLE_RATE;
            noise_state = noise_state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            let white_noise = (noise_state >> 8) as f32 / 16_777_216.0 - 1.0;
            let weld_arc = (arc_phase.sin() + 0.35 * (arc_phase * 2.01).sin()) * 0.12
                + white_noise * 0.08;
            let ping_t = ((t - 0.055) / 0.085).clamp(0.0, 1.0);
            let ping = if t < 0.055 {
                0.0
            } else {
                (ping_phase.sin() + 0.32 * (ping_phase * 2.0).sin())
                    * 0.24
                    * (std::f32::consts::PI * ping_t).sin().powi(2)
            };
            ((weld_arc + ping) * envelope(t)).clamp(-1.0, 1.0)
        })
        .collect()
}

fn bash() -> Vec<f32> {
    let count = (0.130 * SAMPLE_RATE).round() as usize;
    let mut phase = 0.0;
    let mut noise_state = 0x6c8e_9cf5_u32;
    let mut filtered_noise = 0.0;
    (0..count)
        .map(|index| {
            let t = index as f32 / (count - 1) as f32;
            phase += (108.0 - 60.0 * t) * TAU / SAMPLE_RATE;
            noise_state = noise_state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            let white_noise = (noise_state >> 8) as f32 / 16_777_216.0 - 1.0;
            filtered_noise += (white_noise - filtered_noise) * 0.35;
            let rock_transient = filtered_noise * (-14.0 * t).exp() * 0.75
                + white_noise * (-24.0 * t).exp() * 0.18;
            ((phase.sin() * 0.58 + rock_transient) * envelope(t)).clamp(-1.0, 1.0)
        })
        .collect()
}

fn block() -> Vec<f32> {
    let count = (0.160 * SAMPLE_RATE).round() as usize;
    let mut fundamental = 0.0;
    let mut harmonic = 0.0;
    (0..count)
        .map(|index| {
            let t = index as f32 / (count - 1) as f32;
            fundamental += (190.0 + 70.0 * t) * TAU / SAMPLE_RATE;
            harmonic += (380.0 + 140.0 * t) * TAU / SAMPLE_RATE;
            let resonance = 0.82 + 0.18 * (t * TAU * 3.0).sin();
            let shield = (fundamental.sin()
                + 0.55 * harmonic.sin()
                + 0.25 * (fundamental * 0.5).sin())
                * 0.32
                * resonance;
            (shield * envelope(t)).clamp(-1.0, 1.0)
        })
        .collect()
}

fn climb() -> Vec<f32> {
    let count = (0.110 * SAMPLE_RATE).round() as usize;
    let mut noise_state = 0x27d4_eb2f_u32;
    (0..count)
        .map(|index| {
            let t = index as f32 / SAMPLE_RATE;
            noise_state = noise_state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            let white_noise = (noise_state >> 8) as f32 / 16_777_216.0 - 1.0;
            let clack = |start: f32, frequency: f32| {
                let local = (t - start) / 0.022;
                if !(0.0..1.0).contains(&local) {
                    return 0.0;
                }
                let attack = (local / 0.06).min(1.0);
                let decay = (-24.0 * local).exp();
                (white_noise * 0.45 + (frequency * (t - start) * TAU).sin() * 0.55)
                    * attack
                    * decay
            };
            ((clack(0.0, 2_200.0) + clack(0.043, 1_650.0)) * 0.72 * envelope(t / 0.110))
                .clamp(-1.0, 1.0)
        })
        .collect()
}

fn float() -> Vec<f32> {
    let count = (0.170 * SAMPLE_RATE).round() as usize;
    let mut rotor = 0.0;
    let mut shimmer = 0.0;
    let mut noise_state = 0x9e37_79b9_u32;
    let mut air = 0.0;
    (0..count)
        .map(|index| {
            let t = index as f32 / (count - 1) as f32;
            rotor += (280.0 + 620.0 * t) * TAU / SAMPLE_RATE;
            shimmer += (420.0 + 930.0 * t) * TAU / SAMPLE_RATE;
            noise_state = noise_state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            let white_noise = (noise_state >> 8) as f32 / 16_777_216.0 - 1.0;
            air += (white_noise - air) * 0.18;
            let tremolo = 0.75 + 0.25 * (t * TAU * 18.0).sin();
            let gyro = (rotor.sin() * 0.22 + shimmer.sin() * 0.12 + air * 0.28) * tremolo;
            (gyro * envelope(t)).clamp(-1.0, 1.0)
        })
        .collect()
}

fn shutter() -> Vec<f32> {
    let count = (0.055 * SAMPLE_RATE).round() as usize;
    let mut noise_state = 0x9e37_79b9_u32;
    (0..count)
        .map(|index| {
            let t = index as f32 / SAMPLE_RATE;
            noise_state = noise_state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            let noise = (noise_state >> 8) as f32 / 16_777_216.0 - 1.0;
            let click = |start: f32, frequency: f32| {
                let local = (t - start) / 0.018;
                if !(0.0..1.0).contains(&local) {
                    return 0.0;
                }
                let attack = (local / 0.08).min(1.0);
                let decay = (-22.0 * local).exp();
                (noise * 0.55 + (frequency * (t - start) * TAU).sin() * 0.45) * attack * decay
            };
            ((click(0.0, 1_800.0) + click(0.022, 1_250.0)) * 0.65).clamp(-1.0, 1.0)
        })
        .collect()
}

/// M138: rising crystalline hydraulic lock chord for Bridge voxel builds.
fn bridge_build() -> Vec<f32> {
    let count = (0.42 * SAMPLE_RATE).round() as usize;
    let mut root_phase = 0.0;
    let mut fifth_phase = 0.0;
    let mut bell_phase = 0.0;
    let mut lock_phase = 0.0;
    (0..count)
        .map(|index| {
            let t = index as f32 / (count - 1) as f32;
            root_phase += (233.0 + 320.0 * t) * TAU / SAMPLE_RATE;
            fifth_phase += root_phase * 1.4983;
            bell_phase += root_phase * 2.006;
            lock_phase += (98.0 - 34.0 * t) * TAU / SAMPLE_RATE;
            let chord = root_phase.sin() * 0.26 + fifth_phase.sin() * 0.15;
            let bell = (bell_phase + bell_phase.sin() * 0.30).sin() * 0.09 * (1.0 - t);
            let lock_t = ((t - 0.72) / 0.28).clamp(0.0, 1.0);
            let lock = if t < 0.72 { 0.0 } else { lock_phase.sin() * (1.0 - lock_t).powi(2) * 0.30 };
            ((chord + bell + lock) * envelope(t)).clamp(-1.0, 1.0)
        })
        .collect()
}

/// M138: crisp filtered rock-shatter crunch burst over a low hydraulic thump.
fn rock_debris() -> Vec<f32> {
    let count = (0.30 * SAMPLE_RATE).round() as usize;
    let mut noise_state = 0x3f6a_c1d2_u32;
    let mut crunch_lp = 0.0;
    let mut thump_phase = 0.0;
    (0..count)
        .map(|index| {
            let t = index as f32 / (count - 1) as f32;
            noise_state = noise_state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            let white_noise = (noise_state >> 8) as f32 / 16_777_216.0 - 1.0;
            crunch_lp += (white_noise - crunch_lp) * 0.55;
            let crunch = (white_noise - crunch_lp) * (-16.0 * t).exp() * 0.62;
            thump_phase += (88.0 - 42.0 * t) * TAU / SAMPLE_RATE;
            let thump = thump_phase.sin() * (-7.0 * t).exp() * 0.30;
            ((crunch + thump) * envelope(t)).clamp(-1.0, 1.0)
        })
        .collect()
}

/// M138: rapid descending crackle train over a tumbling splash noise bed.
fn fragile_collapse() -> Vec<f32> {
    let count = (0.45 * SAMPLE_RATE).round() as usize;
    let mut noise_state = 0x71c4_e0a9_u32;
    let mut tumble_lp = 0.0;
    (0..count)
        .map(|index| {
            let t = index as f32 / (count - 1) as f32;
            noise_state = noise_state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            let white_noise = (noise_state >> 8) as f32 / 16_777_216.0 - 1.0;
            let mut crackle = 0.0;
            for click in 0..5 {
                let start = click as f32 * 0.055;
                let local = (t - start) / 0.028;
                if (0.0..1.0).contains(&local) {
                    crackle += white_noise * (-26.0 * local).exp() * 0.24
                        + (1_750.0 - click as f32 * 260.0) * ((t - start) * TAU).sin()
                            * (-30.0 * local).exp() * 0.13;
                }
            }
            tumble_lp += (white_noise - tumble_lp) * 0.10;
            let tumble = tumble_lp * (t * 2.2).clamp(0.0, 1.0) * (-3.0 * t).exp() * 0.40;
            ((crackle + tumble) * envelope(t)).clamp(-1.0, 1.0)
        })
        .collect()
}

/// M138: high-voltage square/sawtooth crackle sweep with jittering buzz.
fn tesla_zap() -> Vec<f32> {
    let count = (0.28 * SAMPLE_RATE).round() as usize;
    let mut phase = 0.0;
    let mut noise_state = 0x5b2e_d7f1_u32;
    (0..count)
        .map(|index| {
            let t = index as f32 / (count - 1) as f32;
            phase += (320.0 + 2_280.0 * t * t) * TAU / SAMPLE_RATE;
            let square = phase.sin().signum() * 0.30;
            let saw = (2.0 * (phase / TAU).fract() - 1.0) * 0.20;
            noise_state = noise_state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            let white_noise = (noise_state >> 8) as f32 / 16_777_216.0 - 1.0;
            let crackle = white_noise * (-9.0 * t).exp() * 0.16;
            let buzz = 0.72 + 0.28 * (t * TAU * 42.0).sin();
            (((square + saw) * buzz + crackle) * envelope(t)).clamp(-1.0, 1.0)
        })
        .collect()
}

/// M138: heavy sub-bass hydraulic impact with fast metallic ring-off.
fn crusher_slam() -> Vec<f32> {
    let count = (0.50 * SAMPLE_RATE).round() as usize;
    let mut sub_phase = 0.0;
    let mut ring_a_phase = 0.0;
    let mut ring_b_phase = 0.0;
    let mut noise_state = 0x2a91_f4c8_u32;
    (0..count)
        .map(|index| {
            let t = index as f32 / (count - 1) as f32;
            sub_phase += (62.0 - 28.0 * t) * TAU / SAMPLE_RATE;
            ring_a_phase += 232.0 * TAU / SAMPLE_RATE;
            ring_b_phase += 349.0 * TAU / SAMPLE_RATE;
            noise_state = noise_state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            let white_noise = (noise_state >> 8) as f32 / 16_777_216.0 - 1.0;
            let hiss = white_noise * (-30.0 * t).exp() * 0.14;
            let sub = sub_phase.sin() * (-4.5 * t).exp() * 0.55;
            let ring = (ring_a_phase.sin() + 0.6 * ring_b_phase.sin()) * (-14.0 * t).exp() * 0.13;
            ((sub + ring + hiss) * envelope(t)).clamp(-1.0, 1.0)
        })
        .collect()
}

/// M138: airy bandpass updraft sweep with a rising tremolo-whistle core.
fn geyser_whoosh() -> Vec<f32> {
    let count = (0.55 * SAMPLE_RATE).round() as usize;
    let mut noise_state = 0x8d5c_a2e6_u32;
    let mut lp_fast = 0.0;
    let mut lp_slow = 0.0;
    let mut sweep_phase = 0.0;
    (0..count)
        .map(|index| {
            let t = index as f32 / (count - 1) as f32;
            noise_state = noise_state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            let white_noise = (noise_state >> 8) as f32 / 16_777_216.0 - 1.0;
            let coefficient = 0.10 + 0.42 * t;
            lp_fast += (white_noise - lp_fast) * coefficient;
            lp_slow += (white_noise - lp_slow) * 0.03;
            let band = (lp_fast - lp_slow) * 2.0;
            sweep_phase += (160.0 + 640.0 * t) * TAU / SAMPLE_RATE;
            let airy = (sweep_phase + sweep_phase.sin() * 0.12).sin() * 0.16;
            let swell = (std::f32::consts::PI * t).sin().powi(2);
            ((band * 0.34 + airy) * swell * envelope(t)).clamp(-1.0, 1.0)
        })
        .collect()
}

/// M150: punchier attack envelope for snappy plasma voices; still exactly
/// zero at both ends so the shared fade-clean test holds.
fn fast_envelope(t: f32) -> f32 {
    if t <= 0.0 || t >= 1.0 {
        return 0.0;
    }
    let attack = (t / 0.012).min(1.0);
    let release = ((1.0 - t) / 0.30).min(1.0);
    attack * attack * (3.0 - 2.0 * attack) * release * release * (3.0 - 2.0 * release)
}

/// M150: sharp downward plasma frequency sweep with an FM shimmer tail.
fn laser_fire() -> Vec<f32> {
    let count = (0.20 * SAMPLE_RATE).round() as usize;
    let mut phase = 0.0;
    (0..count)
        .map(|index| {
            let t = index as f32 / (count - 1) as f32;
            // Quadratic ease keeps the high pew bright, then dives fast.
            let frequency = 190.0 + 1_580.0 * (1.0 - t).powi(2);
            phase += frequency * TAU / SAMPLE_RATE;
            let fm = (phase * 2.52).sin() * 0.85;
            let carrier = (phase + fm).sin();
            let sub = (phase * 0.5).sin() * 0.30;
            ((carrier + sub) * 0.30 * fast_envelope(t)).clamp(-1.0, 1.0)
        })
        .collect()
}

/// M150: crisp high-voltage noise snap plus metallic crackle over a low
/// rolling thunder bed with a smooth sine-squared window.
fn lightning_crack() -> Vec<f32> {
    let count = (0.80 * SAMPLE_RATE).round() as usize;
    let mut snap_phase = 0.0;
    let mut thunder_phase = 0.0;
    let mut noise_state = 0x3d8f_a461_u32;
    let mut thunder_lp = 0.0;
    (0..count)
        .map(|index| {
            let t = index as f32 / (count - 1) as f32;
            snap_phase += 2_850.0 * TAU / SAMPLE_RATE;
            thunder_phase += (54.0 - 20.0 * t) * TAU / SAMPLE_RATE;
            noise_state = noise_state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            let white_noise = (noise_state >> 8) as f32 / 16_777_216.0 - 1.0;
            thunder_lp += (white_noise - thunder_lp) * 0.045;
            // Crisp snap: fast-attack noise transient in the first 6%.
            let snap = white_noise * (-38.0 * t).exp() * 0.52;
            let crackle = (snap_phase.sin() + 0.45 * (snap_phase * 2.03).sin()) * (-46.0 * t).exp() * 0.16;
            // Low thunder roll windowed to zero at both ends.
            let thunder_window = (std::f32::consts::PI * t).sin().powi(2);
            let thunder = (thunder_phase.sin() * 0.42 + thunder_lp * 1.1) * thunder_window * (-1.8 * t).exp() * 0.30;
            ((snap + crackle + thunder) * fast_envelope(t)).clamp(-1.0, 1.0)
        })
        .collect()
}

/// M150: deep sub-bass impact boom with a lowpass debris rumble tail.
fn meteor_impact() -> Vec<f32> {
    let count = (0.90 * SAMPLE_RATE).round() as usize;
    let mut sub_phase = 0.0;
    let mut rumble_phase = 0.0;
    let mut noise_state = 0x77b3_e91a_u32;
    let mut debris_lp = 0.0;
    (0..count)
        .map(|index| {
            let t = index as f32 / (count - 1) as f32;
            sub_phase += (74.0 - 40.0 * t) * TAU / SAMPLE_RATE;
            rumble_phase += (48.0 - 18.0 * t) * TAU / SAMPLE_RATE;
            noise_state = noise_state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            let white_noise = (noise_state >> 8) as f32 / 16_777_216.0 - 1.0;
            debris_lp += (white_noise - debris_lp) * 0.18;
            let sub = sub_phase.sin() * (-3.2 * t).exp() * 0.62;
            let rumble = rumble_phase.sin() * (-2.0 * t).exp() * 0.28;
            let debris = debris_lp * (-2.6 * t).exp() * 0.30;
            ((sub + rumble + debris) * envelope(t)).clamp(-1.0, 1.0)
        })
        .collect()
}

/// M150: bright exponential upward harmonic chirp with a plucky decay.
fn jump_bounce() -> Vec<f32> {
    let count = (0.18 * SAMPLE_RATE).round() as usize;
    let mut phase = 0.0;
    (0..count)
        .map(|index| {
            let t = index as f32 / (count - 1) as f32;
            let ratio: f32 = 1_450.0 / 340.0;
            let frequency = 340.0 * ratio.powf(t);
            phase += frequency * TAU / SAMPLE_RATE;
            let fundamental = phase.sin();
            let second = (phase * 2.0).sin() * 0.45;
            let third = (phase * 3.0).sin() * 0.22;
            let pluck = (-6.0 * t).exp();
            ((fundamental + second + third) * 0.24 * pluck * envelope(t)).clamp(-1.0, 1.0)
        })
        .collect()
}

/// M150: short electric hum pulse -- square/saw buzz with a 46 Hz tremolo.
fn arc_buzz() -> Vec<f32> {
    let count = (0.14 * SAMPLE_RATE).round() as usize;
    let mut phase = 0.0;
    let mut noise_state = 0x51c9_b07e_u32;
    (0..count)
        .map(|index| {
            let t = index as f32 / (count - 1) as f32;
            phase += 118.0 * TAU / SAMPLE_RATE;
            noise_state = noise_state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            let white_noise = (noise_state >> 8) as f32 / 16_777_216.0 - 1.0;
            let square = phase.sin().signum() * 0.34;
            let saw = (2.0 * (phase / TAU).fract() - 1.0) * 0.18;
            let hum = square + saw + white_noise * 0.10;
            let buzz = 0.65 + 0.35 * (t * TAU * 46.0).sin();
            (hum * buzz * 0.55 * envelope(t)).clamp(-1.0, 1.0)
        })
        .collect()
}

fn arpeggio(duration: f32, notes: &[f32], amplitude: f32) -> Vec<f32> {
    let count = (duration * SAMPLE_RATE).round() as usize;
    let mut phases = vec![0.0; notes.len()];
    (0..count)
        .map(|index| {
            let t = index as f32 / (count - 1) as f32;
            let sample = notes
                .iter()
                .zip(phases.iter_mut())
                .enumerate()
                .map(|(note_index, (frequency, phase))| {
                    let start = note_index as f32 / (notes.len() * 2) as f32;
                    let note_t = ((t - start) / (1.0 - start)).clamp(0.0, 1.0);
                    if t < start || note_t >= 1.0 {
                        return 0.0;
                    }
                    *phase += frequency * TAU / SAMPLE_RATE;
                    let note_envelope = (std::f32::consts::PI * note_t).sin().powi(2);
                    (*phase + (*phase * 2.0).sin() * 0.18).sin()
                        * amplitude
                        * note_envelope
                })
                .sum::<f32>();
            (sample * envelope(t)).clamp(-1.0, 1.0)
        })
        .collect()
}

fn bot_lost() -> Vec<f32> {
    let count = (0.18 * SAMPLE_RATE).round() as usize;
    let mut phase = 0.0;
    let mut noise_state = 0x92d6_8ca2_u32;
    let mut filtered_noise = 0.0;
    (0..count)
        .map(|index| {
            let t = index as f32 / (count - 1) as f32;
            let frequency = 130.0 - 85.0 * t;
            phase += frequency * TAU / SAMPLE_RATE;
            noise_state = noise_state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            let white_noise = (noise_state >> 8) as f32 / 16_777_216.0 - 1.0;
            filtered_noise += (white_noise - filtered_noise) * 0.08;
            ((phase.sin() * 0.42 + filtered_noise * 0.24) * envelope(t)).clamp(-1.0, 1.0)
        })
        .collect()
}

impl Sfx {
    fn synthesize(self) -> Vec<f32> {
        match self {
            Self::Deploy => sweep(0.35, 90.0, 330.0, 0.25),
            Self::Skill => sweep(0.12, 520.0, 700.0, 0.18),
            Self::Block => block(),
            Self::Climb => climb(),
            Self::Float => float(),
            Self::Dig => sweep(0.16, 75.0, 55.0, 0.2),
            Self::Build => build(),
            Self::Bash => bash(),
            Self::Scanner => sweep(0.5, 660.0, 1320.0, 0.18),
            Self::Rescue => arpeggio(0.16, &[880.0, 1_318.51], 0.24),
            Self::BotLost => bot_lost(),
            Self::Win => arpeggio(1.0, &[523.25, 659.25, 783.99, 1_174.66], 0.16),
            Self::Loss => sweep(0.8, 220.0, 60.0, 0.22),
            Self::Teleport => teleport(),
            Self::GateOpen => gate_open(),
            Self::BombDetonate => bomb_detonate(),
            Self::AutoToggle => sweep(0.060, 660.0, 880.0, 0.24),
            Self::Shutter => shutter(),
            Self::BridgeBuild => bridge_build(),
            Self::RockDebris => rock_debris(),
            Self::FragileCollapse => fragile_collapse(),
            Self::TeslaZap => tesla_zap(),
            Self::CrusherSlam => crusher_slam(),
            Self::GeyserWhoosh => geyser_whoosh(),
            Self::LaserFire => laser_fire(),
            Self::LightningCrack => lightning_crack(),
            Self::MeteorImpact => meteor_impact(),
            Self::JumpBounce => jump_bounce(),
            Self::ArcBuzz => arc_buzz(),
        }
    }
}

impl Audio {
    pub fn new() -> Option<Self> {
        let host = cpal::default_host();
        let device = host.default_output_device()?;
        let config = device.default_output_config().ok()?.into();
        let voices = Arc::new(Mutex::new(Vec::<Voice>::new()));
        let target = Arc::clone(&voices);
        let muted = Arc::new(AtomicBool::new(false));
        let muted_target = Arc::clone(&muted);
        let stream = device
            .build_output_stream(
                config,
                move |data: &mut [f32], _| {
                    if muted_target.load(Ordering::Relaxed) {
                        data.fill(0.0);
                        if let Ok(mut voices) = target.lock() {
                            voices.clear();
                        }
                        return;
                    }
                    let mut voices = match target.lock() {
                        Ok(voices) => voices,
                        Err(_) => return,
                    };
                    for sample in data {
                        let mut value = 0.0;
                        voices.retain_mut(|voice| {
                            if voice.cursor >= voice.samples.len() {
                                return false;
                            }
                            value += voice.samples[voice.cursor];
                            voice.cursor += 1;
                            true
                        });
                        *sample = value.clamp(-1.0, 1.0);
                    }
                },
                |error| eprintln!("[audio] {error}"),
                None,
            )
            .ok()?;
        stream.play().ok()?;
        Some(Self {
            _stream: Some(stream),
            voices,
            muted,
        })
    }

    #[cfg(test)]
    fn new_for_test() -> Self {
        Self {
            _stream: None,
            voices: Arc::new(Mutex::new(Vec::new())),
            muted: Arc::new(AtomicBool::new(false)),
        }
    }

    pub fn is_muted(&self) -> bool {
        self.muted.load(Ordering::Relaxed)
    }

    pub fn set_muted(&self, muted: bool) {
        self.muted.store(muted, Ordering::Relaxed);
        if muted
            && let Ok(mut voices) = self.voices.lock()
        {
            voices.clear();
        }
    }

    pub fn play(&self, sound: Sfx) {
        if self.is_muted() {
            return;
        }
        let Ok(mut voices) = self.voices.lock() else {
            return;
        };
        if voices.len() >= 16 {
            voices.remove(0);
        }
        voices.push(Voice {
            samples: sound.synthesize(),
            cursor: 0,
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_sfx_is_finite_bounded_and_fades_cleanly() {
        let all = [
            Sfx::Deploy,
            Sfx::Skill,
            Sfx::Block,
            Sfx::Climb,
            Sfx::Float,
            Sfx::Dig,
            Sfx::Build,
            Sfx::Bash,
            Sfx::Scanner,
            Sfx::Rescue,
            Sfx::BotLost,
            Sfx::Win,
            Sfx::Loss,
            Sfx::Teleport,
            Sfx::GateOpen,
            Sfx::BombDetonate,
            Sfx::AutoToggle,
            Sfx::Shutter,
            Sfx::BridgeBuild,
            Sfx::RockDebris,
            Sfx::FragileCollapse,
            Sfx::TeslaZap,
            Sfx::CrusherSlam,
            Sfx::GeyserWhoosh,
            Sfx::LaserFire,
            Sfx::LightningCrack,
            Sfx::MeteorImpact,
            Sfx::JumpBounce,
            Sfx::ArcBuzz,
        ];
        for sound in all {
            let samples = sound.synthesize();
            assert!(!samples.is_empty(), "{sound:?}");
            assert!(
                samples
                    .iter()
                    .all(|sample| sample.is_finite() && (-1.0..=1.0).contains(sample)),
                "{sound:?}"
            );
            assert_eq!(samples.first(), Some(&0.0), "{sound:?} attack");
            assert_eq!(samples.last(), Some(&0.0), "{sound:?} release");
        }
    }

    #[test]
    fn skill_signatures_are_pairwise_distinct() {
        let skills = [
            Sfx::Build,
            Sfx::Bash,
            Sfx::Block,
            Sfx::Climb,
            Sfx::Float,
        ];
        for (index, sound) in skills.iter().enumerate() {
            let samples = sound.synthesize();
            for other in &skills[index + 1..] {
                assert_ne!(samples, other.synthesize(), "{sound:?} and {other:?}");
            }
        }
    }

    #[test]
    fn m138_engineering_sfx_have_audible_energy_and_unique_signatures() {
        let m138 = [
            Sfx::BridgeBuild,
            Sfx::RockDebris,
            Sfx::FragileCollapse,
            Sfx::TeslaZap,
            Sfx::CrusherSlam,
            Sfx::GeyserWhoosh,
        ];
        for (index, sound) in m138.iter().enumerate() {
            let samples = sound.synthesize();
            let peak = samples.iter().fold(0.0_f32, |peak, sample| peak.max(sample.abs()));
            assert!(peak > 0.05, "{sound:?} peak {peak}");
            for other in &m138[index + 1..] {
                assert_ne!(samples, other.synthesize(), "{sound:?} and {other:?}");
            }
        }
    }

    #[test]
    fn m150_dynamic_sfx_voices_synthesize_bounded_non_silent_pcm() {
        let m150 = [
            Sfx::LaserFire,
            Sfx::LightningCrack,
            Sfx::MeteorImpact,
            Sfx::JumpBounce,
            Sfx::ArcBuzz,
        ];
        for sound in m150 {
            let samples = sound.synthesize();
            assert!(!samples.is_empty(), "{sound:?} produced no PCM");
            assert!(
                samples
                    .iter()
                    .all(|sample| sample.is_finite() && (-1.0..=1.0).contains(sample)),
                "{sound:?} PCM escaped [-1.0, 1.0] or went non-finite"
            );
            assert!(
                samples.iter().any(|sample| *sample != 0.0),
                "{sound:?} is completely silent"
            );
            let peak = samples.iter().fold(0.0_f32, |peak, sample| peak.max(sample.abs()));
            assert!(peak > 0.05, "{sound:?} peak {peak} too quiet to be audible");
            // Distinct signatures: no two M150 voices are byte-identical.
            for other in m150.iter().filter(|other| **other != sound) {
                assert_ne!(samples, other.synthesize(), "{sound:?} and {other:?} collide");
            }
        }
    }

    #[test]
    fn mute_toggles_and_gates_voices_without_an_audio_device() {
        let audio = Audio::new_for_test();
        assert!(!audio.is_muted());
        audio.play(Sfx::Deploy);
        assert_eq!(audio.voices.lock().unwrap().len(), 1);

        audio.set_muted(true);
        assert!(audio.is_muted());
        assert!(audio.voices.lock().unwrap().is_empty());
        audio.play(Sfx::Win);
        assert!(audio.voices.lock().unwrap().is_empty());

        audio.set_muted(false);
        assert!(!audio.is_muted());
        audio.play(Sfx::AutoToggle);
        assert_eq!(audio.voices.lock().unwrap().len(), 1);
    }

    #[test]
    fn rescue_voice_cap_drops_the_oldest_of_thirty_two_chimes() {
        let audio = Audio::new_for_test();
        for _ in 0..32 {
            audio.play(Sfx::Rescue);
        }
        let voices = audio.voices.lock().unwrap();
        assert_eq!(voices.len(), 16);
        assert!(voices.iter().all(|voice| voice.cursor == 0));
    }

    #[test]
    fn auto_toggle_is_a_sixty_millisecond_chirp() {
        assert_eq!(Sfx::AutoToggle.synthesize().len(), 2_880);
    }
}
