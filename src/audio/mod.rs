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
            Self::Block => sweep(0.09, 130.0, 100.0, 0.2),
            Self::Dig => sweep(0.16, 75.0, 55.0, 0.2),
            Self::Build | Self::Bash => sweep(0.12, 180.0, 260.0, 0.2),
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
