//! Small procedural CPAL voice bank; no samples or external audio files.

use std::sync::{Arc, Mutex};

use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};

#[derive(Clone, Copy, Debug)]
pub enum Sound {
    Deploy,
    Skill,
    Block,
    Dig,
    Build,
    Bash,
    Scanner,
    Rescue,
    Hazard,
    Win,
    Loss,
}

struct Voice {
    phase: f32,
    age: f32,
    duration: f32,
    frequency: f32,
    sweep: f32,
    amplitude: f32,
}

pub struct Audio {
    _stream: cpal::Stream,
    voices: Arc<Mutex<Vec<Voice>>>,
}

impl Audio {
    pub fn new() -> Option<Self> {
        let host = cpal::default_host();
        let device = host.default_output_device()?;
        let config = device.default_output_config().ok()?.into();
        let voices = Arc::new(Mutex::new(Vec::<Voice>::new()));
        let target = Arc::clone(&voices);
        let stream = device.build_output_stream(
            config,
            move |data: &mut [f32], _| {
                let mut voices = match target.lock() { Ok(voices) => voices, Err(_) => return };
                for sample in data {
                    let mut value: f32 = 0.0;
                    voices.retain_mut(|voice| {
                        voice.age += 1.0 / 48000.0;
                        if voice.age >= voice.duration { return false; }
                        let t = voice.age / voice.duration;
                        let frequency = voice.frequency + voice.sweep * t;
                        voice.phase += frequency * std::f32::consts::TAU / 48000.0;
                        value += voice.phase.sin() * voice.amplitude * (1.0 - t) * (1.0 - t);
                        true
                    });
                    *sample = value.clamp(-0.8, 0.8);
                }
            },
            |error| eprintln!("[audio] {error}"),
            None,
        ).ok()?;
        stream.play().ok()?;
        Some(Self { _stream: stream, voices })
    }

    pub fn play(&self, sound: Sound) {
        let (frequency, sweep, duration, amplitude) = match sound {
            Sound::Deploy => (90.0, 240.0, 0.35, 0.25),
            Sound::Skill => (520.0, 180.0, 0.12, 0.18),
            Sound::Block => (130.0, -30.0, 0.09, 0.2),
            Sound::Dig => (75.0, -20.0, 0.16, 0.2),
            Sound::Build | Sound::Bash => (180.0, 80.0, 0.12, 0.2),
            Sound::Scanner => (660.0, 660.0, 0.5, 0.18),
            Sound::Rescue => (660.0, 880.0, 0.7, 0.22),
            Sound::Hazard => (110.0, -80.0, 0.25, 0.25),
            Sound::Win => (440.0, 880.0, 1.0, 0.25),
            Sound::Loss => (220.0, -160.0, 0.8, 0.22),
        };
        let Ok(mut voices) = self.voices.lock() else {
            return;
        };
        if voices.len() < 16 {
            voices.push(Voice { phase: 0.0, age: 0.0, duration, frequency, sweep, amplitude });
        }
    }
}
