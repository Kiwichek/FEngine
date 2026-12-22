use kira::{AudioManager, AudioManagerSettings, DefaultBackend, Decibels, Tween};
use thiserror::Error;

#[derive(Debug, Error)]
pub enum AudioError {
    #[error("failed to initialize kira audio backend: {0}")]
    Init(String),
}

/// Wrapper around `kira::AudioManager`.
pub struct AudioEngine {
    manager: Option<AudioManager<DefaultBackend>>,
    pub master_volume: f32,
}

impl AudioEngine {
    /// Initializes the audio device. Falls back to a silent stub if no audio device is present.
    pub fn new() -> Self {
        match AudioManager::<DefaultBackend>::new(AudioManagerSettings::default()) {
            Ok(manager) => {
                log::info!("AudioEngine initialized (kira)");
                Self {
                    manager: Some(manager),
                    master_volume: 1.0,
                }
            }
            Err(err) => {
                log::warn!("AudioEngine disabled (no audio device or init failed): {err}");
                Self {
                    manager: None,
                    master_volume: 1.0,
                }
            }
        }
    }

    pub fn is_active(&self) -> bool {
        self.manager.is_some()
    }

    pub fn set_master_volume(&mut self, linear: f32) {
        // `f32::clamp` preserves NaN, which would pass a NaN decibel value to
        // Kira's mixer and poison downstream audio calculations.
        self.master_volume = if linear.is_nan() {
            0.0
        } else {
            linear.clamp(0.0, 1.0)
        };
        if let Some(mgr) = self.manager.as_mut() {
            let db = if self.master_volume <= 0.0001 {
                Decibels::SILENCE
            } else {
                Decibels(20.0 * self.master_volume.log10())
            };
            mgr.main_track().set_volume(db, Tween::default());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::AudioEngine;

    #[test]
    fn master_volume_is_always_finite_and_bounded() {
        let mut engine = AudioEngine {
            manager: None,
            master_volume: 1.0,
        };

        for (input, expected) in [
            (f32::NAN, 0.0),
            (f32::NEG_INFINITY, 0.0),
            (-1.0, 0.0),
            (0.5, 0.5),
            (1.0, 1.0),
            (f32::INFINITY, 1.0),
        ] {
            engine.set_master_volume(input);
            assert_eq!(engine.master_volume, expected);
            assert!(engine.master_volume.is_finite());
        }
    }
}

impl Default for AudioEngine {
    fn default() -> Self {
        Self::new()
    }
}
