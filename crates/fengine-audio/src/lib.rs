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
        self.master_volume = linear.clamp(0.0, 1.0);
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

impl Default for AudioEngine {
    fn default() -> Self {
        Self::new()
    }
}
