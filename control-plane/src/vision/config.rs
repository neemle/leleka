//! The encoder's start arguments and environment from `VisionConfig` and their validation, with the small types around
//! the client: the text of `VisionError`, `Keep`, and the removal of a temporary embeddings file when it is dropped.

use super::{Arc, Keep, TempFile, VisionConfig, VisionError};

impl VisionConfig {
    /// `Vision.__init__`'s arguments.
    pub fn args(&self) -> Vec<String> {
        let mut args = vec![
            "--mmproj".to_owned(),
            self.mmproj.to_string_lossy().into_owned(),
            "--model".to_owned(),
            self.model.to_string_lossy().into_owned(),
        ];
        if self.gpu {
            args.push("--gpu".into());
        }
        if let Some(threads) = self.threads.filter(|t| *t > 0) {
            args.extend(["--threads".to_owned(), threads.to_string()]);
        }
        if let Some(max) = self.max_tokens.filter(|t| *t > 0) {
            args.extend(["--max-tokens".to_owned(), max.to_string()]);
        }
        args
    }

    /// `vision_env`: the environment overrides of the encoder process.
    pub fn env(&self) -> Vec<(&'static str, String)> {
        match self.cuda_device {
            Some(device) => vec![
                ("CUDA_DEVICE_ORDER", "PCI_BUS_ID".to_owned()),
                ("CUDA_VISIBLE_DEVICES", device.to_string()),
            ],
            None => Vec::new(),
        }
    }

    pub fn validate(&self) -> Result<(), String> {
        for (name, path) in [
            ("exe", &self.exe),
            ("mmproj", &self.mmproj),
            ("model", &self.model),
        ] {
            if path.as_os_str().is_empty() {
                return Err(format!("vision.{name} must not be empty"));
            }
        }
        Ok(())
    }
}

impl std::fmt::Display for VisionError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Invalid(message) | Self::Failed(message) => f.write_str(message),
        }
    }
}

impl std::error::Error for VisionError {}

impl Keep {
    pub fn none() -> Self {
        Self(None)
    }
}

impl PartialEq for Keep {
    fn eq(&self, other: &Self) -> bool {
        match (&self.0, &other.0) {
            (None, None) => true,
            (Some(a), Some(b)) => Arc::ptr_eq(a, b),
            _ => false,
        }
    }
}

impl Drop for TempFile {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}
