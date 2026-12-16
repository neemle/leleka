//! Routed experts from weight files instead of the GGUF expert tensors, when the operator asks for it:
//! `LELEKA_EXPERT_WEIGHTS_DIR` names a directory with a `manifest.json`, `LELEKA_EXPERT_WEIGHTS_ARM` which of its
//! files to serve (`ref`, `tr1` or `tr1+tr2`). Unset, nothing here runs and the model serves its GGUF experts.
//! `LELEKA_EXPERT_WEIGHTS_FORM` picks what the bank holds: `q8` (the default) converts the files to Q8_0 in anonymous
//! memory, `trellis` serves the files as they are and the kernels decode them as they multiply (`tr1` only).
//! Layers the manifest does not cover keep their GGUF experts.

mod manifest;

#[cfg(test)]
mod tests;

use crate::settings::{EnvSource, Settings};
use leleka_model_format::qwen4exp::{
    ExpertStageCodec, ExpertStageFile, ExpertTensorFiles, LayerRole, Qwen4ExpArtifact, ServedExpertForm,
    TRELLIS_BLOCK_BYTES,
};
use manifest::{Manifest, ManifestFile};
use std::path::PathBuf;

const DIRECTORY: &str = "LELEKA_EXPERT_WEIGHTS_DIR";
const ARM: &str = "LELEKA_EXPERT_WEIGHTS_ARM";
const FORM: &str = "LELEKA_EXPERT_WEIGHTS_FORM";
const ROLES: [(&str, LayerRole); 3] =
    [("gate", LayerRole::FfnGateExperts), ("up", LayerRole::FfnUpExperts), ("down", LayerRole::FfnDownExperts)];

/// The files the operator asked to serve.
#[derive(Debug)]
pub(crate) struct ExpertWeightsRequest {
    directory: PathBuf,
    arm: ExpertArm,
    form: ServedExpertForm,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ExpertArm {
    Reference,
    Trellis,
    CorrectedTrellis,
    /// The trellis code chosen with each column weighted by its input's second moment.
    WeightedTrellis,
    CorrectedWeightedTrellis,
    /// The weighted code with each block's error carried into the columns encoded after it.
    CarriedTrellis,
}

impl ExpertArm {
    fn parse(value: &str) -> Option<Self> {
        match value {
            "ref" => Some(Self::Reference),
            "tr1" => Some(Self::Trellis),
            "tr1+tr2" => Some(Self::CorrectedTrellis),
            "tr1w" => Some(Self::WeightedTrellis),
            "tr1w+tr2w" => Some(Self::CorrectedWeightedTrellis),
            "tr1q" => Some(Self::CarriedTrellis),
            _ => None,
        }
    }

    /// The file suffixes whose weights add up to the served ones, with how each is coded.
    fn stages(self) -> &'static [(&'static str, ExpertStageCodec)] {
        match self {
            Self::Reference => &[("ref", ExpertStageCodec::Int8)],
            Self::Trellis => &[("tr1", ExpertStageCodec::Trellis)],
            Self::CorrectedTrellis => &[("tr1", ExpertStageCodec::Trellis), ("tr2", ExpertStageCodec::Trellis)],
            Self::WeightedTrellis => &[("tr1w", ExpertStageCodec::Trellis)],
            Self::CorrectedWeightedTrellis => {
                &[("tr1w", ExpertStageCodec::Trellis), ("tr2w", ExpertStageCodec::Trellis)]
            }
            Self::CarriedTrellis => &[("tr1q", ExpertStageCodec::Trellis)],
        }
    }
}

/// The expert bank of weight files as the memory plan sees it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct PlannedBank {
    pub(crate) bytes: u64,
    /// Built in anonymous memory, so a copy in RAM; else its files are mapped, like the GGUF bank.
    pub(crate) anonymous: bool,
}

fn gib(bytes: u64) -> f64 {
    bytes as f64 / f64::from(1u32 << 30)
}

/// The request in the operator's settings; `None` when no directory is named.
pub(crate) fn request(settings: &Settings) -> Result<Option<ExpertWeightsRequest>, String> {
    let Some(directory) = settings.env().get(DIRECTORY).filter(|value| !value.is_empty()) else {
        return Ok(None);
    };
    let value = settings.env().get(ARM).unwrap_or_default();
    let arm = ExpertArm::parse(&value)
        .ok_or_else(|| format!("{ARM} is `{value}`: expected ref, tr1, tr1+tr2, tr1w, tr1w+tr2w or tr1q"))?;
    let form = served_form(&settings.env().get(FORM).unwrap_or_default(), arm)?;
    Ok(Some(ExpertWeightsRequest { directory: PathBuf::from(directory), arm, form }))
}

/// The bank's form for the operator's word; the trellis form keeps one stage's codes, so it serves `tr1` alone.
fn served_form(value: &str, arm: ExpertArm) -> Result<ServedExpertForm, String> {
    match value {
        "" | "q8" => Ok(ServedExpertForm::Q8),
        "trellis" if arm == ExpertArm::Trellis => Ok(ServedExpertForm::Trellis),
        "trellis" => Err(format!("{FORM}=trellis serves the tr1 arm alone")),
        _ => Err(format!("{FORM} is `{value}`: expected q8 or trellis")),
    }
}

impl ExpertWeightsRequest {
    /// Verifies the files and binds the bank the artifact serves its routed experts from.
    pub(crate) fn attach(&self, artifact: &mut Qwen4ExpArtifact, trunk_layers: u32) -> Result<(), String> {
        let manifest = Manifest::read(&self.directory)?;
        let (tensors, used) = self.select(&manifest.files, trunk_layers)?;
        manifest::verify(&self.directory, &used)?;
        let report = artifact.attach_expert_weights(&tensors, self.form).map_err(|error| format!("{error:?}"))?;
        eprintln!(
            "leleka-serve: routed experts from weight files ({:?}, manifest model `{}`): {} tensors from files, \
             {} from the GGUF, {:.2} GiB served as {:?}, {:.2} GiB of it built in anonymous memory, \
             re-quantisation error {:.5}",
            self.arm,
            manifest.model,
            report.replaced,
            report.copied,
            gib(report.bytes),
            self.form,
            gib(report.anonymous_bytes),
            report.requantisation_error,
        );
        Ok(())
    }

    /// The bank these files make, for the memory plan made before any file is opened; `gguf_bank` is the
    /// routed-expert bank of the GGUF, whose uncovered share is part of it.
    pub(crate) fn planned_bank(&self, gguf_bank: u64, trunk_layers: u32) -> Result<PlannedBank, String> {
        let manifest = Manifest::read(&self.directory)?;
        let (tensors, used) = self.select(&manifest.files, trunk_layers)?;
        // A block of 256 weights is served as 8 Q8_0 blocks of 34 bytes, or as its own codes and scale.
        let block_bytes = match self.form {
            ServedExpertForm::Q8 => 8 * 34,
            ServedExpertForm::Trellis => TRELLIS_BLOCK_BYTES as u64,
        };
        let built: u64 = used
            .iter()
            .take(tensors.len() * self.arm.stages().len())
            .step_by(self.arm.stages().len())
            .map(|file| file.experts * file.rows * (file.cols / 256) * block_bytes)
            .sum();
        let slots = u64::from(trunk_layers) * 3;
        let copied = gguf_bank / slots.max(1) * slots.saturating_sub(tensors.len() as u64);
        Ok(PlannedBank { bytes: built + copied, anonymous: self.form == ServedExpertForm::Q8 })
    }

    /// The tensors the manifest covers for this arm and the files they are built from, tensor by tensor.
    fn select(
        &self,
        files: &[ManifestFile],
        trunk_layers: u32,
    ) -> Result<(Vec<ExpertTensorFiles>, Vec<ManifestFile>), String> {
        let mut tensors = Vec::new();
        let mut used = Vec::new();
        for layer in 0..u8::try_from(trunk_layers).map_err(|_| "too many layers".to_owned())? {
            for tensor in ROLES {
                let found = self.stages_of(files, layer, tensor)?;
                let Some(&(first, _)) = found.first() else { continue };
                tensors.push(self.tensor_files(layer, tensor.1, first, &found));
                used.extend(found.iter().map(|&(file, _)| file.clone()));
            }
        }
        if tensors.is_empty() {
            return Err("the manifest has no expert file of this arm".to_owned());
        }
        Ok((tensors, used))
    }

    /// The files of this arm for one tensor: every stage of one shape, or none.
    fn stages_of<'m>(
        &self,
        files: &'m [ManifestFile],
        layer: u8,
        (role_name, _): (&str, LayerRole),
    ) -> Result<Vec<(&'m ManifestFile, ExpertStageCodec)>, String> {
        let stages = self.arm.stages();
        let found: Vec<(&ManifestFile, ExpertStageCodec)> = stages
            .iter()
            .filter_map(|&(suffix, codec)| {
                let name = format!("blk.{layer}.ffn_{role_name}.{suffix}");
                files.iter().find(|file| file.name == name).map(|file| (file, codec))
            })
            .collect();
        let Some(&(first, _)) = found.first() else { return Ok(found) };
        let shape = (first.experts, first.rows, first.cols);
        if found.len() != stages.len() || found.iter().any(|(f, _)| (f.experts, f.rows, f.cols) != shape) {
            return Err(format!("blk.{layer}.ffn_{role_name}: the arm needs every stage, of one shape"));
        }
        Ok(found)
    }

    fn tensor_files(
        &self,
        layer: u8,
        role: LayerRole,
        shape: &ManifestFile,
        found: &[(&ManifestFile, ExpertStageCodec)],
    ) -> ExpertTensorFiles {
        let stage = |&(file, codec): &(&ManifestFile, ExpertStageCodec)| ExpertStageFile {
            path: self.directory.join(&file.name),
            codec,
        };
        let stages = found.iter().map(stage).collect();
        ExpertTensorFiles { layer, role, rows: shape.rows, columns: shape.cols, stages }
    }
}
