//! What `Config` does before the listener or the worker starts: probe the host, probe the engine executable, acquire
//! and verify the model assets, and append the MTP and native-model arguments to the engine command line. Also the
//! lighter preparation of a switch target while the previous runtime still holds the GPU.

use super::Config;

impl Config {
    /// Complete acquisition/preparation before the listener or worker starts.
    pub async fn provision(&mut self) -> Result<(), Box<dyn std::error::Error>> {
        self.probe_host().await?;
        self.prepare_assets().await
    }

    /// Prepare a switch target while the previous runtime still owns GPU memory.
    /// Serving must subsequently perform full host admission; never mark it checked here.
    pub async fn prepare_for_switch(&mut self) -> Result<(), Box<dyn std::error::Error>> {
        if let Some(requirement) = self.gpu_requirement {
            crate::doctor::check(requirement).await?;
        }
        self.prepare_assets().await
    }

    pub(in super::super) async fn prepare_assets(
        &mut self,
    ) -> Result<(), Box<dyn std::error::Error>> {
        self.probe_engine().await?;
        // Parse all manifests before any acquisition, including the source model.
        if let Some(native) = &self.native_model {
            crate::model::Manifest::load(&native.manifest).await?;
        }
        crate::asset_bundle::provision(&self.assets).await?;
        self.append_mtp_args().await?;
        self.append_native_args().await
    }

    async fn probe_engine(&self) -> Result<(), Box<dyn std::error::Error>> {
        if self.engine_probe {
            let worker = self
                .worker
                .as_ref()
                .ok_or("engine_probe requires an engine executable")?;
            crate::engine_probe::check(&worker.executable).await?;
        }
        Ok(())
    }

    /// `--mtp <dir>` for the pinned MTP pack, once it has been checked.
    async fn append_mtp_args(&mut self) -> Result<(), Box<dyn std::error::Error>> {
        if let Some(mtp) = self.mtp_pack.clone() {
            let checked = mtp.clone();
            tokio::task::spawn_blocking(move || crate::mtp_pack::check(&checked)).await??;
            self.worker
                .as_mut()
                .ok_or("mtp_pack requires worker")?
                .args
                .extend([
                    "--mtp".to_owned(),
                    mtp.to_str().ok_or("MTP path must be UTF-8")?.to_owned(),
                ]);
        }
        Ok(())
    }

    /// `--pack <dir> --native <source>` for the native model, once its source is ensured.
    async fn append_native_args(&mut self) -> Result<(), Box<dyn std::error::Error>> {
        if let Some(native) = &self.native_model {
            let primary = native.ensure().await?;
            let output = native.output.to_str().ok_or("pack path must be UTF-8")?;
            let source = primary.to_str().ok_or("source path must be UTF-8")?;
            self.worker
                .as_mut()
                .ok_or("native_model requires worker")?
                .args
                .extend([
                    "--pack".to_owned(),
                    output.to_owned(),
                    "--native".to_owned(),
                    source.to_owned(),
                ]);
        }
        Ok(())
    }
    /// Point-in-time driver policy check; never creates a CUDA context.
    pub async fn probe_host(&mut self) -> Result<(), Box<dyn std::error::Error>> {
        if let Some(requirement) = self.gpu_requirement
            && !self.host_checked
        {
            crate::doctor::check(requirement).await?;
            if let Some(policy) = self.cuda_memory {
                let selected = policy.select().await?;
                crate::elog!(
                    "cuda_memory: selected {} for declared {} + {} MiB; allocation is not reserved",
                    selected.uuid,
                    policy.required_mib,
                    policy.reserve_mib
                );
                self.worker
                    .as_mut()
                    .ok_or("cuda_memory requires worker")?
                    .cuda_memory = Some(selected);
            }
            self.host_checked = true;
        }
        Ok(())
    }
}
