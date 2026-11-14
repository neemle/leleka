//! Reading buffers back to the host and writing words into them.

use super::{Buf, Gpu, GpuActivations, GpuError};

impl Gpu {
    pub(super) fn read_bytes(&self, buffer: &wgpu::Buffer, offset: usize, bytes: usize) -> Result<Vec<u8>, GpuError> {
        let read = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("readback"),
            size: bytes as u64,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut encoder = self.device.create_command_encoder(&Default::default());
        encoder.copy_buffer_to_buffer(buffer, offset as u64, &read, 0, bytes as u64);
        self.queue.submit([encoder.finish()]);
        let slice = read.slice(..);
        let (sender, receiver) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |r| {
            let _ = sender.send(r);
        });
        self.device
            .poll(wgpu::PollType::Wait)
            .map_err(|e| GpuError::Readback(e.to_string()))?;
        receiver
            .recv()
            .map_err(|e| GpuError::Readback(e.to_string()))?
            .map_err(|e| GpuError::Readback(e.to_string()))?;
        let data = slice.get_mapped_range().to_vec();
        read.unmap();
        Ok(data)
    }

    pub fn read_f32(&self, buf: &Buf) -> Result<Vec<f32>, GpuError> {
        Ok(bytemuck::cast_slice(&self.read_bytes(&buf.buffer, 0, buf.len.max(1) * 4)?)[..buf.len].to_vec())
    }

    /// `count` floats of `buf` starting at element `first`.
    pub fn read_f32_at(&self, buf: &Buf, first: usize, count: usize) -> Result<Vec<f32>, GpuError> {
        if first + count > buf.len || count == 0 {
            return Err(GpuError::Shape(format!(
                "reading {count} floats at {first} of {}",
                buf.len
            )));
        }
        Ok(bytemuck::cast_slice(&self.read_bytes(&buf.buffer, first * 4, count * 4)?).to_vec())
    }

    /// `count` words of `buf` starting at element `first`.
    pub fn read_u32_at(&self, buf: &Buf, first: usize, count: usize) -> Result<Vec<u32>, GpuError> {
        if first + count > buf.len || count == 0 {
            return Err(GpuError::Shape(format!(
                "reading {count} words at {first} of {}",
                buf.len
            )));
        }
        Ok(bytemuck::cast_slice(&self.read_bytes(&buf.buffer, first * 4, count * 4)?).to_vec())
    }

    /// Overwrite words of `buf` starting at element `first`.
    pub fn write_u32(&self, buf: &Buf, first: usize, data: &[u32]) -> Result<(), GpuError> {
        if first + data.len() > buf.len {
            return Err(GpuError::Shape(format!(
                "writing {} words at {first} of {}",
                data.len(),
                buf.len
            )));
        }
        if !data.is_empty() {
            self.queue
                .write_buffer(&buf.buffer, (first * 4) as u64, bytemuck::cast_slice(data));
        }
        Ok(())
    }

    pub fn read_u32(&self, buf: &Buf) -> Result<Vec<u32>, GpuError> {
        Ok(bytemuck::cast_slice(&self.read_bytes(&buf.buffer, 0, buf.len.max(1) * 4)?)[..buf.len].to_vec())
    }

    /// The int8 words and f32 block scales of device-resident activations.
    pub fn read_activations(&self, a: &GpuActivations) -> Result<(Vec<u32>, Vec<f32>), GpuError> {
        let quants = self.read_bytes(&a.quants, 0, a.m * a.blocks * 8 * 4)?;
        let scales = self.read_bytes(&a.scales, 0, a.m * a.blocks * 4)?;
        Ok((
            bytemuck::cast_slice(&quants).to_vec(),
            bytemuck::cast_slice(&scales).to_vec(),
        ))
    }
}
