#![forbid(unsafe_code)]

//! Shared `wgpu` Metal/hardware dispatch harness, `zerocopy` byte-slice casting, and ULP metrics
//! for SONA v5.0 `wgpu_hardware_parity` tests (`ADR-0030`,
//! `ref[train.pipeline.webgpu-scans-and-ozaki]`).

use sona_shaders::compiler::ShaderPaths;
use sona_shaders::manifest::KernelId;
use std::fs;
use std::sync::Mutex;
use std::time::{Duration, Instant};
use zerocopy::{FromBytes, IntoBytes};

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum ShaderVariant {
    Portable,
    Subgroups,
}

impl ShaderVariant {
    #[must_use]
    pub fn label(self) -> &'static str {
        match self {
            Self::Portable => "portable",
            Self::Subgroups => "subgroups",
        }
    }

    #[must_use]
    pub fn uses_subgroups(self) -> bool {
        matches!(self, Self::Subgroups)
    }
}

pub struct GpuContext {
    pub device: wgpu::Device,
    pub queue: wgpu::Queue,
    pub supports_subgroups: bool,
    paths: ShaderPaths,
    pipelines: Mutex<[Option<wgpu::ComputePipeline>; 14]>,
}

fn pipeline_slot(id: KernelId, variant: ShaderVariant) -> usize {
    let k = match id {
        KernelId::StripLmFwd256 => 0,
        KernelId::StripLmAdj256 => 1,
        KernelId::StripDsFwd256 => 2,
        KernelId::StripDsAdj256 => 3,
        KernelId::ReadoutDownsample256 => 4,
        KernelId::OzakiGramRhsI32 => 5,
        KernelId::InnerOptStep => 6,
    };
    k * 2 + usize::from(variant.uses_subgroups())
}

impl GpuContext {
    #[must_use]
    pub fn load_wgsl(&self, id: KernelId, variant: ShaderVariant) -> String {
        let p = self
            .paths
            .wgsl_file_path(id.entry_point(), variant.uses_subgroups());
        fs::read_to_string(&p)
            .unwrap_or_else(|e| panic!("failed to read WGSL '{}': {e}", p.display()))
    }

    pub fn pipeline(&self, id: KernelId, variant: ShaderVariant) -> wgpu::ComputePipeline {
        let slot = pipeline_slot(id, variant);
        let mut guard = self
            .pipelines
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(ref existing) = guard[slot] {
            return existing.clone();
        }
        let wgsl = self.load_wgsl(id, variant);
        let entry = id.entry_point();
        let module = self
            .device
            .create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some(entry),
                source: wgpu::ShaderSource::Wgsl(wgsl.into()),
            });
        let built = self
            .device
            .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(entry),
                layout: None,
                module: &module,
                entry_point: Some(entry),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                cache: None,
            });
        guard[slot] = Some(built.clone());
        built
    }

    #[must_use]
    pub fn variants(&self) -> Vec<ShaderVariant> {
        if self.supports_subgroups {
            vec![ShaderVariant::Portable, ShaderVariant::Subgroups]
        } else {
            vec![ShaderVariant::Portable]
        }
    }
}

#[must_use]
pub fn init_gpu_context() -> Option<GpuContext> {
    let instance = wgpu::Instance::default();
    let adapter =
        pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions::default()));
    let adapter = match adapter {
        Ok(a) => a,
        Err(err) => {
            if cfg!(target_os = "macos") {
                panic!("Apple Metal GPU adapter must be present on macOS: {err:?}");
            }
            return None;
        }
    };
    assert!(
        adapter.limits().max_compute_workgroup_storage_size >= 16_384,
        "adapter max_compute_workgroup_storage_size < 16384"
    );
    let supports_subgroups = adapter.features().contains(wgpu::Features::SUBGROUP);
    if cfg!(target_os = "macos") {
        assert!(
            supports_subgroups,
            "Apple Silicon Metal adapter must expose wgpu::Features::SUBGROUP"
        );
    }
    let required_features = if supports_subgroups {
        wgpu::Features::SUBGROUP
    } else {
        wgpu::Features::empty()
    };
    let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        label: Some("sona-shaders-parity"),
        required_features,
        ..wgpu::DeviceDescriptor::default()
    }))
    .expect("hardware wgpu device request must succeed");

    Some(GpuContext {
        device,
        queue,
        supports_subgroups,
        paths: ShaderPaths::workspace_default(),
        pipelines: Mutex::new(std::array::from_fn(|_| None)),
    })
}

pub fn dispatch_kernel(
    ctx: &GpuContext,
    id: KernelId,
    variant: ShaderVariant,
    workgroups: (u32, u32, u32),
    uniform_bytes: &[u8],
    buffers: &[(bool, &[u8])],
) -> (Vec<Vec<u8>>, Duration) {
    let entry = id.entry_point();
    let pipeline = ctx.pipeline(id, variant);

    let uniform_buf = ctx.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("uniforms"),
        size: uniform_bytes.len().max(32) as u64,
        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    ctx.queue.write_buffer(&uniform_buf, 0, uniform_bytes);

    let mut gpu_bufs = Vec::with_capacity(buffers.len());
    let mut rw_indices = Vec::new();
    for (idx, &(is_rw, data)) in buffers.iter().enumerate() {
        let size = (data.len().max(16) as u64 + 3) & !3;
        let mut usage = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST;
        if is_rw {
            usage |= wgpu::BufferUsages::COPY_SRC;
            rw_indices.push((idx, size));
        }
        let buf = ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("storage"),
            size,
            usage,
            mapped_at_creation: false,
        });
        if !data.is_empty() {
            ctx.queue.write_buffer(&buf, 0, data);
        }
        gpu_bufs.push(buf);
    }

    let mut bind_entries = Vec::with_capacity(1 + gpu_bufs.len());
    bind_entries.push(wgpu::BindGroupEntry {
        binding: 0,
        resource: uniform_buf.as_entire_binding(),
    });
    for (idx, buf) in gpu_bufs.iter().enumerate() {
        bind_entries.push(wgpu::BindGroupEntry {
            binding: (idx + 1) as u32,
            resource: buf.as_entire_binding(),
        });
    }
    let bgl = pipeline.get_bind_group_layout(0);
    let bg = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("bg"),
        layout: &bgl,
        entries: &bind_entries,
    });

    let mut readback_bufs = Vec::with_capacity(rw_indices.len());
    let mut encoder = ctx
        .device
        .create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("encoder"),
        });
    let t0 = Instant::now();
    {
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some(entry),
            timestamp_writes: None,
        });
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, &bg, &[]);
        pass.dispatch_workgroups(workgroups.0, workgroups.1, workgroups.2);
    }
    for &(idx, size) in &rw_indices {
        let rb = ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("readback"),
            size,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        encoder.copy_buffer_to_buffer(&gpu_bufs[idx], 0, &rb, 0, size);
        readback_bufs.push(rb);
    }
    ctx.queue.submit([encoder.finish()]);
    let _ = ctx.device.poll(wgpu::PollType::wait_indefinitely());
    let elapsed = t0.elapsed();

    let mut out = Vec::with_capacity(readback_bufs.len());
    for rb in readback_bufs {
        let slice = rb.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        let _ = ctx.device.poll(wgpu::PollType::wait_indefinitely());
        rx.recv().unwrap().unwrap();
        let data = slice
            .get_mapped_range()
            .expect("mapped buffer range must be readable")
            .to_vec();
        rb.unmap();
        out.push(data);
    }
    (out, elapsed)
}

/// Compute pass workgroup dispatch `(gx, gy, gz)` paired with serialized uniform bytes.
pub type ComputePassSpec = ((u32, u32, u32), Vec<u8>);

/// Encodes multiple passes of one compute kernel into a single `wgpu::CommandEncoder` submission
/// with zero CPU synchronization between passes.
pub fn dispatch_kernel_single_encoder_passes(
    ctx: &GpuContext,
    id: KernelId,
    variant: ShaderVariant,
    passes: &[ComputePassSpec],
    buffers: &[(bool, &[u8])],
) -> (Vec<Vec<u8>>, Duration) {
    let entry = id.entry_point();
    let pipeline = ctx.pipeline(id, variant);

    let mut gpu_bufs = Vec::with_capacity(buffers.len());
    let mut rw_indices = Vec::new();
    for (idx, &(is_rw, data)) in buffers.iter().enumerate() {
        let size = (data.len().max(16) as u64 + 3) & !3;
        let mut usage = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST;
        if is_rw {
            usage |= wgpu::BufferUsages::COPY_SRC;
            rw_indices.push((idx, size));
        }
        let buf = ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("storage"),
            size,
            usage,
            mapped_at_creation: false,
        });
        if !data.is_empty() {
            ctx.queue.write_buffer(&buf, 0, data);
        }
        gpu_bufs.push(buf);
    }

    let bgl = pipeline.get_bind_group_layout(0);
    let mut uniform_bufs = Vec::with_capacity(passes.len());
    let mut bind_groups = Vec::with_capacity(passes.len());
    for (_, u_bytes) in passes {
        let ub = ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("pass_uniforms"),
            size: u_bytes.len().max(32) as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        ctx.queue.write_buffer(&ub, 0, u_bytes);
        let mut bind_entries = Vec::with_capacity(1 + gpu_bufs.len());
        bind_entries.push(wgpu::BindGroupEntry {
            binding: 0,
            resource: ub.as_entire_binding(),
        });
        for (idx, buf) in gpu_bufs.iter().enumerate() {
            bind_entries.push(wgpu::BindGroupEntry {
                binding: (idx + 1) as u32,
                resource: buf.as_entire_binding(),
            });
        }
        let bg = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("pass_bg"),
            layout: &bgl,
            entries: &bind_entries,
        });
        uniform_bufs.push(ub);
        bind_groups.push(bg);
    }

    let mut readback_bufs = Vec::with_capacity(rw_indices.len());
    let mut encoder = ctx
        .device
        .create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("single_encoder_multi_pass"),
        });
    let t0 = Instant::now();
    for (p_idx, &(wg, _)) in passes.iter().enumerate() {
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some(entry),
            timestamp_writes: None,
        });
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, &bind_groups[p_idx], &[]);
        pass.dispatch_workgroups(wg.0, wg.1, wg.2);
    }
    for &(idx, size) in &rw_indices {
        let rb = ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("readback"),
            size,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        encoder.copy_buffer_to_buffer(&gpu_bufs[idx], 0, &rb, 0, size);
        readback_bufs.push(rb);
    }
    ctx.queue.submit([encoder.finish()]);
    let _ = ctx.device.poll(wgpu::PollType::wait_indefinitely());
    let elapsed = t0.elapsed();
    let _ = uniform_bufs;

    let mut out = Vec::with_capacity(readback_bufs.len());
    for rb in readback_bufs {
        let slice = rb.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        let _ = ctx.device.poll(wgpu::PollType::wait_indefinitely());
        rx.recv().unwrap().unwrap();
        let data = slice
            .get_mapped_range()
            .expect("mapped buffer range must be readable")
            .to_vec();
        rb.unmap();
        out.push(data);
    }
    (out, elapsed)
}

#[must_use]
pub fn read_f32_vec(bytes: &[u8]) -> Vec<f32> {
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::read_from_bytes(c).unwrap())
        .collect()
}

#[must_use]
pub fn read_i32_vec(bytes: &[u8]) -> Vec<i32> {
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| i32::read_from_bytes(c).unwrap())
        .collect()
}

#[must_use]
pub fn read_u32_vec(bytes: &[u8]) -> Vec<u32> {
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| u32::read_from_bytes(c).unwrap())
        .collect()
}

#[must_use]
pub fn read_vec4_vec(bytes: &[u8]) -> Vec<[f32; 4]> {
    bytes
        .as_chunks::<16>()
        .0
        .iter()
        .map(|c| <[f32; 4]>::read_from_bytes(c).unwrap())
        .collect()
}

#[must_use]
pub fn as_byte_slice<T: IntoBytes + zerocopy::Immutable>(slice: &[T]) -> &[u8] {
    slice.as_bytes()
}

/// Computes exact IEEE-754 `f32` ULP distance between two finite floats (`0` for `±0.0`).
#[must_use]
pub fn f32_ulp_dist(a: f32, b: f32) -> u32 {
    if a == 0.0 && b == 0.0 {
        return 0;
    }
    let to_ordered = |x: f32| -> i64 {
        let bits = x.to_bits();
        if (bits & 0x8000_0000) != 0 {
            -((bits & 0x7FFF_FFFF) as i64)
        } else {
            bits as i64
        }
    };
    (to_ordered(a) - to_ordered(b)).unsigned_abs() as u32
}
