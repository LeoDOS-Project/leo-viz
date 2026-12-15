//! Refine the moving atmospheric columns on the GPU. The two CPU snapshots
//! are uploaded only when the Clock enters a new solver interval.
use super::{
    atmosphere::{Column, Field, CELLS, HEIGHT, LOWS_PER_HEMISPHERE, RADIUS, STEP, WIDTH},
    generated::Scenario,
};
use egui_wgpu::wgpu;
use std::sync::Arc;

// Grid and display vectors, then two vectors per pressure centre. Matches Parameters
// in atmosphere.wgsl. Circulation is computed once per grid point.
type Parameters = [[f32; 4]; 2 + 4 * LOWS_PER_HEMISPHERE];

pub(crate) struct AtmosphereGpu {
    frames: wgpu::Buffer,
    params: wgpu::Buffer,
    pipeline: wgpu::ComputePipeline,
    group: wgpu::BindGroup,
    pub view: wgpu::TextureView,
    uploaded: Option<([Field; 2], f32, usize)>,
}
impl AtmosphereGpu {
    pub fn new(device: &wgpu::Device) -> Self {
        let buffer = |label, size, usage| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size,
                usage: usage | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        };
        let params = buffer(
            "weather time and circulation",
            size_of::<Parameters>() as u64,
            wgpu::BufferUsages::UNIFORM,
        );
        let frames = buffer(
            "weather columns",
            (CELLS * 2 * size_of::<Column>()) as u64,
            wgpu::BufferUsages::STORAGE,
        );
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("interpolated winds and moisture"),
            size: wgpu::Extent3d {
                width: WIDTH as u32 * 4,
                height: HEIGHT as u32 * 4,
                depth_or_array_layers: 4,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba16Float,
            usage: wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let view = texture.create_view(&Default::default());
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("weather"),
            source: wgpu::ShaderSource::Wgsl(include_str!("atmosphere.wgsl").into()),
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("weather"),
            layout: None,
            module: &module,
            entry_point: Some("interpolate"),
            compilation_options: Default::default(),
            cache: None,
        });
        let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("weather"),
            layout: &pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: params.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: frames.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(&view),
                },
            ],
        });
        Self {
            frames,
            params,
            pipeline,
            group,
            view,
            uploaded: None,
        }
    }

    pub fn prepare(
        &mut self,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        scenario: &Scenario,
        diagnostic_layer: usize,
    ) {
        let different = self
            .uploaded
            .as_ref()
            .is_none_or(|(fields, ..)| !Arc::ptr_eq(&fields[0], &scenario.fields[0]));
        if different {
            for (i, f) in scenario.fields.iter().enumerate() {
                queue.write_buffer(
                    &self.frames,
                    (i * CELLS * size_of::<Column>()) as u64,
                    bytemuck::cast_slice(f.as_slice()),
                );
            }
        } else if self
            .uploaded
            .as_ref()
            .is_some_and(|(_, t, layer)| *t == scenario.fraction && *layer == diagnostic_layer)
        {
            return;
        }
        let dt = STEP as f32 * HEIGHT as f32 / std::f32::consts::PI / RADIUS;
        let mut params: Parameters = [[0.; 4]; 2 + 4 * LOWS_PER_HEMISPHERE];
        params[0] = [
            WIDTH as f32,
            scenario.fraction,
            dt,
            scenario.lows.len() as f32,
        ];
        params[1][0] = diagnostic_layer as f32;
        for (pair, low) in params[2..].chunks_exact_mut(2).zip(&scenario.lows) {
            pair[0] = [low.axis.x, low.axis.y, low.axis.z, low.scale];
            pair[1][0] = low.spin;
        }
        queue.write_buffer(&self.params, 0, bytemuck::cast_slice(&params));
        let mut pass = encoder.begin_compute_pass(&Default::default());
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &self.group, &[]);
        pass.dispatch_workgroups(WIDTH as u32 / 2, HEIGHT as u32 / 2, 1);
        self.uploaded = Some((scenario.fields.clone(), scenario.fraction, diagnostic_layer));
    }
}
