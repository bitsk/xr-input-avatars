// SPDX-License-Identifier: GPL-3.0-or-later
//! Tracked controller artwork, articulated hand meshes and pointer beams.
mod hand_model;
use anyhow::{Context, Result, ensure};
use ash::vk;
use hyperspace_scene::spatial;
use openxr as xr;
use serde::Deserialize;
use std::{
    collections::HashMap,
    io::{BufReader, Cursor},
    os::unix::fs::MetadataExt,
    path::Path,
    rc::Rc,
};
use vultra_gpu::{Buffer, Gpu};

#[derive(Deserialize)]
struct Mesh {
    vertices: Vec<[f32; 8]>,
}

// Preserve triangle order, UV seams and authored normals bit-for-bit. Limit
// lookup memory for large custom models while keeping neighbouring triangles
// in the same post-transform cache.
fn indexed_triangles(vertices: &[[f32; 8]]) -> Option<(Vec<[f32; 8]>, Vec<u32>)> {
    let mut unique = Vec::new();
    let mut indices = Vec::with_capacity(vertices.len());
    let mut chunk = HashMap::new();
    for triangles in vertices.chunks(12_288) {
        chunk.clear();
        for &vertex in triangles {
            let index = chunk.entry(vertex.map(f32::to_bits)).or_insert_with(|| {
                unique.push(vertex);
                (unique.len() - 1) as u32
            });
            indices.push(*index);
        }
    }
    (unique.len() * 8 + indices.len() < vertices.len() * 8).then_some((unique, indices))
}

#[derive(Default)]
pub struct MeshCache {
    entry: Option<(std::fs::Metadata, Rc<Mesh>)>,
}

impl MeshCache {
    fn load(&mut self, path: &Path) -> Result<Rc<Mesh>> {
        if let Some((cached, mesh)) = &self.entry {
            let current = std::fs::metadata(path)?;
            if cached.dev() == current.dev()
                && cached.ino() == current.ino()
                && cached.len() == current.len()
                && cached.ctime() == current.ctime()
                && cached.ctime_nsec() == current.ctime_nsec()
            {
                return Ok(Rc::clone(mesh));
            }
        }
        self.entry = None;
        let file = std::fs::File::open(path)?;
        let metadata = file.metadata()?;
        let mesh: Mesh = serde_json::from_reader(BufReader::new(file))?;
        ensure!(
            !mesh.vertices.is_empty()
                && mesh.vertices.len() % 3 == 0
                && mesh.vertices.len() <= 3_000_000,
            "invalid triangle count"
        );
        ensure!(
            mesh.vertices.iter().flatten().all(|v| v.is_finite()),
            "nonfinite mesh vertex"
        );
        let mesh = Rc::new(mesh);
        // Bound CPU memory retained while another XR application owns the display.
        // Larger custom meshes still render normally from the temporary allocation.
        if mesh.vertices.capacity() * std::mem::size_of::<[f32; 8]>() <= 1024 * 1024 {
            self.entry = Some((metadata, Rc::clone(&mesh)));
        }
        Ok(mesh)
    }
}

#[derive(Deserialize)]
struct ControllerAnchors {
    schema: u32,
    model_binding: Option<ModelBinding>,
}
#[derive(Deserialize)]
struct ModelBinding {
    rotation_xyzw: [f32; 4],
}

fn source_model_rotation(directory: &Path) -> Result<xr::Quaternionf> {
    let path = directory
        .parent()
        .context("controller model has no resource root")?
        .join("controller-anchors.json");
    let bytes = std::fs::read(&path)
        .with_context(|| format!("read controller model binding {}", path.display()))?;
    let anchors: ControllerAnchors =
        serde_json::from_slice(&bytes).context("parse controller source anchors")?;
    ensure!(anchors.schema == 1, "unsupported controller anchors schema");
    let binding = anchors
        .model_binding
        .context("controller anchors missing model binding")?;
    let q = binding.rotation_xyzw;
    ensure!(
        q.iter().all(|v| v.is_finite()),
        "source model rotation must be finite"
    );
    let norm: f32 = q.iter().map(|v| v * v).sum();
    ensure!(
        (norm - 1.).abs() <= 0.01,
        "source model rotation must be normalized"
    );
    let scale = norm.sqrt().recip();
    let rotation = xr::Quaternionf {
        x: q[0] * scale,
        y: q[1] * scale,
        z: q[2] * scale,
        w: q[3] * scale,
    };
    eprintln!(
        "XR_CONTROLLER_MODEL_BINDING path={} rotation_xyzw={:?} scope=model_only",
        path.display(),
        [rotation.x, rotation.y, rotation.z, rotation.w]
    );
    Ok(rotation)
}

/// Calibrated inverse RGB map borrowed for the lifetime of both model renderers.
#[derive(Clone, Copy)]
pub struct DirectOptics {
    pub view: vk::ImageView,
    pub sampler: vk::Sampler,
}

const BEAM_SEGMENTS: u32 = 24;
const BEAM_VERTICES: u32 = 12 * BEAM_SEGMENTS;

pub struct Model {
    gpu: Rc<Gpu>,
    vertices: Option<Buffer>,
    indices: Option<Buffer>,
    radius_m: f32,
    beam: Option<Buffer>,
    count: u32,
    image: vk::Image,
    memory: vk::DeviceMemory,
    view: vk::ImageView,
    sampler: vk::Sampler,
    descriptor_layout: vk::DescriptorSetLayout,
    descriptor_pool: vk::DescriptorPool,
    descriptor: vk::DescriptorSet,
    layout: vk::PipelineLayout,
    pipeline: [vk::Pipeline; 3],
    beam_pipeline: [vk::Pipeline; 3],
    optics: Option<DirectOptics>,
    upload_pool: vk::CommandPool,
    upload_fence: vk::Fence,
    modules: Vec<vk::ShaderModule>,
    pub directory: String,
    pub source_rotation: xr::Quaternionf,
    pub source_binding_present: bool,
}

impl Model {
    fn load(
        gpu: Rc<Gpu>,
        pass: vk::RenderPass,
        directory: &Path,
        cache: &mut MeshCache,
        optics: Option<DirectOptics>,
    ) -> Result<Self> {
        let source_rotation = source_model_rotation(directory)?;
        let mesh = cache.load(&directory.join("mesh.json"))?;
        let mut decoder = png::Decoder::new(BufReader::new(std::fs::File::open(
            directory.join("texture.png"),
        )?));
        decoder.set_transformations(png::Transformations::EXPAND | png::Transformations::STRIP_16);
        let mut reader = decoder.read_info()?;
        ensure!(
            reader.info().width <= 8192 && reader.info().height <= 8192,
            "controller texture too large"
        );
        let mut pixels = vec![0; reader.output_buffer_size()];
        let info = reader.next_frame(&mut pixels)?;
        pixels.truncate(info.buffer_size());
        let pixels = match info.color_type {
            png::ColorType::Rgba => pixels,
            png::ColorType::Rgb => pixels
                .chunks_exact(3)
                .flat_map(|p| [p[0], p[1], p[2], 255])
                .collect(),
            _ => anyhow::bail!("controller texture must be RGB or RGBA"),
        };
        Self::from_data(
            gpu,
            pass,
            &mesh.vertices,
            &pixels,
            info.width,
            info.height,
            directory.display().to_string(),
            source_rotation,
            true,
            optics,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn from_data(
        gpu: Rc<Gpu>,
        pass: vk::RenderPass,
        vertices: &[[f32; 8]],
        pixels: &[u8],
        width: u32,
        height: u32,
        directory: String,
        source_rotation: xr::Quaternionf,
        source_binding_present: bool,
        optics: Option<DirectOptics>,
    ) -> Result<Self> {
        let mut m = Self {
            gpu,
            vertices: None,
            indices: None,
            radius_m: vertices.iter().map(|v| v[0].hypot(v[1]).hypot(v[2])).fold(0., f32::max),
            beam: None,
            count: vertices.len() as u32,
            image: vk::Image::null(),
            memory: vk::DeviceMemory::null(),
            view: vk::ImageView::null(),
            sampler: vk::Sampler::null(),
            descriptor_layout: vk::DescriptorSetLayout::null(),
            descriptor_pool: vk::DescriptorPool::null(),
            descriptor: vk::DescriptorSet::null(),
            layout: vk::PipelineLayout::null(),
            pipeline: [vk::Pipeline::null(); 3],
            beam_pipeline: [vk::Pipeline::null(); 3],
            upload_pool: vk::CommandPool::null(),
            upload_fence: vk::Fence::null(),
            modules: Vec::new(),
            optics,
            directory,
            source_rotation,
            source_binding_present,
        };
        let indexed = optics.and_then(|_| indexed_triangles(vertices));
        let upload = if let Some((unique, indices)) = &indexed {
            let ib = Buffer::host(
                m.gpu.clone(),
                (indices.len() * 4) as u64,
                vk::BufferUsageFlags::INDEX_BUFFER,
            )?;
            ib.write(bytes(indices))?;
            m.indices = Some(ib);
            unique.as_slice()
        } else {
            vertices
        };
        let buffer = Buffer::host(
            m.gpu.clone(),
            (upload.len() * 32) as u64,
            vk::BufferUsageFlags::VERTEX_BUFFER,
        )?;
        buffer.write(bytes(upload))?;
        m.vertices = Some(buffer);
        // Two crossing thin surfaces keep the beam visible from either eye.
        let mut beam: Vec<[f32; 8]> = Vec::new();
        for axis in 0..2 {
            let near = if axis == 0 {
                [0.0008, 0., 0.]
            } else {
                [0., 0.0008, 0.]
            };
            // Subdivide along the aim ray so its panel projection can follow
            // the lens curvature even when the tip is many metres away.
            for segment in 0..BEAM_SEGMENTS {
                let a = segment as f32 / BEAM_SEGMENTS as f32;
                let b = (segment + 1) as f32 / BEAM_SEGMENTS as f32;
                for (sign, t) in [(1., a), (-1., a), (-1., b), (1., a), (-1., b), (1., b)] {
                    beam.push([
                        sign * near[0],
                        sign * near[1],
                        -t,
                        0.,
                        1.,
                        0.,
                        (1. - sign) * 0.5,
                        t,
                    ]);
                }
            }
        }
        // A separate quad at the measured ray endpoint becomes the hit reticle.
        for [x, y] in [
            [-1., -1.],
            [1., -1.],
            [1., 1.],
            [-1., -1.],
            [1., 1.],
            [-1., 1.],
        ] {
            beam.push([x, y, 0., 0., 0., 1., 0., 0.]);
        }
        let buffer = Buffer::host(
            m.gpu.clone(),
            (beam.len() * 32) as u64,
            vk::BufferUsageFlags::VERTEX_BUFFER,
        )?;
        buffer.write(bytes(&beam))?;
        m.beam = Some(buffer);
        m.upload(&pixels, width, height)?;
        m.pipeline(pass)?;
        eprintln!(
            "XR_CONTROLLER_MODEL directory={} vertices={} texture={}x{}",
            m.directory, m.count, width, height
        );
        Ok(m)
    }

    /// Keep both grip feedback and aim rays available without vendor artwork.
    /// The neutral shape uses grip space; the ray still uses the separate aim pose.
    fn generic_controller(
        gpu: Rc<Gpu>,
        pass: vk::RenderPass,
        optics: Option<DirectOptics>,
    ) -> Result<Self> {
        let mut vertices = Vec::new();
        for (center, radius) in [
            ([0., 0., 0.025], [0.022, 0.025, 0.065]),
            ([0., 0.012, -0.025], [0.032, 0.018, 0.032]),
        ] {
            for lat in 0..8 {
                for lon in 0..16 {
                    let point = |a: usize, b: usize| {
                        let t = std::f32::consts::PI * a as f32 / 8.;
                        let f = std::f32::consts::TAU * b as f32 / 16.;
                        let n = [t.sin() * f.cos(), t.cos(), t.sin() * f.sin()];
                        let normal = std::array::from_fn::<_, 3, _>(|i| n[i] / radius[i]);
                        let length = normal.iter().map(|v| v * v).sum::<f32>().sqrt();
                        [
                            center[0] + radius[0] * n[0],
                            center[1] + radius[1] * n[1],
                            center[2] + radius[2] * n[2],
                            normal[0] / length,
                            normal[1] / length,
                            normal[2] / length,
                            0.5,
                            0.5,
                        ]
                    };
                    let a = point(lat, lon);
                    let b = point(lat + 1, lon);
                    let c = point(lat + 1, lon + 1);
                    let d = point(lat, lon + 1);
                    vertices.extend([a, b, c, a, c, d]);
                }
            }
        }
        Self::from_data(
            gpu,
            pass,
            &vertices,
            &[190, 204, 216, 255],
            1,
            1,
            "builtin:generic-controller".into(),
            xr::Quaternionf {
                x: 0.,
                y: 0.,
                z: 0.,
                w: 1.,
            },
            false,
            optics,
        )
    }

    pub fn hand(gpu: Rc<Gpu>, pass: vk::RenderPass) -> Result<Self> {
        let mut model = Self::from_data(
            gpu,
            pass,
            &vec![[0.; 8]; 8192],
            &[174, 206, 222, 255],
            1,
            1,
            "procedural anatomical hand".into(),
            xr::Quaternionf {
                x: 0.,
                y: 0.,
                z: 0.,
                w: 1.,
            },
            true,
            None,
        )?;
        model.count = 0;
        Ok(model)
    }
    pub fn update_hand(&mut self, joints: Option<&xr::HandJointLocations>) -> Result<()> {
        self.count = 0;
        if let Some(joints) = joints {
            let vertices = crate::hand_model::vertices(joints);
            ensure!(
                vertices.len() <= 8192,
                "hand surface exceeds allocated vertex capacity"
            );
            if !vertices.is_empty() {
                self.vertices.as_ref().unwrap().write(bytes(&vertices))?;
                self.count = vertices.len() as u32;
            }
        }
        Ok(())
    }
    pub fn vertex_count(&self) -> u32 {
        self.count
    }
    pub unsafe fn draw_hand(&self, cmd: vk::CommandBuffer, view: &xr::View, selected: bool) {
        if self.count == 0 {
            return;
        }
        unsafe {
            self.draw(
                cmd,
                view,
                Some(xr::Posef::IDENTITY),
                None,
                selected,
                None,
                false,
            )
        };
    }

    fn upload(&mut self, pixels: &[u8], width: u32, height: u32) -> Result<()> {
        let staging = Buffer::host(
            self.gpu.clone(),
            pixels.len() as u64,
            vk::BufferUsageFlags::TRANSFER_SRC,
        )?;
        staging.write(pixels)?;
        unsafe {
            let d = &self.gpu.device;
            let extent = vk::Extent3D {
                width,
                height,
                depth: 1,
            };
            self.image = d.create_image(
                &vk::ImageCreateInfo::default()
                    .image_type(vk::ImageType::TYPE_2D)
                    .format(vk::Format::R8G8B8A8_SRGB)
                    .extent(extent)
                    .mip_levels(1)
                    .array_layers(1)
                    .samples(vk::SampleCountFlags::TYPE_1)
                    .tiling(vk::ImageTiling::OPTIMAL)
                    .usage(vk::ImageUsageFlags::TRANSFER_DST | vk::ImageUsageFlags::SAMPLED)
                    .sharing_mode(vk::SharingMode::EXCLUSIVE),
                None,
            )?;
            let req = d.get_image_memory_requirements(self.image);
            self.memory = d.allocate_memory(
                &vk::MemoryAllocateInfo::default()
                    .allocation_size(req.size)
                    .memory_type_index(self.gpu.memory_type(
                        req.memory_type_bits,
                        vk::MemoryPropertyFlags::DEVICE_LOCAL,
                    )?),
                None,
            )?;
            d.bind_image_memory(self.image, self.memory, 0)?;
            self.upload_pool = d.create_command_pool(
                &vk::CommandPoolCreateInfo::default().queue_family_index(self.gpu.family),
                None,
            )?;
            self.upload_fence = d.create_fence(&vk::FenceCreateInfo::default(), None)?;
            let cmd = d.allocate_command_buffers(
                &vk::CommandBufferAllocateInfo::default()
                    .command_pool(self.upload_pool)
                    .level(vk::CommandBufferLevel::PRIMARY)
                    .command_buffer_count(1),
            )?[0];
            d.begin_command_buffer(
                cmd,
                &vk::CommandBufferBeginInfo::default()
                    .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
            )?;
            let range = vk::ImageSubresourceRange::default()
                .aspect_mask(vk::ImageAspectFlags::COLOR)
                .level_count(1)
                .layer_count(1);
            let barrier = vk::ImageMemoryBarrier::default()
                .image(self.image)
                .old_layout(vk::ImageLayout::UNDEFINED)
                .new_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
                .dst_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .subresource_range(range);
            d.cmd_pipeline_barrier(
                cmd,
                vk::PipelineStageFlags::TOP_OF_PIPE,
                vk::PipelineStageFlags::TRANSFER,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &[barrier],
            );
            d.cmd_copy_buffer_to_image(
                cmd,
                staging.handle,
                self.image,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                &[vk::BufferImageCopy::default()
                    .image_subresource(
                        vk::ImageSubresourceLayers::default()
                            .aspect_mask(vk::ImageAspectFlags::COLOR)
                            .layer_count(1),
                    )
                    .image_extent(extent)],
            );
            let barrier = barrier
                .old_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
                .new_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
                .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                .dst_access_mask(vk::AccessFlags::SHADER_READ);
            d.cmd_pipeline_barrier(
                cmd,
                vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::FRAGMENT_SHADER,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &[barrier],
            );
            d.end_command_buffer(cmd)?;
            d.queue_submit(
                self.gpu.queue,
                &[vk::SubmitInfo::default().command_buffers(&[cmd])],
                self.upload_fence,
            )?;
            d.wait_for_fences(&[self.upload_fence], true, u64::MAX)?;
            self.view = d.create_image_view(
                &vk::ImageViewCreateInfo::default()
                    .image(self.image)
                    .view_type(vk::ImageViewType::TYPE_2D)
                    .format(vk::Format::R8G8B8A8_SRGB)
                    .subresource_range(range),
                None,
            )?;
            self.sampler = d.create_sampler(
                &vk::SamplerCreateInfo::default()
                    .mag_filter(vk::Filter::LINEAR)
                    .min_filter(vk::Filter::LINEAR)
                    .address_mode_u(vk::SamplerAddressMode::REPEAT)
                    .address_mode_v(vk::SamplerAddressMode::REPEAT)
                    .max_lod(0.),
                None,
            )?;
            let mut bindings = vec![
                vk::DescriptorSetLayoutBinding::default()
                    .binding(0)
                    .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                    .descriptor_count(1)
                    .stage_flags(vk::ShaderStageFlags::FRAGMENT),
            ];
            if self.optics.is_some() {
                bindings.push(
                    vk::DescriptorSetLayoutBinding::default()
                        .binding(1)
                        .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                        .descriptor_count(1)
                        .stage_flags(vk::ShaderStageFlags::VERTEX),
                );
            }
            self.descriptor_layout = d.create_descriptor_set_layout(
                &vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings),
                None,
            )?;
            self.descriptor_pool = d.create_descriptor_pool(
                &vk::DescriptorPoolCreateInfo::default()
                    .max_sets(1)
                    .pool_sizes(&[vk::DescriptorPoolSize {
                        ty: vk::DescriptorType::COMBINED_IMAGE_SAMPLER,
                        descriptor_count: bindings.len() as u32,
                    }]),
                None,
            )?;
            self.descriptor = d.allocate_descriptor_sets(
                &vk::DescriptorSetAllocateInfo::default()
                    .descriptor_pool(self.descriptor_pool)
                    .set_layouts(&[self.descriptor_layout]),
            )?[0];
            d.update_descriptor_sets(
                &[vk::WriteDescriptorSet::default()
                    .dst_set(self.descriptor)
                    .dst_binding(0)
                    .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                    .image_info(&[vk::DescriptorImageInfo::default()
                        .sampler(self.sampler)
                        .image_view(self.view)
                        .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)])],
                &[],
            );
            if let Some(optics) = self.optics {
                d.update_descriptor_sets(
                    &[vk::WriteDescriptorSet::default()
                        .dst_set(self.descriptor)
                        .dst_binding(1)
                        .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                        .image_info(&[vk::DescriptorImageInfo::default()
                            .sampler(optics.sampler)
                            .image_view(optics.view)
                            .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)])],
                    &[],
                );
            }
        }
        Ok(())
    }

    fn pipeline(&mut self, pass: vk::RenderPass) -> Result<()> {
        unsafe {
            let d = &self.gpu.device;
            for source in [
                if self.optics.is_some() {
                    include_bytes!(concat!(env!("OUT_DIR"), "/controller.direct.spv")).as_slice()
                } else {
                    include_bytes!(concat!(env!("OUT_DIR"), "/controller.vert.spv")).as_slice()
                },
                include_bytes!(concat!(env!("OUT_DIR"), "/controller.frag.spv")).as_slice(),
            ] {
                let code = ash::util::read_spv(&mut Cursor::new(source))?;
                self.modules.push(d.create_shader_module(
                    &vk::ShaderModuleCreateInfo::default().code(&code),
                    None,
                )?);
            }
            let stages = [
                vk::PipelineShaderStageCreateInfo::default()
                    .stage(vk::ShaderStageFlags::VERTEX)
                    .module(self.modules[0])
                    .name(c"main"),
                vk::PipelineShaderStageCreateInfo::default()
                    .stage(vk::ShaderStageFlags::FRAGMENT)
                    .module(self.modules[1])
                    .name(c"main"),
            ];
            let bindings = [vk::VertexInputBindingDescription {
                binding: 0,
                stride: 32,
                input_rate: vk::VertexInputRate::VERTEX,
            }];
            let attrs = [
                vk::VertexInputAttributeDescription {
                    location: 0,
                    binding: 0,
                    format: vk::Format::R32G32B32_SFLOAT,
                    offset: 0,
                },
                vk::VertexInputAttributeDescription {
                    location: 1,
                    binding: 0,
                    format: vk::Format::R32G32B32_SFLOAT,
                    offset: 12,
                },
                vk::VertexInputAttributeDescription {
                    location: 2,
                    binding: 0,
                    format: vk::Format::R32G32_SFLOAT,
                    offset: 24,
                },
            ];
            let vertex = vk::PipelineVertexInputStateCreateInfo::default()
                .vertex_binding_descriptions(&bindings)
                .vertex_attribute_descriptions(&attrs);
            let assembly = vk::PipelineInputAssemblyStateCreateInfo::default()
                .topology(vk::PrimitiveTopology::TRIANGLE_LIST);
            let viewport = vk::PipelineViewportStateCreateInfo::default()
                .viewport_count(1)
                .scissor_count(1);
            let raster = vk::PipelineRasterizationStateCreateInfo::default()
                .polygon_mode(vk::PolygonMode::FILL)
                .cull_mode(vk::CullModeFlags::NONE)
                .line_width(1.);
            let multi = vk::PipelineMultisampleStateCreateInfo::default()
                .rasterization_samples(vk::SampleCountFlags::TYPE_1);
            let depth = vk::PipelineDepthStencilStateCreateInfo::default()
                .depth_test_enable(true)
                .depth_write_enable(true)
                .depth_compare_op(vk::CompareOp::LESS_OR_EQUAL);
            let attachment = vk::PipelineColorBlendAttachmentState::default()
                .blend_enable(true)
                .src_color_blend_factor(vk::BlendFactor::SRC_ALPHA)
                .dst_color_blend_factor(vk::BlendFactor::ONE_MINUS_SRC_ALPHA)
                .src_alpha_blend_factor(vk::BlendFactor::ONE)
                .dst_alpha_blend_factor(vk::BlendFactor::ONE_MINUS_SRC_ALPHA);
            let states = [vk::DynamicState::VIEWPORT, vk::DynamicState::SCISSOR];
            let dynamic = vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&states);
            self.layout = d.create_pipeline_layout(
                &vk::PipelineLayoutCreateInfo::default()
                    .set_layouts(&[self.descriptor_layout])
                    .push_constant_ranges(&[vk::PushConstantRange {
                        stage_flags: vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT,
                        offset: 0,
                        size: 112,
                    }]),
                None,
            )?;
            let create = vk::GraphicsPipelineCreateInfo::default()
                .stages(&stages)
                .vertex_input_state(&vertex)
                .input_assembly_state(&assembly)
                .viewport_state(&viewport)
                .rasterization_state(&raster)
                .multisample_state(&multi)
                .depth_stencil_state(&depth)
                .dynamic_state(&dynamic)
                .layout(self.layout)
                .render_pass(pass);
            let masks: &[vk::ColorComponentFlags] = if self.optics.is_some() {
                &[
                    vk::ColorComponentFlags::R,
                    vk::ColorComponentFlags::G,
                    vk::ColorComponentFlags::B,
                ]
            } else {
                &[vk::ColorComponentFlags::RGBA]
            };
            for (channel, mask) in masks.iter().enumerate() {
                let channels = [attachment.color_write_mask(*mask)];
                let blend = vk::PipelineColorBlendStateCreateInfo::default().attachments(&channels);
                let model = create.color_blend_state(&blend);
                let beam_depth = depth.depth_write_enable(false);
                let beam = model.depth_stencil_state(&beam_depth);
                match d.create_graphics_pipelines(vk::PipelineCache::null(), &[model, beam], None) {
                    Ok(p) => {
                        self.pipeline[channel] = p[0];
                        self.beam_pipeline[channel] = p[1];
                    }
                    Err((partial, error)) => {
                        for p in partial {
                            d.destroy_pipeline(p, None);
                        }
                        return Err(error.into());
                    }
                }
            }
        }
        Ok(())
    }

    /// Origin-centred bound for the complete static controller artwork.
    pub fn radius_m(&self) -> f32 {
        self.radius_m
    }

    /// The native source binding rotates only the artwork. The tracked origin
    /// and the independently validated aim action remain untouched.
    pub fn model_pose(&self, mut grip: xr::Posef) -> xr::Posef {
        let q = grip.orientation;
        let local = self.source_rotation;
        grip.orientation = xr::Quaternionf {
            x: q.w * local.x + q.x * local.w + q.y * local.z - q.z * local.y,
            y: q.w * local.y - q.x * local.z + q.y * local.w + q.z * local.x,
            z: q.w * local.z + q.x * local.y - q.y * local.x + q.z * local.w,
            w: q.w * local.w - q.x * local.x - q.y * local.y - q.z * local.z,
        };
        grip
    }

    pub unsafe fn draw(
        &self,
        cmd: vk::CommandBuffer,
        view: &xr::View,
        grip: Option<xr::Posef>,
        aim: Option<xr::Posef>,
        selected: bool,
        feedback: Option<&spatial::RayFeedback>,
        beams: bool,
    ) {
        unsafe {
            self.draw_channel(cmd, view, grip, aim, selected, feedback, beams, 0);
        }
    }

    pub unsafe fn draw_channel(
        &self,
        cmd: vk::CommandBuffer,
        view: &xr::View,
        grip: Option<xr::Posef>,
        aim: Option<xr::Posef>,
        selected: bool,
        feedback: Option<&spatial::RayFeedback>,
        beams: bool,
        slice: usize,
    ) {
        unsafe {
            let d = &self.gpu.device;
            d.cmd_bind_pipeline(
                cmd,
                vk::PipelineBindPoint::GRAPHICS,
                if beams {
                    self.beam_pipeline[slice % 3]
                } else {
                    self.pipeline[slice % 3]
                },
            );
            d.cmd_bind_descriptor_sets(
                cmd,
                vk::PipelineBindPoint::GRAPHICS,
                self.layout,
                0,
                &[self.descriptor],
                &[],
            );
            let length = feedback.map_or(spatial::IDLE_RAY_LENGTH_M, |hit| hit.distance_m);
            for (pose, mode) in [
                (grip.map(|p| self.model_pose(p)), 0),
                (aim, 1),
                (aim.filter(|_| feedback.is_some()), 2),
            ] {
                if beams != (mode != 0) {
                    continue;
                }
                let Some(pose) = pose else {
                    continue;
                };
                let q = view.pose.orientation;
                let p = view.pose.position;
                let mq = pose.orientation;
                let mp = pose.position;
                let constants = [
                    view.fov.angle_left.tan(),
                    view.fov.angle_right.tan(),
                    view.fov.angle_up.tan(),
                    view.fov.angle_down.tan(),
                    q.x,
                    q.y,
                    q.z,
                    q.w,
                    p.x,
                    p.y,
                    p.z,
                    slice as f32,
                    mq.x,
                    mq.y,
                    mq.z,
                    mq.w,
                    mp.x,
                    mp.y,
                    mp.z,
                    mode as f32,
                    if selected { 1. } else { 0. },
                    length,
                    (length * 0.003).clamp(0.003, 0.012),
                    if feedback.is_some_and(|h| h.interactive) {
                        1.
                    } else {
                        0.
                    },
                    feedback.map_or(0., |h| h.normal[0]),
                    feedback.map_or(0., |h| h.normal[1]),
                    feedback.map_or(1., |h| h.normal[2]),
                    0.,
                ];
                d.cmd_push_constants(
                    cmd,
                    self.layout,
                    vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT,
                    0,
                    bytes(&constants),
                );
                let buffer = if mode != 0 {
                    self.beam.as_ref()
                } else {
                    self.vertices.as_ref()
                }
                .unwrap();
                d.cmd_bind_vertex_buffers(cmd, 0, &[buffer.handle], &[0]);
                if let Some(indices) = self.indices.as_ref().filter(|_| mode == 0) {
                    d.cmd_bind_index_buffer(cmd, indices.handle, 0, vk::IndexType::UINT32);
                    d.cmd_draw_indexed(cmd, self.count, 1, 0, 0, 0);
                    continue;
                }
                d.cmd_draw(
                    cmd,
                    match mode {
                        0 => self.count,
                        1 => BEAM_VERTICES,
                        _ => 6,
                    },
                    1,
                    if mode == 2 { BEAM_VERTICES } else { 0 },
                    0,
                );
            }
        }
    }
}

fn bytes<T>(slice: &[T]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(slice.as_ptr().cast(), std::mem::size_of_val(slice)) }
}
impl Drop for Model {
    fn drop(&mut self) {
        unsafe {
            let d = &self.gpu.device;
            // Also covers an interrupted upload before the model becomes visible.
            let _ = d.device_wait_idle();
            for p in self.pipeline.into_iter().chain(self.beam_pipeline) {
                d.destroy_pipeline(p, None);
            }
            d.destroy_pipeline_layout(self.layout, None);
            for module in self.modules.drain(..) {
                d.destroy_shader_module(module, None);
            }
            d.destroy_descriptor_pool(self.descriptor_pool, None);
            d.destroy_descriptor_set_layout(self.descriptor_layout, None);
            d.destroy_sampler(self.sampler, None);
            d.destroy_image_view(self.view, None);
            d.destroy_image(self.image, None);
            d.free_memory(self.memory, None);
            d.destroy_fence(self.upload_fence, None);
            d.destroy_command_pool(self.upload_pool, None);
        }
    }
}

pub fn load_models(
    gpu: Rc<Gpu>,
    pass: vk::RenderPass,
    meshes: &mut [MeshCache; 2],
) -> Result<[Model; 2]> {
    load_models_for_target(gpu, pass, meshes, None)
}

pub fn load_models_for_target(
    gpu: Rc<Gpu>,
    pass: vk::RenderPass,
    meshes: &mut [MeshCache; 2],
    optics: Option<DirectOptics>,
) -> Result<[Model; 2]> {
    let directory = std::env::var_os("XR_CONTROLLER_MODEL_DIR").map(std::path::PathBuf::from);
    let load = |hand: &str, cache: &mut MeshCache| match &directory {
        Some(dir) => Model::load(Rc::clone(&gpu), pass, &dir.join(hand), cache, optics)
            .with_context(|| format!("load {hand} controller model")),
        None => Model::generic_controller(Rc::clone(&gpu), pass, optics),
    };
    let [left, right] = meshes;
    Ok([load("left", left)?, load("right", right)?])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn indexing_preserves_texcoord_and_normal_seams_and_winding() {
        let a = [0.; 8];
        let mut b = a;
        let mut c = a;
        let mut seam = a;
        b[0] = 1.;
        c[1] = 1.;
        seam[6] = 1.;
        let input = [a, b, c, c, b, seam, a, b, c];
        let (vertices, indices) = indexed_triangles(&input).unwrap();
        assert_eq!(vertices.len(), 4);
        let expanded: Vec<_> = indices.iter().map(|&i| vertices[i as usize]).collect();
        assert_eq!(expanded, input);
    }

    #[test]
    fn mesh_cache_reuses_valid_vertices_and_reloads_replaced_artwork() -> Result<()> {
        let dir = std::env::temp_dir().join(format!("xr-shell-mesh-test-{}", std::process::id()));
        std::fs::create_dir(&dir)?;
        let path = dir.join("mesh.json");
        let next = dir.join("replacement");
        let triangle = |v: f32| serde_json::json!({"vertices": ([[v; 8]; 3])});
        let mut cache = MeshCache::default();
        std::fs::write(&path, triangle(0.0).to_string())?;
        let first = cache.load(&path)?;
        assert!(Rc::ptr_eq(&first, &cache.load(&path)?));
        std::fs::write(&next, triangle(1.0).to_string())?;
        std::fs::rename(next, &path)?;
        let changed = cache.load(&path)?;
        assert_eq!(changed.vertices[0], [1.0; 8]);
        assert!(!Rc::ptr_eq(&first, &changed));
        std::fs::write(&path, br#"{"vertices":[]}"#)?;
        assert!(cache.load(&path).is_err());
        std::fs::remove_dir_all(dir)?;
        Ok(())
    }
}
