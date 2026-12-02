//! Custom Bevy 0.18 `Material` and `ExtendedMaterial` definitions binding Planetory's WGSL shaders.

use bevy::{
    asset::RenderAssetUsages,
    image::{ImageAddressMode, ImageSampler, ImageSamplerDescriptor},
    mesh::MeshVertexBufferLayoutRef,
    pbr::{ExtendedMaterial, Material, MaterialExtension, MaterialPipeline, MaterialPipelineKey},
    prelude::*,
    reflect::TypePath,
    render::render_resource::{
        AsBindGroup, Extent3d, RenderPipelineDescriptor, ShaderType, SpecializedMeshPipelineError,
        TextureDimension, TextureFormat,
    },
    shader::ShaderRef,
};

/// Pixel width/height of the pre-baked tileable terrain procedural noise + normal texture.
pub const TERRAIN_NOISE_TEX_SIZE: usize = 256;

/// Bevy PBR terrain material extended with UV-less triplanar projection and biome blending.
pub type PlanetTerrainMaterial = ExtendedMaterial<StandardMaterial, TerrainExtension>;

/// Uniform block for `planet_surface.wgsl`.
#[derive(ShaderType, Clone, Copy, Debug)]
pub struct TerrainUniform {
    pub sun_dir_ambient: Vec4,
    pub planet_center_radius: Vec4,
    /// `x` = global smog strength, `y` = night glow boost, `z` = triplanar normal strength, `w` = sea level.
    pub fx_params: Vec4,
    /// Warm earthy ground bounce ambient in lux (`.rgb`), `.w` unused.
    pub ground_bounce_lux: Vec4,
}

/// PBR material extension adding spherical triplanar biome texturing, stratified cliffs,
/// surface roughness variation, normal perturbation, and night-side smelter glow.
#[derive(Asset, TypePath, AsBindGroup, Debug, Clone)]
pub struct TerrainExtension {
    #[uniform(100)]
    pub params: TerrainUniform,
    #[texture(101)]
    #[sampler(102)]
    pub noise_normal_tex: Handle<Image>,
}

fn fade_quintic(t: f64) -> f64 {
    t * t * t * (t * (t * 6.0 - 15.0) + 10.0)
}

fn grad_angle_2d(ix: i32, iy: i32, seed: u64) -> (f64, f64) {
    let mut z = (ix as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)
        ^ (iy as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9)
        ^ seed;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    let h = z ^ (z >> 31);
    let angle = ((h >> 40) as f64 / ((1u64 << 24) as f64)) * std::f64::consts::TAU;
    angle.sin_cos()
}

fn periodic_perlin_2d(u: f64, v: f64, freq: i32, seed: u64) -> f64 {
    let px = u * f64::from(freq);
    let py = v * f64::from(freq);
    let ix = px.floor() as i32;
    let iy = py.floor() as i32;
    let fx = px - f64::from(ix);
    let fy = py - f64::from(iy);

    let dot_corner = |dx: i32, dy: i32| {
        let wx = (ix + dx).rem_euclid(freq);
        let wy = (iy + dy).rem_euclid(freq);
        let (gy, gx) = grad_angle_2d(wx, wy, seed);
        gx * (fx - f64::from(dx)) + gy * (fy - f64::from(dy))
    };

    let n00 = dot_corner(0, 0);
    let n10 = dot_corner(1, 0);
    let n01 = dot_corner(0, 1);
    let n11 = dot_corner(1, 1);

    let sx = fade_quintic(fx);
    let sy = fade_quintic(fy);
    let nx0 = n00 + (n10 - n00) * sx;
    let nx1 = n01 + (n11 - n01) * sx;
    (0.5 + 0.72 * (nx0 + (nx1 - nx0) * sy)).clamp(0.0, 1.0)
}

fn periodic_fbm_2d(u: f64, v: f64, octaves: &[(i32, f64, u64)]) -> f64 {
    let mut sum = 0.0_f64;
    let mut weight_sum = 0.0_f64;
    for &(freq, amp, seed) in octaves {
        sum += periodic_perlin_2d(u, v, freq, seed) * amp;
        weight_sum += amp;
    }
    if weight_sum > 0.0 {
        (sum / weight_sum).clamp(0.0, 1.0)
    } else {
        0.5
    }
}

fn normalize_channel_contrast(buf: &mut [f64]) {
    let mut min_v = f64::INFINITY;
    let mut max_v = f64::NEG_INFINITY;
    for &v in buf.iter() {
        min_v = min_v.min(v);
        max_v = max_v.max(v);
    }
    let span = (max_v - min_v).max(1e-5);
    for v in buf.iter_mut() {
        let t = ((*v - min_v) / span).clamp(0.0, 1.0);
        // Gentle S-curve keeps rich dynamic contrast across dirt/grass/cliff transitions.
        *v = 0.04 + 0.92 * (0.35 * t + 0.65 * (t * t * (3.0 - 2.0 * t)));
    }
}

/// Generates a tileable `256x256` `Rgba8Unorm` procedural noise + tangent normal-map texture
/// with full mipmaps (`9` levels) and `Repeat` linear sampling for fast triplanar shading.
///
/// Channel packing (`[0, 255]` linear):
/// - `R`: contrast-normalized macro/mid periodic FBM noise (`[0, 1]`)
/// - `G`: contrast-normalized high-frequency micro grain & crack noise (`[0, 1]`)
/// - `B`: periodic X surface derivative (`0.5 + 0.5 * clamp(dh/du, -1, 1)`)
/// - `A`: periodic Y surface derivative (`0.5 + 0.5 * clamp(dh/dv, -1, 1)`)
#[must_use]
pub fn build_terrain_noise_normal_image() -> Image {
    let n = TERRAIN_NOISE_TEX_SIZE;
    let texel_count = n * n;
    let mut macro_buf = vec![0.0_f64; texel_count];
    let mut micro_buf = vec![0.0_f64; texel_count];
    let mut height_buf = vec![0.0_f64; texel_count];

    let macro_octaves = [
        (4, 0.48, 0x11A4_3210_u64),
        (8, 0.28, 0x22B5_4321_u64),
        (16, 0.16, 0x33C6_5432_u64),
        (32, 0.08, 0x44D7_6543_u64),
    ];
    let micro_octaves = [
        (16, 0.44, 0x55E8_7654_u64),
        (32, 0.34, 0x66F9_8765_u64),
        (64, 0.22, 0x770A_9876_u64),
    ];

    for y in 0..n {
        let v = y as f64 / n as f64;
        for x in 0..n {
            let u = x as f64 / n as f64;
            let idx = y * n + x;
            let fbm = periodic_fbm_2d(u, v, &macro_octaves);
            let grain = periodic_fbm_2d((u + 0.37).fract(), (v + 0.61).fract(), &micro_octaves);
            let ridge_raw = periodic_perlin_2d((u + 0.19).fract(), (v + 0.73).fract(), 16, 0x9988);
            let groove = 1.0 - (ridge_raw * 2.0 - 1.0).abs();

            macro_buf[idx] = fbm;
            micro_buf[idx] = (0.76 * grain + 0.24 * (1.0 - groove)).clamp(0.0, 1.0);
        }
    }

    normalize_channel_contrast(&mut macro_buf);
    normalize_channel_contrast(&mut micro_buf);

    for idx in 0..texel_count {
        height_buf[idx] = 0.52 * macro_buf[idx] + 0.48 * micro_buf[idx];
    }

    // Build mip0 + periodic 2x2 box-filtered mip chain down to 1x1 so distant surfaces stay crisp
    // without shimmering.
    let mut mip0 = Vec::with_capacity(texel_count * 4);
    for y in 0..n {
        let ym = (y + n - 1) % n;
        let yp = (y + 1) % n;
        for x in 0..n {
            let xm = (x + n - 1) % n;
            let xp = (x + 1) % n;
            let idx = y * n + x;
            let dh_dx = ((height_buf[y * n + xp] - height_buf[y * n + xm]) * 18.0).clamp(-1.0, 1.0);
            let dh_dy = ((height_buf[yp * n + x] - height_buf[ym * n + x]) * 18.0).clamp(-1.0, 1.0);

            mip0.push((macro_buf[idx].clamp(0.0, 1.0) * 255.0).round() as u8);
            mip0.push((micro_buf[idx].clamp(0.0, 1.0) * 255.0).round() as u8);
            mip0.push(((dh_dx * 0.5 + 0.5) * 255.0).round() as u8);
            mip0.push(((dh_dy * 0.5 + 0.5) * 255.0).round() as u8);
        }
    }

    let mip_levels = (n as u32).trailing_zeros() + 1;
    let total_bytes = (0..mip_levels)
        .map(|lvl| {
            let side = (n >> lvl).max(1);
            side * side * 4
        })
        .sum();
    let mut all_mips = Vec::with_capacity(total_bytes);
    let mut prev_side = n;
    let mut prev_mip = mip0;
    all_mips.extend_from_slice(&prev_mip);

    for _lvl in 1..mip_levels {
        let next_side = (prev_side / 2).max(1);
        let mut next_mip = Vec::with_capacity(next_side * next_side * 4);
        for y in 0..next_side {
            for x in 0..next_side {
                let x0 = x * 2;
                let y0 = y * 2;
                let offsets = [
                    (y0 * prev_side + x0) * 4,
                    (y0 * prev_side + x0 + 1) * 4,
                    ((y0 + 1) * prev_side + x0) * 4,
                    ((y0 + 1) * prev_side + x0 + 1) * 4,
                ];
                for c in 0..4 {
                    let sum: u32 = offsets.iter().map(|&o| u32::from(prev_mip[o + c])).sum();
                    next_mip.push(((sum + 2) / 4) as u8);
                }
            }
        }
        all_mips.extend_from_slice(&next_mip);
        prev_mip = next_mip;
        prev_side = next_side;
    }

    let mut image = Image::new_uninit(
        Extent3d {
            width: n as u32,
            height: n as u32,
            depth_or_array_layers: 1,
        },
        TextureDimension::D2,
        TextureFormat::Rgba8Unorm,
        RenderAssetUsages::default(),
    );
    image.texture_descriptor.mip_level_count = mip_levels;
    image.data = Some(all_mips);

    let mut sampler = ImageSamplerDescriptor::linear();
    sampler.set_address_mode(ImageAddressMode::Repeat);
    image.sampler = ImageSampler::Descriptor(sampler);
    image
}

impl MaterialExtension for TerrainExtension {
    fn fragment_shader() -> ShaderRef {
        "embedded://planetory/game/shaders/planet_surface.wgsl".into()
    }
}

/// Uniform block for `atmosphere.wgsl`.
#[derive(ShaderType, Clone, Copy, Debug)]
pub struct AtmosphereUniform {
    pub sun_dir_thickness: Vec4,
    pub planet_center_radius: Vec4,
    /// Linear sky zenith color `.rgb` matched to `ClearColor`, `.w` = sun elevation cosine.
    pub zenith_color: Vec4,
    /// Linear sky horizon color `.rgb` matched to `DistanceFog`, `.w` = star visibility `[0, 1]`.
    pub horizon_color: Vec4,
}

/// Atmospheric Rayleigh/sunset scattering shell smoothly transitioning sky to space.
#[derive(Asset, TypePath, AsBindGroup, Debug, Clone)]
pub struct AtmosphereMaterial {
    #[uniform(0)]
    pub params: AtmosphereUniform,
}

impl Material for AtmosphereMaterial {
    fn fragment_shader() -> ShaderRef {
        "embedded://planetory/game/shaders/atmosphere.wgsl".into()
    }

    fn alpha_mode(&self) -> AlphaMode {
        AlphaMode::Blend
    }

    fn enable_shadows() -> bool {
        false
    }

    fn specialize(
        _pipeline: &MaterialPipeline,
        descriptor: &mut RenderPipelineDescriptor,
        _layout: &MeshVertexBufferLayoutRef,
        _key: MaterialPipelineKey<Self>,
    ) -> Result<(), SpecializedMeshPipelineError> {
        // Render both from inside the sky dome (surface) and outside (orbital halo).
        descriptor.primitive.cull_mode = None;
        Ok(())
    }
}

/// Uniform block for `ocean_water.wgsl`.
#[derive(ShaderType, Clone, Copy, Debug)]
pub struct OceanUniform {
    pub sun_dir_pollution: Vec4,
    pub planet_center_radius: Vec4,
}

/// Stylized ocean sphere shader with crest foam and industrial runoff discoloration.
#[derive(Asset, TypePath, AsBindGroup, Debug, Clone)]
pub struct OceanWaterMaterial {
    #[uniform(0)]
    pub params: OceanUniform,
}

impl Material for OceanWaterMaterial {
    fn fragment_shader() -> ShaderRef {
        "embedded://planetory/game/shaders/ocean_water.wgsl".into()
    }

    fn alpha_mode(&self) -> AlphaMode {
        AlphaMode::Blend
    }

    fn enable_shadows() -> bool {
        false
    }
}

/// Uniform block for `belt_flow.wgsl`.
#[derive(ShaderType, Clone, Copy, Debug)]
pub struct BeltFlowUniform {
    pub base_color: LinearRgba,
    pub chevron_color: LinearRgba,
    pub params: Vec4,
}

/// Animated conveyor belt material readable both on the ground and from orbital altitude.
#[derive(Asset, TypePath, AsBindGroup, Debug, Clone)]
pub struct BeltFlowMaterial {
    #[uniform(0)]
    pub params: BeltFlowUniform,
}

impl Material for BeltFlowMaterial {
    fn fragment_shader() -> ShaderRef {
        "embedded://planetory/game/shaders/belt_flow.wgsl".into()
    }
}

/// Uniform block for `prop_stylized.wgsl`.
#[derive(ShaderType, Clone, Copy, Debug)]
pub struct StylizedPropUniform {
    /// Linear base albedo `.rgb` and perceptual roughness `.a`.
    pub base_color_roughness: Vec4,
    /// Linear emissive `.rgb` and metallic factor `.a`.
    pub emissive_metallic: Vec4,
    /// `xyz` = sun unit direction, `w` = mode (`1.0` foliage wrap/gradient, `0.0` matte rock/industrial).
    pub sun_dir_mode: Vec4,
    /// `xyz` = planet center in local floating-origin space, `w` = vertical gradient strength `[0, 1]`.
    pub planet_center_grad: Vec4,
    /// Warm earthy ground bounce ambient in lux (`.rgb`).
    pub ground_bounce_lux: Vec4,
}

/// Pipeline specialization key for `StylizedPropMaterial` (`double_sided` culling).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct StylizedPropKey {
    pub double_sided: bool,
}

impl From<&StylizedPropMaterial> for StylizedPropKey {
    fn from(mat: &StylizedPropMaterial) -> Self {
        Self {
            double_sided: mat.double_sided,
        }
    }
}

/// Lightweight custom shader material for foliage, rocks, and industrial props with vertical
/// gradient AO, half-Lambert wrapped diffuse lighting, Fresnel rim, hemisphere ambient, and unified horizon fog.
#[derive(Asset, TypePath, AsBindGroup, Debug, Clone)]
#[bind_group_data(StylizedPropKey)]
pub struct StylizedPropMaterial {
    #[uniform(0)]
    pub params: StylizedPropUniform,
    pub double_sided: bool,
}

impl StylizedPropMaterial {
    /// Constructs a matte foliage or rocky/industrial prop material from sRGB or linear color parameters.
    #[must_use]
    pub fn new(
        base_color: Color,
        roughness: f32,
        metallic: f32,
        emissive: LinearRgba,
        foliage_mode: bool,
        grad_strength: f32,
        double_sided: bool,
    ) -> Self {
        let lin = base_color.to_linear();
        Self {
            params: StylizedPropUniform {
                base_color_roughness: Vec4::new(
                    lin.red,
                    lin.green,
                    lin.blue,
                    roughness.clamp(0.08, 1.0),
                ),
                emissive_metallic: Vec4::new(
                    emissive.red,
                    emissive.green,
                    emissive.blue,
                    metallic.clamp(0.0, 1.0),
                ),
                sun_dir_mode: Vec4::new(0.0, 1.0, 0.0, if foliage_mode { 1.0 } else { 0.0 }),
                planet_center_grad: Vec4::new(0.0, 0.0, 0.0, grad_strength.clamp(0.0, 1.0)),
                ground_bounce_lux: Vec4::new(0.0, 0.0, 0.0, 1.0),
            },
            double_sided,
        }
    }
}

impl Material for StylizedPropMaterial {
    fn fragment_shader() -> ShaderRef {
        "embedded://planetory/game/shaders/prop_stylized.wgsl".into()
    }

    fn specialize(
        _pipeline: &MaterialPipeline,
        descriptor: &mut RenderPipelineDescriptor,
        _layout: &MeshVertexBufferLayoutRef,
        key: MaterialPipelineKey<Self>,
    ) -> Result<(), SpecializedMeshPipelineError> {
        if key.bind_group_data.double_sided {
            descriptor.primitive.cull_mode = None;
        }
        Ok(())
    }
}

/// Populates normalized vertical height `t = clamp((y - y_min) / (y_max - y_min), 0, 1)` into
/// `Mesh::ATTRIBUTE_UV_0.y` so props/trees fade smoothly from base AO to lit crown without extra buffers.
#[must_use]
pub fn with_normalized_height_uv(mut mesh: Mesh) -> Mesh {
    let Some(bevy::mesh::VertexAttributeValues::Float32x3(positions)) =
        mesh.attribute(Mesh::ATTRIBUTE_POSITION)
    else {
        return mesh;
    };
    let mut min_y = f32::INFINITY;
    let mut max_y = f32::NEG_INFINITY;
    for p in positions {
        min_y = min_y.min(p[1]);
        max_y = max_y.max(p[1]);
    }
    let span = (max_y - min_y).max(1e-4);
    let mut uvs: Vec<[f32; 2]> = if let Some(bevy::mesh::VertexAttributeValues::Float32x2(old)) =
        mesh.attribute(Mesh::ATTRIBUTE_UV_0)
    {
        old.clone()
    } else {
        vec![[0.5, 0.0]; positions.len()]
    };
    for (uv, p) in uvs.iter_mut().zip(positions.iter()) {
        uv[1] = ((p[1] - min_y) / span).clamp(0.0, 1.0);
    }
    mesh.insert_attribute(Mesh::ATTRIBUTE_UV_0, uvs);
    mesh
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normalize_channel_contrast_stretches_band_without_clipping() {
        let mut buf = vec![0.42, 0.45, 0.48, 0.51, 0.54, 0.58];
        normalize_channel_contrast(&mut buf);
        assert!((buf[0] - 0.04).abs() < 1e-6);
        assert!((buf[5] - 0.96).abs() < 1e-6);
        for w in buf.windows(2) {
            assert!(
                w[1] > w[0],
                "contrast normalization must stay strictly monotonic"
            );
        }
    }

    #[test]
    fn normalized_height_uv_spans_zero_to_one_and_prop_material_packs_linear_srgb() {
        let cone = with_normalized_height_uv(Mesh::from(Cone::new(0.5, 1.0)));
        let Some(bevy::mesh::VertexAttributeValues::Float32x2(uvs)) =
            cone.attribute(Mesh::ATTRIBUTE_UV_0)
        else {
            panic!("cone height UVs missing");
        };
        let min_v = uvs.iter().map(|u| u[1]).fold(f32::INFINITY, f32::min);
        let max_v = uvs.iter().map(|u| u[1]).fold(f32::NEG_INFINITY, f32::max);
        assert!((min_v - 0.0).abs() < 1e-4);
        assert!((max_v - 1.0).abs() < 1e-4);

        let mat = StylizedPropMaterial::new(
            Color::srgb(0.5, 0.25, 0.75),
            0.94,
            0.0,
            LinearRgba::BLACK,
            true,
            1.0,
            false,
        );
        // Verify sRGB color was converted accurately to linear space (0.5 sRGB ~ 0.214 linear).
        assert!(mat.params.base_color_roughness.x < 0.25);
        assert!((mat.params.base_color_roughness.w - 0.94).abs() < 1e-4);
        assert!((mat.params.sun_dir_mode.w - 1.0).abs() < 1e-4);
    }
}
