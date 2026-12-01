//! Custom Bevy 0.18 `Material` definitions binding Planetory's WGSL shaders.

use bevy::{
    mesh::MeshVertexBufferLayoutRef,
    pbr::{Material, MaterialPipeline, MaterialPipelineKey},
    prelude::*,
    reflect::TypePath,
    render::render_resource::{
        AsBindGroup, RenderPipelineDescriptor, ShaderType, SpecializedMeshPipelineError,
    },
    shader::ShaderRef,
};

/// Uniform block for `planet_surface.wgsl`.
#[derive(ShaderType, Clone, Copy, Debug)]
pub struct PlanetSurfaceUniform {
    pub sun_dir_ambient: Vec4,
    pub planet_center_radius: Vec4,
    pub fx_params: Vec4,
}

/// Stylized spherical terrain material with biome shading, environmental scars, and night-side glow.
#[derive(Asset, TypePath, AsBindGroup, Debug, Clone)]
pub struct PlanetSurfaceMaterial {
    #[uniform(0)]
    pub params: PlanetSurfaceUniform,
}

impl Material for PlanetSurfaceMaterial {
    fn fragment_shader() -> ShaderRef {
        "embedded://planetory/game/shaders/planet_surface.wgsl".into()
    }
}

/// Uniform block for `atmosphere.wgsl`.
#[derive(ShaderType, Clone, Copy, Debug)]
pub struct AtmosphereUniform {
    pub sun_dir_thickness: Vec4,
    pub planet_center_radius: Vec4,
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
