#define_import_path planetory::common_lighting

#import bevy_pbr::{
    mesh_view_bindings::{fog, view},
    mesh_view_types,
    fog as pbr_fog,
}

// Hemisphere ambient blending downward normals toward warm earthy ground bounce
// and upward normals toward the active sky zenith/ambient light.
fn hemisphere_ambient(
    world_normal: vec3<f32>,
    radial_up: vec3<f32>,
    sky_ambient_lux: vec3<f32>,
    ground_bounce_lux: vec3<f32>,
) -> vec3<f32> {
    let hemi_t = clamp(dot(world_normal, radial_up) * 0.5 + 0.5, 0.0, 1.0);
    return mix(ground_bounce_lux, sky_ambient_lux, hemi_t);
}

// Unified linear atmospheric horizon haze applied identically across terrain, ocean,
// belts, foliage, rocks, and buildings so distant silhouettes dissolve into the sky horizon.
fn apply_unified_horizon_fog(
    world_pos: vec3<f32>,
    input_color: vec4<f32>,
    sun_dir: vec3<f32>,
) -> vec4<f32> {
    if (fog.mode != mesh_view_types::FOG_MODE_LINEAR) {
        return input_color;
    }
    let to_frag = world_pos - view.world_position.xyz;
    let dist = length(to_frag);
    let view_dir = to_frag / max(dist, 1e-4);
    let sun_align = max(dot(view_dir, sun_dir), 0.0);
    let sun_scatter = vec3<f32>(pow(sun_align, fog.directional_light_exponent));
    return pbr_fog::linear_fog(fog, input_color, dist, sun_scatter);
}
