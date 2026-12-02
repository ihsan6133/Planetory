#import bevy_pbr::forward_io::VertexOutput
#import bevy_pbr::mesh_view_bindings::{globals, view}
#import planetory::common_lighting::apply_unified_horizon_fog

struct OceanUniform {
    // xyz = sun unit direction, w = pollution runoff tint [0..1]
    sun_dir_pollution: vec4<f32>,
    // xyz = planet center in local floating-origin space, w = planet radius
    planet_center_radius: vec4<f32>,
};

@group(#{MATERIAL_BIND_GROUP}) @binding(0)
var<uniform> u_ocean: OceanUniform;

@fragment
fn fragment(in: VertexOutput) -> @location(0) vec4<f32> {
    let planet_center = u_ocean.planet_center_radius.xyz;
    let radial = normalize(in.world_position.xyz - planet_center);
    let sun_dir = normalize(u_ocean.sun_dir_pollution.xyz);
    let view_dir = normalize(view.world_position.xyz - in.world_position.xyz);

    let t = globals.time;
    // Stylized layered wave ripples across spherical coordinates.
    let w1 = sin(radial.x * 180.0 + radial.z * 140.0 + t * 1.9);
    let w2 = cos(radial.y * 210.0 - radial.x * 120.0 - t * 1.4);
    let wave = (w1 + w2) * 0.5;

    let ndl = dot(radial, sun_dir);
    let day = smoothstep(-0.15, 0.75, ndl);

    let deep_ocean = vec3<f32>(0.04, 0.22, 0.44);
    let shallow_teal = vec3<f32>(0.08, 0.44, 0.60);
    let runoff_murk = vec3<f32>(0.22, 0.32, 0.18);

    var water = mix(deep_ocean, shallow_teal, clamp(wave * 0.25 + 0.35, 0.0, 1.0));
    water = mix(water, runoff_murk, clamp(u_ocean.sun_dir_pollution.w, 0.0, 0.75));

    // Crisp stylized crest foam & Fresnel sky specular glint.
    let foam = smoothstep(0.72, 0.96, wave) * 0.32;
    let half_vec = normalize(sun_dir + view_dir);
    let spec = pow(max(dot(radial, half_vec), 0.0), 48.0) * day * 0.75;
    let fresnel = pow(1.0 - max(dot(radial, view_dir), 0.0), 3.0) * 0.32 * day;

    let lit = water * (0.08 + 0.92 * day) + vec3<f32>(foam * day + spec + fresnel * 0.55);
    var out_rgba = vec4<f32>(lit, 0.92);
    out_rgba = apply_unified_horizon_fog(in.world_position.xyz, out_rgba, sun_dir);
    return out_rgba;
}
