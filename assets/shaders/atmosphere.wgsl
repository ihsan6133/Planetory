#import bevy_pbr::forward_io::VertexOutput
#import bevy_pbr::mesh_view_bindings::view

struct AtmosphereUniform {
    // xyz = sun unit direction, w = atmosphere thickness
    sun_dir_thickness: vec4<f32>,
    // xyz = planet center in local floating-origin space, w = planet radius
    planet_center_radius: vec4<f32>,
};

@group(#{MATERIAL_BIND_GROUP}) @binding(0)
var<uniform> u_atmo: AtmosphereUniform;

@fragment
fn fragment(in: VertexOutput) -> @location(0) vec4<f32> {
    let planet_center = u_atmo.planet_center_radius.xyz;
    let planet_radius = u_atmo.planet_center_radius.w;
    let atmo_thickness = max(u_atmo.sun_dir_thickness.w, 1.0);
    let sun_dir = normalize(u_atmo.sun_dir_thickness.xyz);

    let cam_pos = view.world_position.xyz;
    let cam_alt = max(length(cam_pos - planet_center) - planet_radius, 0.0);
    let orbit_factor = smoothstep(atmo_thickness * 0.25, atmo_thickness * 1.15, cam_alt);

    let radial = normalize(in.world_position.xyz - planet_center);
    let view_vec = normalize(in.world_position.xyz - cam_pos);

    let sun_align = dot(radial, sun_dir);
    let day_factor = smoothstep(-0.28, 0.42, sun_align);
    let sunset_band = exp(-pow(sun_align * 4.2, 2.0));

    // Surface sky dome vs orbital Rayleigh limb halo.
    let rim = pow(1.0 - abs(dot(radial, -view_vec)), 2.4);
    let dome_sky = mix(0.28, 0.82, rim);
    let density = mix(dome_sky, rim * 1.35, orbit_factor);

    let day_sky = vec3<f32>(0.24, 0.58, 0.96);
    let sunset_sky = vec3<f32>(0.96, 0.48, 0.18);
    let night_sky = vec3<f32>(0.02, 0.04, 0.10);

    var sky_color = mix(night_sky, day_sky, day_factor);
    sky_color = mix(sky_color, sunset_sky, sunset_band * 0.55);

    // Fade sky alpha cleanly toward zero deep on the night side in orbit so stars shine through.
    let alpha = clamp(density * mix(0.65, 0.85, orbit_factor) * (0.08 + 0.92 * day_factor + 0.35 * sunset_band), 0.0, 0.85);
    return vec4<f32>(sky_color, alpha);
}
