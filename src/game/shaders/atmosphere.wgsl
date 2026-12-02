#import bevy_pbr::forward_io::VertexOutput
#import bevy_pbr::mesh_view_bindings::view

struct AtmosphereUniform {
    // xyz = sun unit direction, w = atmosphere thickness
    sun_dir_thickness: vec4<f32>,
    // xyz = planet center in local floating-origin space, w = planet radius
    planet_center_radius: vec4<f32>,
    // rgb = linear sky zenith color (matches ClearColor), w = local player sun elevation cos
    zenith_color: vec4<f32>,
    // rgb = linear sky horizon color (matches DistanceFog), w = starfield alpha [0, 1]
    horizon_color: vec4<f32>,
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

    let cam_up = normalize(cam_pos - planet_center);
    let dome_radial = normalize(in.world_position.xyz - planet_center);
    let view_vec = normalize(in.world_position.xyz - cam_pos);

    // Surface sky dome: view_elev = 0 at local horizon, 1 straight up at zenith.
    let view_elev = clamp(dot(view_vec, cam_up), 0.0, 1.0);
    let horizon_band = pow(1.0 - view_elev, 2.6);

    let sun_elev = u_atmo.zenith_color.w;
    let day_t = smoothstep(-0.12, 0.25, sun_elev);
    let twilight_t = exp(-pow((sun_elev - 0.0) / 0.14, 2.0));

    // Surface sky gradient transitions seamlessly from bright pale-cyan/warm horizon haze up to zenith.
    var surface_sky = mix(u_atmo.zenith_color.rgb, u_atmo.horizon_color.rgb, horizon_band);

    // Subtle warm/pale solar scattering aureole near the sun azimuth without blowing out highlights.
    let sun_view_dot = max(dot(view_vec, sun_dir), 0.0);
    let sun_glow = pow(sun_view_dot, 8.0) * (0.14 * day_t + 0.34 * twilight_t);
    let sun_bloom = pow(sun_view_dot, 48.0) * (0.28 * day_t + 0.40 * twilight_t);
    let sun_tint = mix(vec3<f32>(1.0, 0.96, 0.88), vec3<f32>(1.0, 0.56, 0.24), twilight_t * 0.85);
    surface_sky += sun_tint * (sun_glow + sun_bloom);

    // Orbital limb Rayleigh halo when camera ascends into space.
    let dome_sun_align = dot(dome_radial, sun_dir);
    let dome_day = smoothstep(-0.28, 0.42, dome_sun_align);
    let dome_sunset = exp(-pow(dome_sun_align * 4.2, 2.0));
    let rim = pow(1.0 - abs(dot(dome_radial, -view_vec)), 2.4);
    var limb_sky = mix(vec3<f32>(0.02, 0.04, 0.10), u_atmo.zenith_color.rgb, dome_day);
    limb_sky = mix(limb_sky, vec3<f32>(0.96, 0.48, 0.18), dome_sunset * 0.55);

    let sky_color = mix(surface_sky, limb_sky, orbit_factor);

    // Daytime surface dome is opaque toward the horizon so distant fogged silhouettes vanish seamlessly
    // into the sky; on the night side or in orbit it yields to dark space and stars.
    let surface_alpha = clamp(
        mix(0.88, 1.0, horizon_band) * max(day_t, twilight_t * 0.72),
        0.18,
        1.0,
    );
    let limb_alpha = clamp(rim * 1.35 * 0.85 * (0.08 + 0.92 * dome_day + 0.35 * dome_sunset), 0.0, 0.85);
    let alpha = mix(surface_alpha, limb_alpha, orbit_factor);

    return vec4<f32>(sky_color, alpha);
}
