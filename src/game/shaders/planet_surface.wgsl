#import bevy_pbr::forward_io::VertexOutput
#import bevy_pbr::mesh_view_bindings::view

struct PlanetSurfaceUniform {
    // xyz = sun unit direction, w = ambient sky fill
    sun_dir_ambient: vec4<f32>,
    // xyz = planet center in local floating-origin space, w = planet radius
    planet_center_radius: vec4<f32>,
    // x = global smog/haze strength, y = night glow boost
    fx_params: vec4<f32>,
};

@group(#{MATERIAL_BIND_GROUP}) @binding(0)
var<uniform> u_planet: PlanetSurfaceUniform;

@fragment
fn fragment(in: VertexOutput) -> @location(0) vec4<f32> {
    var base_color = vec3<f32>(0.36, 0.54, 0.30);
    #ifdef VERTEX_COLORS
        base_color = in.color.rgb;
    #endif

    // uv.x encodes pollution/forest scar [0..1], uv.y encodes local industrial night-light density [0..1].
    let scar = clamp(in.uv.x, 0.0, 1.0);
    let night_lights = clamp(in.uv.y, 0.0, 1.0);

    let normal = normalize(in.world_normal);
    let sun_dir = normalize(u_planet.sun_dir_ambient.xyz);
    let ndl = dot(normal, sun_dir);

    let diffuse = smoothstep(-0.08, 0.85, ndl);
    let twilight = exp(-pow(ndl * 4.5, 2.0)) * 0.25;
    let sky_fill = u_planet.sun_dir_ambient.w;

    // Stylized matte shading with subtle warm twilight and cool night shadow.
    let day_tint = vec3<f32>(1.04, 1.00, 0.94);
    let twilight_tint = vec3<f32>(1.10, 0.55, 0.28);
    let night_tint = vec3<f32>(0.08, 0.11, 0.18);

    let light = night_tint + day_tint * diffuse + twilight_tint * twilight + vec3<f32>(sky_fill * 0.22);
    var color = base_color * light;

    // Smog & environmental scarring haze.
    let smog_color = vec3<f32>(0.42, 0.39, 0.34);
    color = mix(color, smog_color * (0.35 + diffuse * 0.65), scar * 0.45);

    // Night-side amber industrial glow (smelters, beacons, illuminated hubs).
    let night_mask = smoothstep(0.12, -0.25, ndl);
    let amber_glow = vec3<f32>(1.0, 0.56, 0.14) * night_lights * night_mask * u_planet.fx_params.y;
    color += amber_glow;

    // Subtle aerial perspective fade near distant planetary limb.
    let cam_dist = length(view.world_position.xyz - in.world_position.xyz);
    let limb_haze = clamp((cam_dist - 350.0) / 2600.0, 0.0, 0.35) * (0.25 + 0.75 * diffuse);
    let horizon_blue = vec3<f32>(0.46, 0.72, 0.96);
    color = mix(color, horizon_blue, limb_haze);

    return vec4<f32>(color, 1.0);
}
