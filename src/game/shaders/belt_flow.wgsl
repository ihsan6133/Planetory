#import bevy_pbr::forward_io::VertexOutput
#import bevy_pbr::mesh_view_bindings::{globals, lights, view}
#import planetory::common_lighting::apply_unified_horizon_fog

struct BeltUniform {
    base_color: vec4<f32>,
    chevron_color: vec4<f32>,
    // x = speed scale, y = repeat frequency
    params: vec4<f32>,
};

@group(#{MATERIAL_BIND_GROUP}) @binding(0)
var<uniform> u_belt: BeltUniform;

@fragment
fn fragment(in: VertexOutput) -> @location(0) vec4<f32> {
    let u = in.uv.x;
    let v = in.uv.y;
    let speed = u_belt.params.x;
    let repeat = u_belt.params.y;

    // Animated directional chevron pattern along the spline belt.
    let chevron_coord = fract((v * repeat - globals.time * speed) - abs(u - 0.5) * 1.4);
    let stripe = step(0.45, chevron_coord) * step(chevron_coord, 0.78);

    // Hazard side rails.
    let edge_rail = step(0.88, abs(u * 2.0 - 1.0));
    var albedo = mix(u_belt.base_color.rgb, u_belt.chevron_color.rgb, stripe * 0.85);
    albedo = mix(albedo, vec3<f32>(0.95, 0.72, 0.08), edge_rail * 0.9);

    let N = normalize(in.world_normal);
    var sun_dir = vec3<f32>(0.0, 1.0, 0.0);
    var direct_light = vec3<f32>(0.0);
    if (lights.n_directional_lights > 0u) {
        let d_light = lights.directional_lights[0u];
        sun_dir = d_light.direction_to_light.xyz;
        direct_light = albedo * 0.31830989 * max(dot(N, sun_dir), 0.0) * d_light.color.rgb;
    }
    let indirect_light = albedo * (lights.ambient_color.rgb * 0.45);
    let emissive_chevron = u_belt.chevron_color.rgb * stripe * 0.14;

    var out_rgba = vec4<f32>(
        view.exposure * (direct_light + indirect_light) + emissive_chevron,
        1.0,
    );
    out_rgba = apply_unified_horizon_fog(in.world_position.xyz, out_rgba, sun_dir);
    return out_rgba;
}
