#import bevy_pbr::forward_io::VertexOutput
#import bevy_pbr::mesh_view_bindings::globals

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
    var col = mix(u_belt.base_color.rgb, u_belt.chevron_color.rgb, stripe * 0.85);
    col = mix(col, vec3<f32>(0.95, 0.72, 0.08), edge_rail * 0.9);
    return vec4<f32>(col, 1.0);
}
