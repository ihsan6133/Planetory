#import bevy_pbr::{
    pbr_fragment::pbr_input_from_standard_material,
    pbr_functions::{apply_pbr_lighting, main_pass_post_lighting_processing},
    forward_io::{VertexOutput, FragmentOutput},
}

struct TerrainUniform {
    sun_dir_ambient: vec4<f32>,
    planet_center_radius: vec4<f32>,
    // x = global smog, y = night glow boost, z = detail normal strength, w = sea level
    fx_params: vec4<f32>,
};

@group(#{MATERIAL_BIND_GROUP}) @binding(100)
var<uniform> u_terrain: TerrainUniform;

fn hash21(p: vec2<f32>) -> f32 {
    let h = dot(p, vec2<f32>(127.1, 311.7));
    return fract(sin(h) * 43758.5453123);
}

// Quintic value noise returning (value, d/dx, d/dy) for smooth analytical surface bump mapping.
fn noise2_grad(p: vec2<f32>) -> vec3<f32> {
    let i = floor(p);
    let f = fract(p);

    let u = f * f * f * (f * (f * 6.0 - 15.0) + 10.0);
    let du = 30.0 * f * f * (f * (f - 2.0) + 1.0);

    let a = hash21(i + vec2<f32>(0.0, 0.0));
    let b = hash21(i + vec2<f32>(1.0, 0.0));
    let c = hash21(i + vec2<f32>(0.0, 1.0));
    let d = hash21(i + vec2<f32>(1.0, 1.0));

    let k0 = a;
    let k1 = b - a;
    let k2 = c - a;
    let k3 = a - b - c + d;

    let val = k0 + k1 * u.x + k2 * u.y + k3 * u.x * u.y;
    let dx = (k1 + k3 * u.y) * du.x;
    let dy = (k2 + k3 * u.x) * du.y;
    return vec3<f32>(val, dx, dy);
}

// Non-repeating rotated 3-octave FBM returning (value [0..1], grad.x, grad.y).
fn fbm2_grad(p: vec2<f32>) -> vec3<f32> {
    let rot = mat2x2<f32>(0.80, -0.60, 0.60, 0.80);
    var acc = vec3<f32>(0.0);
    var amp = 0.54;
    var q = p;

    let n0 = noise2_grad(q);
    acc += vec3<f32>(n0.x * amp, n0.y * amp, n0.z * amp);

    q = (rot * q) * 2.13 + vec2<f32>(17.3, 9.2);
    amp *= 0.5;
    let n1 = noise2_grad(q);
    let g1 = transpose(rot) * n1.yz;
    acc += vec3<f32>(n1.x * amp, g1.x * amp * 2.13, g1.y * amp * 2.13);

    q = (rot * q) * 2.17 + vec2<f32>(5.9, 23.1);
    amp *= 0.5;
    let n2 = noise2_grad(q);
    let g2 = transpose(rot) * (transpose(rot) * n2.yz);
    acc += vec3<f32>(n2.x * amp, g2.x * amp * 4.62, g2.y * amp * 4.62);

    return acc;
}

@fragment
fn fragment(
    in: VertexOutput,
    @builtin(front_facing) is_front: bool,
) -> FragmentOutput {
    var pbr_input = pbr_input_from_standard_material(in, is_front);

    // Vertex color carries packed surface data: r = concrete mask, g = moisture, b = forest tint.
    let vert_data = pbr_input.material.base_color;
    let concrete_mask = clamp(vert_data.r, 0.0, 1.0);
    let moisture = clamp(vert_data.g, 0.0, 1.0);
    let forest_tint = clamp(vert_data.b, 0.0, 1.0);

    let scar = clamp(in.uv.x, 0.0, 1.0);
    let night_lights = clamp(in.uv.y, 0.0, 1.0);

    // Compute coordinates relative to the planet center so triplanar patterns never swim on origin shift.
    let sphere_pos = in.world_position.xyz - u_terrain.planet_center_radius.xyz;
    let planet_radius = u_terrain.planet_center_radius.w;
    let sea_level = u_terrain.fx_params.w;
    let altitude = length(sphere_pos) - planet_radius;
    let radial_up = normalize(sphere_pos);

    let geom_normal = normalize(in.world_normal);
    let slope_cos = clamp(dot(geom_normal, radial_up), 0.0, 1.0);
    let slope_deg = acos(slope_cos) * 57.2957795;

    // Sharpened triplanar axis weights.
    let n_abs = abs(geom_normal);
    let w_pow = pow(n_abs, vec3<f32>(4.0));
    let tri_w = w_pow / max(w_pow.x + w_pow.y + w_pow.z, 1e-5);

    // Triplanar projections across 3 incommensurable frequency scales (macro ~18m, mid ~2.3m, micro ~0.3m).
    let uv_x = sphere_pos.yz;
    let uv_y = sphere_pos.xz;
    let uv_z = sphere_pos.xy;

    let macro_x = noise2_grad(uv_x * 0.055);
    let macro_y = noise2_grad(uv_y * 0.055);
    let macro_z = noise2_grad(uv_z * 0.055);
    let macro_val = macro_x.x * tri_w.x + macro_y.x * tri_w.y + macro_z.x * tri_w.z;

    let mid_x = fbm2_grad(uv_x * 0.43);
    let mid_y = fbm2_grad(uv_y * 0.43);
    let mid_z = fbm2_grad(uv_z * 0.43);
    let mid_val = mid_x.x * tri_w.x + mid_y.x * tri_w.y + mid_z.x * tri_w.z;

    let micro_x = noise2_grad(uv_x * 3.17);
    let micro_y = noise2_grad(uv_y * 3.17);
    let micro_z = noise2_grad(uv_z * 3.17);
    let micro_val = micro_x.x * tri_w.x + micro_y.x * tri_w.y + micro_z.x * tri_w.z;

    // 4-Surface Biome & Slope Weight Blending (sums to 1.0).
    let slope_rock = smoothstep(26.0, 36.0, slope_deg);
    let alt_rock = smoothstep(46.0, 64.0, altitude);
    let rock_mask = clamp(max(slope_rock, alt_rock), 0.0, 1.0);

    let shore_band = 1.0 - smoothstep(sea_level + 0.5, sea_level + 4.5, altitude);
    let shore_w = clamp(shore_band * (1.0 - rock_mask * 0.85), 0.0, 1.0);
    let rock_w = clamp(rock_mask * (1.0 - shore_w * 0.15), 0.0, 1.0);

    let land_rem = max(1.0 - rock_w - shore_w, 0.0);
    let dryness = 1.0 - moisture;
    let soil_patch = smoothstep(0.38, 0.78, macro_val);
    let dirt_frac = clamp(soil_patch * 0.55 + dryness * 0.25 + scar * 0.65, 0.0, 0.88);
    let dirt_w = land_rem * dirt_frac;
    let grass_w = max(land_rem - dirt_w, 0.0);

    // 1. Lush Stylized Grass (olive-emerald variation + tuft micro grain).
    let grass_lush = vec3<f32>(0.18, 0.44, 0.14);
    let grass_warm = vec3<f32>(0.34, 0.52, 0.17);
    let grass_deep = vec3<f32>(0.11, 0.30, 0.12);
    var grass_col = mix(grass_warm, grass_lush, smoothstep(0.25, 0.75, moisture));
    grass_col = mix(grass_col, grass_deep, forest_tint * 0.45);
    grass_col *= 0.84 + 0.28 * mid_val + 0.10 * (micro_val - 0.5);

    // 2. Stratified Cliff Rock (sedimentary strata lines along elevation + fracture detail).
    let strata = 0.5 + 0.5 * sin(altitude * 2.1 + mid_val * 5.2 + macro_val * 3.0);
    let rock_slate = vec3<f32>(0.29, 0.31, 0.34);
    let rock_ochre = vec3<f32>(0.45, 0.40, 0.35);
    let rock_snow = vec3<f32>(0.78, 0.81, 0.85);
    var rock_col = mix(rock_slate, rock_ochre, strata * 0.65);
    rock_col *= 0.78 + 0.36 * micro_val;
    let snow_cap = smoothstep(66.0, 86.0, altitude) * smoothstep(28.0, 5.0, slope_deg);
    rock_col = mix(rock_col, rock_snow, snow_cap * 0.85);

    // 3. Sandy / Wet Shoreline (rippled dry beach sand + glossy wet foreshore).
    let wetness = 1.0 - smoothstep(sea_level - 0.6, sea_level + 1.6, altitude);
    let dry_sand = vec3<f32>(0.76, 0.68, 0.46) * (0.90 + 0.18 * micro_val);
    let wet_sand = vec3<f32>(0.36, 0.33, 0.24) * (0.92 + 0.16 * mid_val);
    let shore_col = mix(dry_sand, wet_sand, wetness);

    // 4. Dirt / Soil Variation Patches (loam + small pebble grain).
    let dirt_light = vec3<f32>(0.46, 0.34, 0.21);
    let dirt_dark = vec3<f32>(0.28, 0.21, 0.14);
    let dirt_col = mix(dirt_dark, dirt_light, mid_val) * (0.86 + 0.26 * micro_val);

    var albedo = grass_col * grass_w + rock_col * rock_w + shore_col * shore_w + dirt_col * dirt_w;

    // Industrial smog scar & concrete foundation pad overlay.
    let smog_tint = vec3<f32>(0.38, 0.35, 0.31);
    albedo = mix(albedo, smog_tint, scar * 0.42);
    let concrete_col = vec3<f32>(0.54, 0.56, 0.58) * (0.92 + 0.14 * micro_val);
    albedo = mix(albedo, concrete_col, concrete_mask);

    // Material-dependent PBR roughness (matte grass ~0.85, rock ~0.75, wet shore ~0.35, dirt ~0.90).
    let shore_rough = mix(0.78, 0.35, wetness);
    var roughness = 0.85 * grass_w + 0.75 * rock_w + shore_rough * shore_w + 0.90 * dirt_w;
    roughness = mix(roughness, 0.82, concrete_mask);

    // Triplanar procedural normal perturbation projected back into world space.
    let gx = mid_x.yz * 0.55 + micro_x.yz * 0.45;
    let gy = mid_y.yz * 0.55 + micro_y.yz * 0.45;
    let gz = mid_z.yz * 0.55 + micro_z.yz * 0.45;

    let grad_x_world = vec3<f32>(0.0, gx.x, gx.y) * tri_w.x;
    let grad_y_world = vec3<f32>(gy.x, 0.0, gy.y) * tri_w.y;
    let grad_z_world = vec3<f32>(gz.x, gz.y, 0.0) * tri_w.z;
    let raw_grad = grad_x_world + grad_y_world + grad_z_world;
    // Project gradient onto the surface tangent plane so perturbation stays crisp and bounded.
    let tangent_grad = raw_grad - geom_normal * dot(raw_grad, geom_normal);
    let bump_amp = u_terrain.fx_params.z * (0.22 + 0.55 * rock_w + 0.25 * dirt_w) * (1.0 - concrete_mask * 0.7);
    let perturbed_n = normalize(geom_normal - tangent_grad * bump_amp);

    pbr_input.material.base_color = vec4<f32>(albedo, 1.0);
    pbr_input.material.perceptual_roughness = clamp(roughness, 0.25, 0.96);
    pbr_input.material.metallic = 0.02 * rock_w + 0.04 * concrete_mask;
    pbr_input.N = perturbed_n;

    // Night-side amber industrial glow (smelters, beacons, illuminated hubs).
    let ndl = dot(radial_up, normalize(u_terrain.sun_dir_ambient.xyz));
    let night_mask = smoothstep(0.12, -0.25, ndl);
    let amber_glow = vec3<f32>(1.0, 0.52, 0.12) * night_lights * night_mask * u_terrain.fx_params.y;
    pbr_input.material.emissive = vec4<f32>(amber_glow, 1.0);

    var out: FragmentOutput;
    out.color = apply_pbr_lighting(pbr_input);
    out.color = main_pass_post_lighting_processing(pbr_input, out.color);
    return out;
}
