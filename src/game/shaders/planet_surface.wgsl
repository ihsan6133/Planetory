#import bevy_pbr::{
    forward_io::{VertexOutput, FragmentOutput},
    mesh_view_bindings::{lights, view},
    mesh_view_types,
    shadows,
}
#import planetory::common_lighting::{
    hemisphere_ambient,
    apply_unified_horizon_fog,
}

struct TerrainUniform {
    sun_dir_ambient: vec4<f32>,
    planet_center_radius: vec4<f32>,
    // x = global smog, y = night glow boost, z = detail normal strength, w = sea level
    fx_params: vec4<f32>,
    // Warm earthy ground bounce ambient in lux (.rgb).
    ground_bounce_lux: vec4<f32>,
};

@group(#{MATERIAL_BIND_GROUP}) @binding(100)
var<uniform> u_terrain: TerrainUniform;

@group(#{MATERIAL_BIND_GROUP}) @binding(101)
var noise_normal_tex: texture_2d<f32>;

@group(#{MATERIAL_BIND_GROUP}) @binding(102)
var noise_normal_sampler: sampler;

@fragment
fn fragment(
    in: VertexOutput,
    @builtin(front_facing) is_front: bool,
) -> FragmentOutput {
    // Vertex color carries packed surface data: r = concrete mask, g = moisture, b = forest tint.
    let vert_data = in.color;
    let concrete_mask = clamp(vert_data.r, 0.0, 1.0);
    let moisture = clamp(vert_data.g, 0.0, 1.0);
    let forest_tint = clamp(vert_data.b, 0.0, 1.0);

    let scar = clamp(in.uv.x, 0.0, 1.0);
    let night_lights = clamp(in.uv.y, 0.0, 1.0);

    // Compute coordinates relative to planet center so triplanar patterns never swim on origin shift.
    let sphere_pos = in.world_position.xyz - u_terrain.planet_center_radius.xyz;
    let planet_radius = u_terrain.planet_center_radius.w;
    let sea_level = u_terrain.fx_params.w;
    let altitude = length(sphere_pos) - planet_radius;
    let radial_up = normalize(sphere_pos);

    // Ensure geometric surface normal strictly points outward away from planet center.
    var geom_normal = normalize(in.world_normal);
    if (dot(geom_normal, radial_up) < 0.0) {
        geom_normal = -geom_normal;
    }
    let slope_cos = clamp(dot(geom_normal, radial_up), 0.0, 1.0);
    let slope_deg = acos(slope_cos) * 57.2957795;

    // Sharpened triplanar axis weights, dropping negligible (<3%) axes via explicit gradients.
    let n_abs = abs(geom_normal);
    let w_pow = pow(n_abs, vec3<f32>(4.0));
    let raw_tw = w_pow / max(w_pow.x + w_pow.y + w_pow.z, 1e-5);
    let cull_tw = vec3<f32>(
        select(0.0, raw_tw.x, raw_tw.x > 0.03),
        select(0.0, raw_tw.y, raw_tw.y > 0.03),
        select(0.0, raw_tw.z, raw_tw.z > 0.03),
    );
    let tri_w = cull_tw / max(cull_tw.x + cull_tw.y + cull_tw.z, 1e-5);

    // Pre-baked 256x256 tileable procedural noise + tangent slope lookup across two rotated
    // incommensurable scales, with uniform derivatives so inactive axes skip texture fetches.
    let uv_x = sphere_pos.yz;
    let uv_y = sphere_pos.xz;
    let uv_z = sphere_pos.xy;
    let rot_uv = mat2x2<f32>(0.80, -0.60, 0.60, 0.80);

    let m_uv_x = uv_x * 0.031;
    let m_uv_y = uv_y * 0.031;
    let m_uv_z = uv_z * 0.031;
    let d_off = vec2<f32>(0.37, 0.71);
    let d_uv_x = (rot_uv * uv_x) * 0.17 + d_off;
    let d_uv_y = (rot_uv * uv_y) * 0.17 + d_off;
    let d_uv_z = (rot_uv * uv_z) * 0.17 + d_off;

    let ddx_mx = dpdx(m_uv_x);
    let ddy_mx = dpdy(m_uv_x);
    let ddx_my = dpdx(m_uv_y);
    let ddy_my = dpdy(m_uv_y);
    let ddx_mz = dpdx(m_uv_z);
    let ddy_mz = dpdy(m_uv_z);
    let ddx_dx = dpdx(d_uv_x);
    let ddy_dx = dpdy(d_uv_x);
    let ddx_dy = dpdx(d_uv_y);
    let ddy_dy = dpdy(d_uv_y);
    let ddx_dz = dpdx(d_uv_z);
    let ddy_dz = dpdy(d_uv_z);

    let cam_dist = length(view.world_position.xyz - in.world_position.xyz);
    let fetch_detail = cam_dist < 240.0;

    var m_x = vec4<f32>(0.5, 0.5, 0.5, 0.5);
    var m_y = vec4<f32>(0.5, 0.5, 0.5, 0.5);
    var m_z = vec4<f32>(0.5, 0.5, 0.5, 0.5);
    var d_x = vec4<f32>(0.5, 0.5, 0.5, 0.5);
    var d_y = vec4<f32>(0.5, 0.5, 0.5, 0.5);
    var d_z = vec4<f32>(0.5, 0.5, 0.5, 0.5);

    if (tri_w.x > 0.0) {
        m_x = textureSampleGrad(noise_normal_tex, noise_normal_sampler, m_uv_x, ddx_mx, ddy_mx);
        if (fetch_detail) {
            d_x = textureSampleGrad(noise_normal_tex, noise_normal_sampler, d_uv_x, ddx_dx, ddy_dx);
        } else {
            d_x = m_x;
        }
    }
    if (tri_w.y > 0.0) {
        m_y = textureSampleGrad(noise_normal_tex, noise_normal_sampler, m_uv_y, ddx_my, ddy_my);
        if (fetch_detail) {
            d_y = textureSampleGrad(noise_normal_tex, noise_normal_sampler, d_uv_y, ddx_dy, ddy_dy);
        } else {
            d_y = m_y;
        }
    }
    if (tri_w.z > 0.0) {
        m_z = textureSampleGrad(noise_normal_tex, noise_normal_sampler, m_uv_z, ddx_mz, ddy_mz);
        if (fetch_detail) {
            d_z = textureSampleGrad(noise_normal_tex, noise_normal_sampler, d_uv_z, ddx_dz, ddy_dz);
        } else {
            d_z = m_z;
        }
    }

    let macro_sample = m_x * tri_w.x + m_y * tri_w.y + m_z * tri_w.z;
    let detail_sample = d_x * tri_w.x + d_y * tri_w.y + d_z * tri_w.z;

    let macro_val = macro_sample.r;
    let mid_val = mix(macro_sample.g, detail_sample.r, 0.55);
    let micro_val = detail_sample.g;

    // Per-fragment smoothstep + noise-broken slope/altitude blending (zero sawtooth triangle edges).
    let slope_noise_breakup = (mid_val - 0.5) * 12.0 + (micro_val - 0.5) * 6.0;
    let slope_rock = smoothstep(28.0, 38.0, slope_deg + slope_noise_breakup);

    let alt_noise_breakup = (macro_val - 0.5) * 9.0 + (mid_val - 0.5) * 4.0;
    let alt_rock = smoothstep(48.0, 66.0, altitude + alt_noise_breakup);
    let rock_mask = clamp(max(slope_rock, alt_rock), 0.0, 1.0);

    // Restrict sandy shoreline strictly within +3.0m above sea level (leaves hills lush/earthy).
    let shore_limit = min(
        sea_level + 2.25 + clamp((mid_val - 0.5) * 0.9 + (micro_val - 0.5) * 0.4, -0.55, 0.70),
        sea_level + 2.95,
    );
    let shore_band = 1.0 - smoothstep(sea_level + 0.05, shore_limit, altitude);
    let shore_w = clamp(shore_band * (1.0 - rock_mask * 0.85), 0.0, 1.0);
    let rock_w = clamp(rock_mask * (1.0 - shore_w * 0.15), 0.0, 1.0);

    let land_rem = max(1.0 - rock_w - shore_w, 0.0);
    let dryness = 1.0 - moisture;
    let soil_patch = smoothstep(0.34, 0.72, macro_val * 0.68 + mid_val * 0.32);
    let dirt_frac = clamp(soil_patch * 0.48 + dryness * 0.22 + scar * 0.65, 0.0, 0.85);
    let dirt_w = land_rem * dirt_frac;
    let grass_w = max(land_rem - dirt_w, 0.0);

    // 1. Vibrant Linear-Space Stylized Grass (authored directly in linear space, no double-gamma).
    let grass_lush = vec3<f32>(0.07, 0.23, 0.045);
    let grass_warm = vec3<f32>(0.17, 0.28, 0.055);
    let grass_moss = vec3<f32>(0.05, 0.15, 0.035);
    let meadow_mix = clamp(moisture * 0.65 + detail_sample.r * 0.45 - 0.10, 0.0, 1.0);
    var grass_col = mix(grass_warm, grass_lush, smoothstep(0.22, 0.78, meadow_mix));
    grass_col = mix(
        grass_col,
        grass_moss,
        clamp(forest_tint * 0.45 + (1.0 - mid_val) * 0.36, 0.0, 0.75),
    );
    grass_col *= 0.72 + 0.38 * mid_val + 0.22 * (micro_val - 0.5);

    // 2. Stratified Cliff Rock (direct linear slate & warm sandstone tones + alpine snow caps).
    let strata = 0.5 + 0.5 * sin(altitude * 2.2 + mid_val * 5.0 + macro_val * 2.8);
    let rock_slate = vec3<f32>(0.15, 0.15, 0.17);
    let rock_ochre = vec3<f32>(0.23, 0.18, 0.13);
    let rock_snow = vec3<f32>(0.62, 0.66, 0.72);
    var rock_col = mix(rock_slate, rock_ochre, strata * 0.65);
    rock_col *= 0.74 + 0.42 * micro_val;
    let snow_cap = smoothstep(66.0, 86.0, altitude) * smoothstep(28.0, 5.0, slope_deg);
    rock_col = mix(rock_col, rock_snow, snow_cap * 0.82);

    // 3. Sandy / Wet Shoreline (within +3m of water, linear space).
    let wetness = 1.0 - smoothstep(sea_level - 0.5, sea_level + 1.4, altitude);
    let dry_sand = vec3<f32>(0.38, 0.33, 0.22) * (0.84 + 0.28 * micro_val);
    let wet_sand = vec3<f32>(0.16, 0.14, 0.09) * (0.86 + 0.22 * mid_val);
    let shore_col = mix(dry_sand, wet_sand, wetness);

    // 4. Dirt / Earthy Soil Patches (linear space).
    let dirt_light = vec3<f32>(0.20, 0.15, 0.08);
    let dirt_dark = vec3<f32>(0.11, 0.08, 0.04);
    let dirt_col = mix(dirt_dark, dirt_light, mid_val) * (0.80 + 0.34 * micro_val);

    var albedo = grass_col * grass_w + rock_col * rock_w + shore_col * shore_w + dirt_col * dirt_w;

    // Industrial smog scar & concrete foundation pad overlay.
    let smog_tint = vec3<f32>(0.13, 0.11, 0.09);
    albedo = mix(albedo, smog_tint, scar * 0.40);
    let concrete_col = vec3<f32>(0.24, 0.25, 0.27) * (0.90 + 0.16 * micro_val);
    albedo = mix(albedo, concrete_col, concrete_mask);

    // Triplanar normal perturbation + cavity AO directly from pre-baked noise/normal channels
    // (rotates detail slope back into plane coords; never flips normals inward).
    let m_s_x = m_x.ba * 2.0 - vec2<f32>(1.0);
    let m_s_y = m_y.ba * 2.0 - vec2<f32>(1.0);
    let m_s_z = m_z.ba * 2.0 - vec2<f32>(1.0);
    let d_s_x = transpose(rot_uv) * (d_x.ba * 2.0 - vec2<f32>(1.0));
    let d_s_y = transpose(rot_uv) * (d_y.ba * 2.0 - vec2<f32>(1.0));
    let d_s_z = transpose(rot_uv) * (d_z.ba * 2.0 - vec2<f32>(1.0));

    let slope_x = mix(m_s_x, d_s_x, 0.72);
    let slope_y = mix(m_s_y, d_s_y, 0.72);
    let slope_z = mix(m_s_z, d_s_z, 0.72);

    let raw_grad = vec3<f32>(0.0, slope_x.x, slope_x.y) * tri_w.x
        + vec3<f32>(slope_y.x, 0.0, slope_y.y) * tri_w.y
        + vec3<f32>(slope_z.x, slope_z.y, 0.0) * tri_w.z;
    let tangent_grad_unclamped = raw_grad - geom_normal * dot(raw_grad, geom_normal);
    let tg_len = length(tangent_grad_unclamped);
    let tangent_grad = tangent_grad_unclamped / max(tg_len, 1.0);

    let bump_strength = (0.18 * grass_w + 0.22 * dirt_w + 0.72 * rock_w + 0.16 * shore_w)
        * (1.0 - concrete_mask * 0.72)
        * (1.0 - smoothstep(140.0, 480.0, cam_dist));
    var perturbed_n = normalize(geom_normal - tangent_grad * bump_strength);
    if (dot(perturbed_n, radial_up) <= 0.05) {
        perturbed_n = geom_normal;
    }

    let valley_ao = smoothstep(0.18, 0.72, mix(macro_val, detail_sample.r, 0.45));
    let crack_groove = 1.0 - abs(micro_val * 2.0 - 1.0);
    let rock_crack_ao = 1.0 - smoothstep(0.65, 0.96, crack_groove) * rock_w * 0.22;
    let grass_pocket_ao = 1.0 - smoothstep(0.65, 0.25, mid_val) * grass_w * 0.10;
    let cavity_ao = clamp(mix(0.78, 1.0, valley_ao) * rock_crack_ao * grass_pocket_ao, 0.75, 1.0);

    // Material-dependent PBR roughness & zero grass/dirt specular (eliminates plastic/wet sheen).
    let grain = clamp(0.5 * micro_val + 0.5 * mid_val, 0.0, 1.0);
    let grass_rough = mix(0.93, 0.99, grain);
    let dirt_rough = mix(0.92, 0.98, clamp(0.6 * micro_val + 0.4 * (1.0 - mid_val), 0.0, 1.0));
    let rock_rough = mix(0.76, 0.90, clamp(0.55 * strata + 0.45 * micro_val, 0.0, 1.0));
    let shore_wet_rough = mix(0.28, 0.44, micro_val);
    let shore_dry_rough = mix(0.84, 0.92, micro_val);
    let shore_rough = mix(shore_dry_rough, shore_wet_rough, wetness);

    var roughness = grass_rough * grass_w + rock_rough * rock_w + shore_rough * shore_w + dirt_rough * dirt_w;
    roughness = clamp(mix(roughness, 0.88, concrete_mask), 0.25, 1.0);

    // Strictly matte (0.0 specular) on grass & dry soil; keep mineral/wetness sheen on rock, wet sand, and concrete.
    let spec_mask = clamp(rock_w * 0.35 + shore_w * wetness * 0.75 + concrete_mask * 0.25, 0.0, 1.0);
    let shore_refl = mix(0.18, 0.48, wetness);
    var reflectance = 0.28 * rock_w + shore_refl * shore_w;
    reflectance = mix(reflectance, 0.32, concrete_mask);

    // Lean terrain PBR shading matching Bevy Exposure::BLENDER, DirectionalLight shadows,
    // sky/earth hemisphere ambient fill, and unified horizon distance fog.
    let diffuse_col = albedo * mix(0.84, 1.0, cavity_ao);
    let V = normalize(view.world_position.xyz - in.world_position.xyz);
    let view_z = dot(
        vec4<f32>(
            view.view_from_world[0].z,
            view.view_from_world[1].z,
            view.view_from_world[2].z,
            view.view_from_world[3].z,
        ),
        in.world_position,
    );

    let sky_amb_lux = lights.ambient_color.rgb * 0.45;
    let bounce_lux = u_terrain.ground_bounce_lux.rgb * 0.45;
    let hemi_lux = hemisphere_ambient(perturbed_n, radial_up, sky_amb_lux, bounce_lux);
    let indirect_light = diffuse_col * cavity_ao * hemi_lux;
    var direct_light = vec3<f32>(0.0);

    if (lights.n_directional_lights > 0u) {
        let d_light = lights.directional_lights[0u];
        let L = d_light.direction_to_light.xyz;
        let NdotL = max(dot(perturbed_n, L), 0.0);
        var shadow = 1.0;
        if ((d_light.flags & mesh_view_types::DIRECTIONAL_LIGHT_FLAGS_SHADOWS_ENABLED_BIT) != 0u) {
            shadow = shadows::fetch_directional_shadow(0u, in.world_position, geom_normal, view_z);
        }
        let alpha = max(roughness * roughness, 0.08);
        let H = normalize(L + V);
        let NdotH = max(dot(perturbed_n, H), 0.0);
        let spec_pow = clamp(2.0 / (alpha * alpha) - 2.0, 2.0, 64.0);
        let F0 = 0.16 * reflectance * reflectance;
        let spec_brdf = F0 * ((spec_pow + 8.0) / 25.132741) * pow(NdotH, spec_pow) * spec_mask;
        direct_light = (diffuse_col * 0.31830989 + vec3<f32>(spec_brdf))
            * NdotL
            * d_light.color.rgb
            * shadow;
    }

    let sun_dir = normalize(u_terrain.sun_dir_ambient.xyz);
    let ndl = dot(radial_up, sun_dir);
    let night_mask = smoothstep(0.12, -0.25, ndl);
    let amber_glow = vec3<f32>(0.95, 0.32, 0.03)
        * night_lights
        * night_mask
        * u_terrain.fx_params.y;

    var out_rgba = vec4<f32>(
        view.exposure * (direct_light + indirect_light + amber_glow),
        1.0,
    );
    out_rgba = apply_unified_horizon_fog(in.world_position.xyz, out_rgba, sun_dir);

    var out: FragmentOutput;
    out.color = out_rgba;
    return out;
}
