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

struct StylizedPropUniform {
    // linear base color albedo (.rgb), .a = roughness [0..1]
    base_color_roughness: vec4<f32>,
    // linear emissive glow (.rgb), .a = metallic [0..1]
    emissive_metallic: vec4<f32>,
    // xyz = sun unit direction, w = mode (0.0 = standard prop/rock/building, 1.0 = foliage wrap/gradient)
    sun_dir_mode: vec4<f32>,
    // xyz = planet center in local floating-origin space, w = gradient strength (0 = none, ~1 = full)
    planet_center_grad: vec4<f32>,
    // rgb = warm earthy ground bounce ambient in lux
    ground_bounce_lux: vec4<f32>,
};

@group(#{MATERIAL_BIND_GROUP}) @binding(0)
var<uniform> u_prop: StylizedPropUniform;

@fragment
fn fragment(
    in: VertexOutput,
    @builtin(front_facing) is_front: bool,
) -> FragmentOutput {
    let planet_center = u_prop.planet_center_grad.xyz;
    let radial_up = normalize(in.world_position.xyz - planet_center);
    let sun_dir = normalize(u_prop.sun_dir_mode.xyz);
    let is_foliage = u_prop.sun_dir_mode.w > 0.5;
    let grad_strength = clamp(u_prop.planet_center_grad.w, 0.0, 1.0);

    var N = normalize(in.world_normal);
    if (!is_front) {
        N = -N;
    }

    var base_col = u_prop.base_color_roughness.rgb;
#ifdef VERTEX_COLORS
    base_col *= in.color.rgb;
#endif

    // Local height normalized into [0, 1] inside Mesh::ATTRIBUTE_UV_0.y:
    // darkens canopy/prop bases (~0.65x) and lifts tips (~1.15x) to fake soft canopy AO.
    var h_t = 0.7;
#ifdef VERTEX_UVS_A
    h_t = clamp(in.uv.y, 0.0, 1.0);
#endif
    let vert_grad = mix(0.65, 1.15, smoothstep(0.0, 1.0, h_t));
    let prop_grad = mix(0.84, 1.08, smoothstep(0.0, 1.0, h_t));
    let height_ao = mix(1.0, select(prop_grad, vert_grad, is_foliage), grad_strength);
    let albedo = base_col * height_ao;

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
    let bounce_lux = u_prop.ground_bounce_lux.rgb * 0.45;
    let hemi_lux = hemisphere_ambient(N, radial_up, sky_amb_lux, bounce_lux);

    var indirect_light = vec3<f32>(0.0);
    var direct_light = vec3<f32>(0.0);
    var rim_light = vec3<f32>(0.0);

    if (is_foliage) {
        // Cool blue-green foliage shadow fill blended with hemispherical ground bounce.
        let shadow_tint = mix(vec3<f32>(0.42, 0.56, 0.62), vec3<f32>(0.85, 0.90, 0.72), smoothstep(0.0, 1.0, h_t));
        indirect_light = albedo * hemi_lux * shadow_tint;
    } else {
        let metallic = clamp(u_prop.emissive_metallic.a, 0.0, 1.0);
        indirect_light = albedo * (1.0 - metallic * 0.65) * hemi_lux;
    }

    // Soft upward/height-weighted Fresnel rim scaled by material rim weight (.w in ground_bounce_lux),
    // preventing flat undersides and ground-normal grass tufts from glowing bright white at grazing angles.
    let rim_mask = clamp(u_prop.ground_bounce_lux.w, 0.0, 1.0);
    let upward_mask = smoothstep(-0.12, 0.30, dot(N, radial_up));

    if (lights.n_directional_lights > 0u) {
        let d_light = lights.directional_lights[0u];
        let L = d_light.direction_to_light.xyz;
        var shadow = 1.0;
        if ((d_light.flags & mesh_view_types::DIRECTIONAL_LIGHT_FLAGS_SHADOWS_ENABLED_BIT) != 0u) {
            shadow = shadows::fetch_directional_shadow(0u, in.world_position, N, view_z);
        }

        if (is_foliage) {
            // Wrapped half-Lambert diffuse lighting: pow(dot(N, L) * 0.5 + 0.5, 2.0)
            // shifting cool blue-green in shadows to warm yellow-green on lit canopy faces.
            let raw_ndl = dot(N, L);
            let wrap = pow(clamp(raw_ndl * 0.5 + 0.5, 0.0, 1.0), 2.0);
            let wrap_shaded = mix(wrap * 0.28, wrap, shadow);
            let cool_shadow = vec3<f32>(0.54, 0.78, 0.88);
            let warm_lit = vec3<f32>(1.14, 1.08, 0.76);
            let foliage_tint = mix(cool_shadow, warm_lit, wrap_shaded);
            direct_light = albedo * foliage_tint * 0.31830989 * wrap_shaded * d_light.color.rgb;

            // Soft foliage-tinted Fresnel rim highlight scaled by sun elevation/intensity & canopy top height.
            let sun_up = smoothstep(-0.08, 0.30, dot(radial_up, sun_dir));
            let rim = pow(1.0 - max(dot(N, V), 0.0), 3.5);
            let tip_weight = mix(0.25, 1.0, smoothstep(0.15, 0.85, h_t));
            let rim_tint = mix(albedo * 1.4, vec3<f32>(0.62, 0.78, 0.36), 0.45);
            rim_light = rim_tint
                * rim
                * (0.065 * rim_mask * upward_mask * tip_weight)
                * (0.35 + 0.65 * shadow)
                * sun_up
                * d_light.color.rgb;
        } else {
            let NdotL = max(dot(N, L), 0.0);
            let metallic = clamp(u_prop.emissive_metallic.a, 0.0, 1.0);
            let rough = clamp(u_prop.base_color_roughness.a, 0.08, 1.0);
            let diffuse_col = albedo * (1.0 - metallic);
            let F0 = mix(vec3<f32>(0.04), albedo, metallic);

            let H = normalize(L + V);
            let NdotH = max(dot(N, H), 0.0);
            let alpha = rough * rough;
            let spec_pow = clamp(2.0 / max(alpha * alpha, 0.015) - 2.0, 2.0, 96.0);
            let spec_brdf = F0 * ((spec_pow + 8.0) / 25.132741) * pow(NdotH, spec_pow);

            direct_light = (diffuse_col * 0.31830989 + spec_brdf)
                * NdotL
                * d_light.color.rgb
                * shadow;

            // Subtle crisp Fresnel edge lift on rocks/machinery when sunlit.
            let sun_up = smoothstep(-0.08, 0.30, dot(radial_up, sun_dir));
            let rim = pow(1.0 - max(dot(N, V), 0.0), 3.5);
            rim_light = albedo
                * rim
                * (0.045 * rim_mask * upward_mask)
                * (0.25 + 0.75 * shadow)
                * sun_up
                * d_light.color.rgb;
        }
    }

    let exposed_hdr = view.exposure * (direct_light + indirect_light + rim_light)
        + u_prop.emissive_metallic.rgb;
    var out_rgba = vec4<f32>(exposed_hdr, 1.0);
    out_rgba = apply_unified_horizon_fog(in.world_position.xyz, out_rgba, sun_dir);

    var out: FragmentOutput;
    out.color = out_rgba;
    return out;
}
