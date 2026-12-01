//! Spherical cube-sphere terrain mesh generation with analytical seamless normals,
//! 3-tier LOD streaming, triplanar PBR material integration, instanced ground clutter,
//! ocean sphere, atmospheric scattering shell, and deep-space starfield.

use std::collections::{HashMap, HashSet};

use bevy::{
    asset::RenderAssetUsages,
    camera::visibility::VisibilityRange,
    ecs::system::SystemParam,
    mesh::{Indices, PrimitiveTopology},
    pbr::ExtendedMaterial,
    prelude::*,
};
use glam::{DQuat, DVec3};
use planetory_sim::{
    Biome, ChunkDelta, ChunkId, WorldGenerator, compute_terrain_surface_weights,
    great_circle_distance, surface_orientation,
};

use super::materials::{
    AtmosphereMaterial, AtmosphereUniform, OceanUniform, OceanWaterMaterial, PlanetTerrainMaterial,
    TerrainExtension, TerrainUniform,
};
use super::state::{FloatingOriginRes, SimWorldRes, WorldPos64};

/// Tracks active 3-tier LOD terrain chunks, instanced clutter roots, and planetary material handles.
#[derive(Resource)]
pub struct PlanetRenderHandles {
    pub surface_mat: Handle<PlanetTerrainMaterial>,
    pub atmo_mat: Handle<AtmosphereMaterial>,
    pub ocean_mat: Handle<OceanWaterMaterial>,
    pub grass_tuft_mesh: Handle<Mesh>,
    pub grass_tuft_mat: Handle<StandardMaterial>,
    pub pebble_mesh: Handle<Mesh>,
    pub pebble_mat: Handle<StandardMaterial>,
    pub coarse_chunks: HashMap<ChunkId, Entity>,
    pub mid_chunks: HashMap<ChunkId, Entity>,
    pub near_chunks: HashMap<ChunkId, Entity>,
    /// Tracks `(foundation_count, anchor_entity)` per active near-player clutter chunk.
    pub clutter_chunks: HashMap<ChunkId, (usize, Entity)>,
}

/// Marker for planetary surface chunk meshes.
#[derive(Component)]
pub struct TerrainChunkMesh {
    pub chunk_id: ChunkId,
    pub subdivisions: usize,
}

/// Spawns the global coarse planetary sphere, ocean sphere, atmospheric shell, sun light, and starfield.
pub fn setup_planet_environment(
    mut commands: Commands,
    mut meshes: ResMut<Assets<Mesh>>,
    mut std_materials: ResMut<Assets<StandardMaterial>>,
    mut terrain_mats: ResMut<Assets<PlanetTerrainMaterial>>,
    mut atmo_mats: ResMut<Assets<AtmosphereMaterial>>,
    mut ocean_mats: ResMut<Assets<OceanWaterMaterial>>,
    sim: Res<SimWorldRes>,
) {
    let planet = &sim.world.config;
    let sun_dir = sim.world.sun_dir().as_vec3();

    let surface_mat = terrain_mats.add(ExtendedMaterial {
        base: StandardMaterial {
            base_color: Color::WHITE,
            perceptual_roughness: 0.85,
            metallic: 0.0,
            ..default()
        },
        extension: TerrainExtension {
            params: TerrainUniform {
                sun_dir_ambient: Vec4::new(sun_dir.x, sun_dir.y, sun_dir.z, 0.35),
                planet_center_radius: Vec4::new(0.0, 0.0, 0.0, planet.radius as f32),
                fx_params: Vec4::new(0.0, 1.35, 0.42, planet.sea_level as f32),
            },
        },
    });

    let atmo_mat = atmo_mats.add(AtmosphereMaterial {
        params: AtmosphereUniform {
            sun_dir_thickness: Vec4::new(
                sun_dir.x,
                sun_dir.y,
                sun_dir.z,
                planet.atmosphere_top as f32,
            ),
            planet_center_radius: Vec4::new(0.0, 0.0, 0.0, planet.radius as f32),
        },
    });

    let ocean_mat = ocean_mats.add(OceanWaterMaterial {
        params: OceanUniform {
            sun_dir_pollution: Vec4::new(sun_dir.x, sun_dir.y, sun_dir.z, 0.0),
            planet_center_radius: Vec4::new(0.0, 0.0, 0.0, planet.radius as f32),
        },
    });

    // Shared stylized low-poly clutter meshes & materials for GPU instancing on near chunks.
    let grass_tuft_mesh = meshes.add(build_grass_tuft_mesh());
    let grass_tuft_mat = std_materials.add(StandardMaterial {
        base_color: Color::WHITE,
        perceptual_roughness: 0.85,
        cull_mode: None,
        ..default()
    });
    let pebble_mesh = meshes.add(
        Sphere::new(0.24)
            .mesh()
            .ico(0)
            .unwrap_or_else(|_| Sphere::new(0.24).mesh().uv(6, 4)),
    );
    let pebble_mat = std_materials.add(StandardMaterial {
        base_color: Color::srgb(0.46, 0.45, 0.42),
        perceptual_roughness: 0.78,
        ..default()
    });

    // Spawn all 1,536 coarse orbital chunks covering the seamless 3D globe.
    let mut coarse_chunks = HashMap::new();
    for cid in ChunkId::all_chunks(planet.chunks_per_face) {
        let (mesh, center_world) =
            build_chunk_mesh(cid, 4, &sim.world.worldgen, sim.world.deltas.get(&cid), 0);
        let entity = commands
            .spawn((
                Mesh3d(meshes.add(mesh)),
                MeshMaterial3d(surface_mat.clone()),
                Transform::default(),
                WorldPos64 {
                    pos: center_world,
                    rot: DQuat::IDENTITY,
                },
                VisibilityRange {
                    start_margin: 460.0..540.0,
                    end_margin: 28000.0..30000.0,
                    use_aabb: false,
                },
                TerrainChunkMesh {
                    chunk_id: cid,
                    subdivisions: 4,
                },
            ))
            .id();
        coarse_chunks.insert(cid, entity);
    }

    // Ocean sphere centered at planet origin (0,0,0) in f64 world space.
    let ocean_mesh = meshes.add(
        Sphere::new(planet.radius as f32)
            .mesh()
            .ico(5)
            .unwrap_or_else(|_| Sphere::new(planet.radius as f32).mesh().uv(64, 32)),
    );
    commands.spawn((
        Mesh3d(ocean_mesh),
        MeshMaterial3d(ocean_mat.clone()),
        Transform::default(),
        WorldPos64 {
            pos: DVec3::ZERO,
            rot: DQuat::IDENTITY,
        },
    ));

    // Atmospheric scattering shell.
    let atmo_radius = (planet.radius + planet.atmosphere_top * 0.85) as f32;
    let atmo_mesh = meshes.add(
        Sphere::new(atmo_radius)
            .mesh()
            .ico(5)
            .unwrap_or_else(|_| Sphere::new(atmo_radius).mesh().uv(64, 32)),
    );
    commands.spawn((
        Mesh3d(atmo_mesh),
        MeshMaterial3d(atmo_mat.clone()),
        Transform::default(),
        WorldPos64 {
            pos: DVec3::ZERO,
            rot: DQuat::IDENTITY,
        },
    ));

    // Distant procedural starfield shell.
    let star_mesh = meshes.add(Sphere::new(14.0).mesh().uv(6, 4));
    let star_mat = std_materials.add(StandardMaterial {
        base_color: Color::WHITE,
        emissive: LinearRgba::new(2.2, 2.3, 2.6, 1.0),
        unlit: true,
        ..default()
    });
    let golden_angle = std::f64::consts::PI * (3.0 - 5.0_f64.sqrt());
    let star_shell_r = planet.radius + 9500.0;
    for i in 0..220 {
        let y = 1.0 - (i as f64 / 219.0) * 2.0;
        let r = (1.0 - y * y).sqrt();
        let theta = golden_angle * i as f64;
        let dir = DVec3::new(theta.cos() * r, y, theta.sin() * r);
        commands.spawn((
            Mesh3d(star_mesh.clone()),
            MeshMaterial3d(star_mat.clone()),
            Transform::default(),
            WorldPos64 {
                pos: dir * star_shell_r,
                rot: DQuat::IDENTITY,
            },
        ));
    }

    // Directional Sun light driving Bevy PBR terrain, clutter, and industrial silhouettes.
    commands.spawn((
        DirectionalLight {
            illuminance: 20_000.0,
            shadows_enabled: false,
            color: Color::srgb(1.0, 0.97, 0.91),
            ..default()
        },
        Transform::from_translation(sun_dir * 2000.0).looking_at(Vec3::ZERO, Vec3::Y),
    ));

    commands.insert_resource(PlanetRenderHandles {
        surface_mat,
        atmo_mat,
        ocean_mat,
        grass_tuft_mesh,
        grass_tuft_mat,
        pebble_mesh,
        pebble_mat,
        coarse_chunks,
        mid_chunks: HashMap::new(),
        near_chunks: HashMap::new(),
        clutter_chunks: HashMap::new(),
    });
}

/// Bundled planetary shader material asset handles for chunk & atmosphere updates.
#[derive(SystemParam)]
pub struct PlanetShaderMaterials<'w> {
    pub meshes: ResMut<'w, Assets<Mesh>>,
    pub terrain: ResMut<'w, Assets<PlanetTerrainMaterial>>,
    pub atmo: ResMut<'w, Assets<AtmosphereMaterial>>,
    pub ocean: ResMut<'w, Assets<OceanWaterMaterial>>,
}

/// Streams 3-tier terrain LODs (`32x32` near ring, `14x14` mid ring, `4x4` orbital),
/// scatters instanced grass/pebble clutter on active near chunks, rebuilds dirty scar chunks,
/// and updates planetary shader uniforms.
pub fn update_planet_chunks_and_shaders(
    mut commands: Commands,
    mut sim: ResMut<SimWorldRes>,
    origin: Res<FloatingOriginRes>,
    mut handles: ResMut<PlanetRenderHandles>,
    mut assets: PlanetShaderMaterials,
    mut q_sun: Query<&mut Transform, With<DirectionalLight>>,
    q_mesh_handles: Query<&Mesh3d>,
) {
    let planet = sim.world.config;
    let sun_dir = sim.world.sun_dir().as_vec3();
    let planet_center_local = origin.0.world_to_local(DVec3::ZERO);

    if let Some(mat) = assets.terrain.get_mut(&handles.surface_mat) {
        mat.extension.params.sun_dir_ambient = Vec4::new(sun_dir.x, sun_dir.y, sun_dir.z, 0.35);
        mat.extension.params.planet_center_radius = Vec4::new(
            planet_center_local.x,
            planet_center_local.y,
            planet_center_local.z,
            planet.radius as f32,
        );
        mat.extension.params.fx_params.w = planet.sea_level as f32;
    }
    if let Some(mat) = assets.atmo.get_mut(&handles.atmo_mat) {
        mat.params.sun_dir_thickness = Vec4::new(
            sun_dir.x,
            sun_dir.y,
            sun_dir.z,
            planet.atmosphere_top as f32,
        );
        mat.params.planet_center_radius = Vec4::new(
            planet_center_local.x,
            planet_center_local.y,
            planet_center_local.z,
            planet.radius as f32,
        );
    }
    if let Some(mat) = assets.ocean.get_mut(&handles.ocean_mat) {
        let local_chunk = ChunkId::from_dir(sim.world.player.dir, planet.chunks_per_face);
        let runoff = sim
            .world
            .deltas
            .get(&local_chunk)
            .map_or(0.0, |d| d.water_discoloration);
        mat.params.sun_dir_pollution = Vec4::new(sun_dir.x, sun_dir.y, sun_dir.z, runoff);
        mat.params.planet_center_radius = Vec4::new(
            planet_center_local.x,
            planet_center_local.y,
            planet_center_local.z,
            planet.radius as f32,
        );
    }

    for mut tf in &mut q_sun {
        *tf = Transform::from_translation(planet_center_local + sun_dir * 4000.0)
            .looking_at(planet_center_local, Vec3::Y);
    }

    // Count buildings per chunk for orbital night-side amber illumination intensity.
    let mut building_counts: HashMap<ChunkId, u32> = HashMap::new();
    for b in &sim.world.factory.buildings {
        *building_counts.entry(b.chunk_id).or_default() += 1;
    }

    // Stream mid-detail ring (14x14 within 560m) and high-resolution near ring (32x32 within 250m).
    let active_mid_ids: HashSet<ChunkId> =
        ChunkId::chunks_within_radius(sim.world.player.dir, 560.0, &planet)
            .into_iter()
            .collect();
    let active_near_ids: HashSet<ChunkId> =
        ChunkId::chunks_within_radius(sim.world.player.dir, 250.0, &planet)
            .into_iter()
            .collect();

    let h = &mut *handles;
    despawn_stale_chunks(&mut commands, &mut h.mid_chunks, &active_mid_ids);
    despawn_stale_chunks(&mut commands, &mut h.near_chunks, &active_near_ids);

    spawn_missing_lod_chunks(
        &mut commands,
        &mut assets.meshes,
        &h.surface_mat,
        &mut h.mid_chunks,
        &active_mid_ids,
        14,
        VisibilityRange {
            start_margin: 185.0..235.0,
            end_margin: 470.0..550.0,
            use_aabb: false,
        },
        &sim,
        &building_counts,
    );
    spawn_missing_lod_chunks(
        &mut commands,
        &mut assets.meshes,
        &h.surface_mat,
        &mut h.near_chunks,
        &active_near_ids,
        32,
        VisibilityRange {
            start_margin: 0.0..0.0,
            end_margin: 190.0..240.0,
            use_aabb: false,
        },
        &sim,
        &building_counts,
    );

    // Sync instanced grass tufts & surface pebbles on active near-player chunks (<= 185m).
    let active_clutter_ids: HashSet<ChunkId> =
        ChunkId::chunks_within_radius(sim.world.player.dir, 185.0, &planet)
            .into_iter()
            .collect();
    let stale_clutter: Vec<ChunkId> = handles
        .clutter_chunks
        .keys()
        .copied()
        .filter(|id| !active_clutter_ids.contains(id))
        .collect();
    for cid in stale_clutter {
        if let Some((_, ent)) = handles.clutter_chunks.remove(&cid) {
            commands.entity(ent).despawn();
        }
    }
    for &cid in &active_clutter_ids {
        let fnd_count = sim
            .world
            .deltas
            .get(&cid)
            .map_or(0, |d| d.foundations.len());
        let needs_spawn = match handles.clutter_chunks.get(&cid) {
            None => true,
            Some((prev_fnd, _)) => *prev_fnd != fnd_count,
        };
        if needs_spawn {
            if let Some((_, old_ent)) = handles.clutter_chunks.remove(&cid) {
                commands.entity(old_ent).despawn();
            }
            let ent = spawn_chunk_clutter(
                &mut commands,
                cid,
                &sim.world.worldgen,
                sim.world.deltas.get(&cid),
                &handles,
            );
            handles.clutter_chunks.insert(cid, (fnd_count, ent));
        }
    }

    // Rebuild any chunk meshes flagged dirty by environmental scars / tree clearing / foundations.
    let dirty_list: Vec<ChunkId> = sim.chunk_mesh_dirty.drain(..).collect();
    let unique_dirty: HashSet<ChunkId> = dirty_list.into_iter().collect();
    for cid in unique_dirty {
        let b_count = building_counts.get(&cid).copied().unwrap_or(0);
        for (map, subdiv) in [
            (&handles.coarse_chunks, 4usize),
            (&handles.mid_chunks, 14usize),
            (&handles.near_chunks, 32usize),
        ] {
            if let Some(&ent) = map.get(&cid)
                && let Ok(mesh_handle) = q_mesh_handles.get(ent)
            {
                let (new_mesh, _) = build_chunk_mesh(
                    cid,
                    subdiv,
                    &sim.world.worldgen,
                    sim.world.deltas.get(&cid),
                    b_count,
                );
                let _ = assets.meshes.insert(mesh_handle.0.id(), new_mesh);
            }
        }
    }
}

fn despawn_stale_chunks(
    commands: &mut Commands,
    chunk_map: &mut HashMap<ChunkId, Entity>,
    active: &HashSet<ChunkId>,
) {
    let stale: Vec<ChunkId> = chunk_map
        .keys()
        .copied()
        .filter(|id| !active.contains(id))
        .collect();
    for cid in stale {
        if let Some(ent) = chunk_map.remove(&cid) {
            commands.entity(ent).despawn();
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn spawn_missing_lod_chunks(
    commands: &mut Commands,
    meshes: &mut Assets<Mesh>,
    surface_mat: &Handle<PlanetTerrainMaterial>,
    chunk_map: &mut HashMap<ChunkId, Entity>,
    active: &HashSet<ChunkId>,
    subdivisions: usize,
    vis_range: VisibilityRange,
    sim: &SimWorldRes,
    building_counts: &HashMap<ChunkId, u32>,
) {
    for &cid in active {
        if chunk_map.contains_key(&cid) {
            continue;
        }
        let b_count = building_counts.get(&cid).copied().unwrap_or(0);
        let (mesh, center_world) = build_chunk_mesh(
            cid,
            subdivisions,
            &sim.world.worldgen,
            sim.world.deltas.get(&cid),
            b_count,
        );
        let ent = commands
            .spawn((
                Mesh3d(meshes.add(mesh)),
                MeshMaterial3d(surface_mat.clone()),
                Transform::default(),
                WorldPos64 {
                    pos: center_world,
                    rot: DQuat::IDENTITY,
                },
                vis_range.clone(),
                TerrainChunkMesh {
                    chunk_id: cid,
                    subdivisions,
                },
            ))
            .id();
        chunk_map.insert(cid, ent);
    }
}

/// Builds a local-origin cube-sphere terrain patch mesh with smooth analytical gradient normals,
/// packed surface data (`concrete_mask`, `moisture`, `forest_tint`) in `ATTRIBUTE_COLOR`,
/// and environmental scar / night-light weights in `ATTRIBUTE_UV_0`.
#[must_use]
pub fn build_chunk_mesh(
    chunk_id: ChunkId,
    subdivisions: usize,
    worldgen: &WorldGenerator,
    delta: Option<&ChunkDelta>,
    building_count: u32,
) -> (Mesh, DVec3) {
    let planet = worldgen.config();
    let center_dir = chunk_id.center_dir(planet.chunks_per_face);
    let center_world = worldgen.ground_position(center_dir);

    let grid = subdivisions + 1;
    let mut positions = Vec::with_capacity(grid * grid);
    let mut normals = Vec::with_capacity(grid * grid);
    let mut uvs = Vec::with_capacity(grid * grid);
    let mut colors = Vec::with_capacity(grid * grid);

    let base_scar = delta.map_or(0.0_f32, |d| {
        let tree_scar = (d.cleared_trees.len() as f32 / 14.0).min(0.65);
        (d.pollution_scar + tree_scar).min(1.0)
    });
    let night_glow = (building_count as f32 * 0.18).min(1.0);

    for iy in 0..grid {
        let v = iy as f64 / subdivisions as f64;
        for ix in 0..grid {
            let u = ix as f64 / subdivisions as f64;
            let dir = chunk_id.uv_to_dir(u, v, planet.chunks_per_face);
            let sample = worldgen.sample_terrain(dir);
            let world_p = worldgen.ground_position(dir);
            let smooth_n = worldgen.sample_terrain_normal(dir);

            positions.push((world_p - center_world).as_vec3().to_array());
            normals.push(smooth_n.as_vec3().to_array());

            let mut concrete_mask = 0.0_f32;
            let mut local_scar = base_scar;
            let forest_tint = if sample.biome == Biome::DenseForest {
                0.85_f32
            } else {
                0.15_f32
            };

            if let Some(d) = delta {
                for fnd in &d.foundations {
                    let f_dir = DVec3::from_array(fnd.dir);
                    if great_circle_distance(dir, f_dir, planet.radius)
                        <= f64::from(fnd.radius) + 3.0
                    {
                        concrete_mask = 1.0;
                        local_scar = local_scar.max(0.5);
                    }
                }
                if !d.cleared_trees.is_empty() && sample.biome == Biome::DenseForest {
                    let t = (d.cleared_trees.len() as f32 / 12.0).min(0.8);
                    local_scar = local_scar.max(t * 0.65);
                }
            }

            colors.push([concrete_mask, sample.moisture as f32, forest_tint, 1.0]);
            uvs.push([local_scar, night_glow]);
        }
    }

    let mut indices = Vec::with_capacity(subdivisions * subdivisions * 6);
    for iy in 0..subdivisions {
        for ix in 0..subdivisions {
            let i0 = (iy * grid + ix) as u32;
            let i1 = i0 + 1;
            let i2 = i0 + grid as u32;
            let i3 = i2 + 1;
            indices.extend_from_slice(&[i0, i1, i2, i1, i3, i2]);
        }
    }

    let mut mesh = Mesh::new(
        PrimitiveTopology::TriangleList,
        RenderAssetUsages::default(),
    );
    mesh.insert_attribute(Mesh::ATTRIBUTE_POSITION, positions);
    mesh.insert_attribute(Mesh::ATTRIBUTE_NORMAL, normals);
    mesh.insert_attribute(Mesh::ATTRIBUTE_UV_0, uvs);
    mesh.insert_attribute(Mesh::ATTRIBUTE_COLOR, colors);
    mesh.insert_indices(Indices::U32(indices));
    (mesh, center_world)
}

/// Builds a stylized 3-blade crossed low-poly grass tuft clump anchored at `(0, 0, 0)`.
#[must_use]
fn build_grass_tuft_mesh() -> Mesh {
    let mut positions = Vec::with_capacity(18);
    let mut normals = Vec::with_capacity(18);
    let mut colors = Vec::with_capacity(18);
    let mut indices = Vec::with_capacity(18);

    let blades = [
        (0.0_f32, 0.72_f32, 0.16_f32, 0.12_f32),
        (2.094_f32, 0.88_f32, 0.18_f32, 0.18_f32),
        (4.188_f32, 0.66_f32, 0.15_f32, 0.14_f32),
    ];

    for (bi, &(angle, height, half_w, lean)) in blades.iter().enumerate() {
        let (s, c) = angle.sin_cos();
        let right = Vec3::new(c, 0.0, s) * half_w;
        let forward = Vec3::new(-s, 0.0, c);
        let tip = Vec3::new(0.0, height, 0.0) + forward * lean;
        let base_center = forward * 0.08;

        let base_idx = (bi * 3) as u32;
        positions.push((base_center - right).to_array());
        positions.push((base_center + right).to_array());
        positions.push(tip.to_array());

        let n = forward.normalize().to_array();
        normals.push(n);
        normals.push(n);
        normals.push(Vec3::Y.to_array());

        // Root darker emerald, tip brighter sunlit green.
        colors.push([0.14, 0.34, 0.11, 1.0]);
        colors.push([0.14, 0.34, 0.11, 1.0]);
        colors.push([0.36, 0.62, 0.18, 1.0]);
        indices.extend_from_slice(&[base_idx, base_idx + 1, base_idx + 2]);
    }

    let mut mesh = Mesh::new(
        PrimitiveTopology::TriangleList,
        RenderAssetUsages::default(),
    );
    mesh.insert_attribute(Mesh::ATTRIBUTE_POSITION, positions);
    mesh.insert_attribute(Mesh::ATTRIBUTE_NORMAL, normals);
    mesh.insert_attribute(Mesh::ATTRIBUTE_COLOR, colors);
    mesh.insert_indices(Indices::U32(indices));
    mesh
}

/// Spawns GPU-instanced grass tuft clumps and surface pebbles aligned to `local_up` on a near chunk.
fn spawn_chunk_clutter(
    commands: &mut Commands,
    chunk_id: ChunkId,
    worldgen: &WorldGenerator,
    delta: Option<&ChunkDelta>,
    handles: &PlanetRenderHandles,
) -> Entity {
    let planet = worldgen.config();
    let center_dir = chunk_id.center_dir(planet.chunks_per_face);
    let center_world = worldgen.ground_position(center_dir);

    let mut state = planet.seed
        ^ (u64::from(chunk_id.face).wrapping_mul(0x9E37_79B9_7F4A_7C15))
        ^ (u64::from(chunk_id.ix).wrapping_mul(0xBF58_476D_1CE4_E5B9))
        ^ (u64::from(chunk_id.iy).wrapping_mul(0x94D0_49BB_1331_11EB))
        ^ 0xC001_5EED_CAFE_1234;
    let mut next_f32 = || -> f32 {
        state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        let v = (z ^ (z >> 31)) >> 40;
        (v as f32) / ((1u32 << 24) as f32)
    };

    let vis_range = VisibilityRange {
        start_margin: 0.0..0.0,
        end_margin: 145.0..185.0,
        use_aabb: false,
    };

    commands
        .spawn((
            Transform::default(),
            Visibility::default(),
            WorldPos64 {
                pos: center_world,
                rot: DQuat::IDENTITY,
            },
        ))
        .with_children(|parent| {
            let candidates = 110usize;
            for idx in 0..candidates {
                let u = f64::from(next_f32());
                let v = f64::from(next_f32());
                let yaw = f64::from(next_f32()) * std::f64::consts::TAU;
                let scale_r = 0.75 + next_f32() * 0.65;
                let is_pebble_candidate = idx % 5 == 0;

                let dir = chunk_id.uv_to_dir(u, v, planet.chunks_per_face);
                let sample = worldgen.sample_terrain(dir);
                if sample.elevation <= planet.sea_level + 2.4 || sample.river_factor > 0.28 {
                    continue;
                }
                if let Some(d) = delta
                    && d.foundations.iter().any(|fnd| {
                        great_circle_distance(dir, DVec3::from_array(fnd.dir), planet.radius)
                            <= f64::from(fnd.radius) + 2.5
                    })
                {
                    continue;
                }

                let normal = worldgen.sample_terrain_normal(dir);
                let slope_cos = normal.dot(dir).clamp(0.0, 1.0);
                let weights = compute_terrain_surface_weights(
                    sample.elevation,
                    slope_cos,
                    sample.moisture,
                    0.35,
                    planet.sea_level,
                );
                if weights.grass < 0.42 {
                    continue;
                }

                let world_p = worldgen.ground_position(dir);
                let local_pos = (world_p - center_world).as_vec3();
                // Align clutter base normal cleanly to local planetary normal with random yaw.
                let local_rot = surface_orientation(normal, yaw).as_quat();

                if is_pebble_candidate {
                    parent.spawn((
                        Mesh3d(handles.pebble_mesh.clone()),
                        MeshMaterial3d(handles.pebble_mat.clone()),
                        Transform::from_translation(local_pos)
                            .with_rotation(local_rot)
                            .with_scale(Vec3::new(scale_r * 1.25, scale_r * 0.55, scale_r * 0.95)),
                        vis_range.clone(),
                    ));
                } else {
                    parent.spawn((
                        Mesh3d(handles.grass_tuft_mesh.clone()),
                        MeshMaterial3d(handles.grass_tuft_mat.clone()),
                        Transform::from_translation(local_pos - normal.as_vec3() * 0.04)
                            .with_rotation(local_rot)
                            .with_scale(Vec3::splat(scale_r)),
                        vis_range.clone(),
                    ));
                }
            }
        })
        .id()
}

#[cfg(test)]
mod tests {
    use super::*;
    use bevy::mesh::VertexAttributeValues;
    use planetory_sim::PlanetConfig;

    fn extract_positions_and_normals(mesh: &Mesh, center_world: DVec3) -> Vec<(DVec3, Vec3)> {
        let VertexAttributeValues::Float32x3(pos) =
            mesh.attribute(Mesh::ATTRIBUTE_POSITION).expect("positions")
        else {
            panic!("expected Float32x3 positions");
        };
        let VertexAttributeValues::Float32x3(nrm) =
            mesh.attribute(Mesh::ATTRIBUTE_NORMAL).expect("normals")
        else {
            panic!("expected Float32x3 normals");
        };
        pos.iter()
            .zip(nrm.iter())
            .map(|(p, n)| {
                (
                    center_world + Vec3::from_array(*p).as_dvec3(),
                    Vec3::from_array(*n),
                )
            })
            .collect()
    }

    #[test]
    fn adjacent_chunk_boundaries_match_positions_and_smooth_normals() {
        let cfg = PlanetConfig::default();
        let worldgen = WorldGenerator::new(cfg);
        let subdiv = 16usize;
        let grid = subdiv + 1;

        // 1. Same-face horizontal neighbors: face 0 (ix=5, iy=7) right edge vs (ix=6, iy=7) left edge.
        let c_left = ChunkId {
            face: 0,
            ix: 5,
            iy: 7,
        };
        let c_right = ChunkId {
            face: 0,
            ix: 6,
            iy: 7,
        };
        let (m_l, cl) = build_chunk_mesh(c_left, subdiv, &worldgen, None, 0);
        let (m_r, cr) = build_chunk_mesh(c_right, subdiv, &worldgen, None, 0);
        let vl = extract_positions_and_normals(&m_l, cl);
        let vr = extract_positions_and_normals(&m_r, cr);

        for iy in 0..grid {
            let (p_a, n_a) = vl[iy * grid + subdiv];
            let (p_b, n_b) = vr[iy * grid];
            assert!(
                p_a.distance(p_b) < 1e-2,
                "same-face position mismatch at iy={iy}: {} vs {}",
                p_a,
                p_b
            );
            let dot = n_a.normalize().dot(n_b.normalize());
            assert!(dot > 0.999, "same-face normal crease at iy={iy}: dot={dot}");
        }

        // 2. Cross-face neighbors: face 0 left edge (ix=0) vs face 4 right edge (ix=15).
        let c_f0 = ChunkId {
            face: 0,
            ix: 0,
            iy: 8,
        };
        let c_f4 = ChunkId {
            face: 4,
            ix: 15,
            iy: 8,
        };
        let (m_0, c0) = build_chunk_mesh(c_f0, subdiv, &worldgen, None, 0);
        let (m_4, c4) = build_chunk_mesh(c_f4, subdiv, &worldgen, None, 0);
        let v0 = extract_positions_and_normals(&m_0, c0);
        let v4 = extract_positions_and_normals(&m_4, c4);

        for iy in 0..grid {
            let (p_a, n_a) = v0[iy * grid];
            let (p_b, n_b) = v4[iy * grid + subdiv];
            assert!(
                p_a.distance(p_b) < 1e-2,
                "cross-face position mismatch at iy={iy}: {} vs {}",
                p_a,
                p_b
            );
            let dot = n_a.normalize().dot(n_b.normalize());
            assert!(
                dot > 0.999,
                "cross-face normal crease at iy={iy}: dot={dot}"
            );
        }
    }
}
