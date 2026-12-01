//! Spherical cube-sphere terrain mesh generation with analytical seamless normals,
//! 3-tier LOD streaming, triplanar PBR material integration, instanced ground clutter,
//! ocean sphere, atmospheric scattering shell, and deep-space starfield.

use std::collections::{HashMap, HashSet};

use avian3d::prelude::{Collider, Position, RigidBody, Rotation};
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
use super::state::{FloatingOriginRes, PlayerControlState, SimWorldRes, WorldPos64};

/// Downward skirt depth (meters toward planet center) along all 4 outer edges of every terrain chunk.
pub const CHUNK_SKIRT_DEPTH_M: f64 = 4.0;

/// Single active LOD tier assigned atomically to each chunk (prevents overlapping LOD z-fighting).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ChunkLodTier {
    Coarse = 4,
    Mid = 14,
    Near = 32,
}

impl ChunkLodTier {
    /// Grid subdivisions per edge for this LOD tier.
    #[must_use]
    pub const fn subdivisions(self) -> usize {
        self as usize
    }
}

/// Active single-entity slot for one planetary cube-sphere chunk.
pub struct ActiveChunkSlot {
    pub entity: Entity,
    pub tier: ChunkLodTier,
    pub coarse_mesh: Handle<Mesh>,
}

/// Tracks active single-LOD chunk slots, instanced clutter roots, and planetary material handles.
#[derive(Resource)]
pub struct PlanetRenderHandles {
    pub surface_mat: Handle<PlanetTerrainMaterial>,
    pub atmo_mat: Handle<AtmosphereMaterial>,
    pub ocean_mat: Handle<OceanWaterMaterial>,
    pub grass_tuft_mesh: Handle<Mesh>,
    pub grass_tuft_mat: Handle<StandardMaterial>,
    pub pebble_mesh: Handle<Mesh>,
    pub pebble_mat: Handle<StandardMaterial>,
    pub chunks: HashMap<ChunkId, ActiveChunkSlot>,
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

    // Spawn all 1,536 coarse chunks (one single entity per ChunkId — zero LOD overlap).
    let mut chunks = HashMap::new();
    for cid in ChunkId::all_chunks(planet.chunks_per_face) {
        let (mesh, center_world) =
            build_chunk_mesh(cid, 4, &sim.world.worldgen, sim.world.deltas.get(&cid), 0);
        let coarse_handle = meshes.add(mesh);
        let entity = commands
            .spawn((
                Mesh3d(coarse_handle.clone()),
                MeshMaterial3d(surface_mat.clone()),
                Transform::default(),
                WorldPos64 {
                    pos: center_world,
                    rot: DQuat::IDENTITY,
                },
                TerrainChunkMesh {
                    chunk_id: cid,
                    subdivisions: 4,
                },
            ))
            .id();
        chunks.insert(
            cid,
            ActiveChunkSlot {
                entity,
                tier: ChunkLodTier::Coarse,
                coarse_mesh: coarse_handle,
            },
        );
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
        chunks,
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
    pub control: Res<'w, PlayerControlState>,
}

/// Atomically swaps single-entity chunk LOD tiers (`32x32` near, `14x14` mid, `4x4` coarse),
/// scatters instanced grass/pebble clutter on active near chunks, rebuilds dirty scar chunks,
/// and updates planetary shader uniforms relative to the current `FloatingOriginRes`.
pub fn update_planet_chunks_and_shaders(
    mut commands: Commands,
    mut sim: ResMut<SimWorldRes>,
    origin: Res<FloatingOriginRes>,
    mut handles: ResMut<PlanetRenderHandles>,
    mut assets: PlanetShaderMaterials,
    mut q_sun: Query<&mut Transform, With<DirectionalLight>>,
    mut q_chunk_mesh: Query<(&mut Mesh3d, &mut TerrainChunkMesh)>,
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

    // Determine single active LOD tier per chunk atomically (parent and child never overlap).
    let cam_alt = (sim.world.player.pos.length() - planet.radius).max(0.0)
        + f64::from(assets.control.zoom_distance);
    let active_mid_ids: HashSet<ChunkId> = if cam_alt < 520.0 {
        ChunkId::chunks_within_radius(sim.world.player.dir, 540.0, &planet)
            .into_iter()
            .collect()
    } else {
        HashSet::new()
    };
    let active_near_ids: HashSet<ChunkId> = if cam_alt < 220.0 {
        ChunkId::chunks_within_radius(sim.world.player.dir, 230.0, &planet)
            .into_iter()
            .collect()
    } else {
        HashSet::new()
    };

    for (&cid, slot) in &mut handles.chunks {
        let desired = if active_near_ids.contains(&cid) {
            ChunkLodTier::Near
        } else if active_mid_ids.contains(&cid) {
            ChunkLodTier::Mid
        } else {
            ChunkLodTier::Coarse
        };
        if desired != slot.tier
            && let Ok((mut mesh_comp, mut chunk_comp)) = q_chunk_mesh.get_mut(slot.entity)
        {
            match desired {
                ChunkLodTier::Coarse => {
                    *mesh_comp = Mesh3d(slot.coarse_mesh.clone());
                    commands
                        .entity(slot.entity)
                        .remove::<(RigidBody, Collider)>();
                }
                ChunkLodTier::Mid => {
                    let b_count = building_counts.get(&cid).copied().unwrap_or(0);
                    let (new_mesh, _) = build_chunk_mesh(
                        cid,
                        desired.subdivisions(),
                        &sim.world.worldgen,
                        sim.world.deltas.get(&cid),
                        b_count,
                    );
                    *mesh_comp = Mesh3d(assets.meshes.add(new_mesh));
                    commands
                        .entity(slot.entity)
                        .remove::<(RigidBody, Collider)>();
                }
                ChunkLodTier::Near => {
                    let b_count = building_counts.get(&cid).copied().unwrap_or(0);
                    let (new_mesh, center_world) = build_chunk_mesh(
                        cid,
                        desired.subdivisions(),
                        &sim.world.worldgen,
                        sim.world.deltas.get(&cid),
                        b_count,
                    );
                    let trimesh_opt = Collider::trimesh_from_mesh(&new_mesh);
                    *mesh_comp = Mesh3d(assets.meshes.add(new_mesh));
                    if let Some(collider) = trimesh_opt {
                        commands.entity(slot.entity).insert((
                            RigidBody::Static,
                            collider,
                            Position(origin.0.world_to_local(center_world)),
                            Rotation(Quat::IDENTITY),
                        ));
                    }
                }
            }
            chunk_comp.subdivisions = desired.subdivisions();
            slot.tier = desired;
        }
    }

    // Sync instanced grass tufts & surface pebbles/rocks on active near-player chunks (<= 185m).
    let active_clutter_ids: HashSet<ChunkId> = if cam_alt < 190.0 {
        ChunkId::chunks_within_radius(sim.world.player.dir, 185.0, &planet)
            .into_iter()
            .collect()
    } else {
        HashSet::new()
    };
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
                &origin,
            );
            handles.clutter_chunks.insert(cid, (fnd_count, ent));
        }
    }

    // Rebuild any chunk meshes flagged dirty by environmental scars / tree clearing / foundations.
    let dirty_list: Vec<ChunkId> = sim.chunk_mesh_dirty.drain(..).collect();
    let unique_dirty: HashSet<ChunkId> = dirty_list.into_iter().collect();
    for cid in unique_dirty {
        let b_count = building_counts.get(&cid).copied().unwrap_or(0);
        if let Some(slot) = handles.chunks.get(&cid) {
            let (coarse_mesh, _) = build_chunk_mesh(
                cid,
                ChunkLodTier::Coarse.subdivisions(),
                &sim.world.worldgen,
                sim.world.deltas.get(&cid),
                b_count,
            );
            let _ = assets.meshes.insert(slot.coarse_mesh.id(), coarse_mesh);
            if slot.tier != ChunkLodTier::Coarse
                && let Ok((mesh_comp, _)) = q_chunk_mesh.get(slot.entity)
            {
                let (active_mesh, _) = build_chunk_mesh(
                    cid,
                    slot.tier.subdivisions(),
                    &sim.world.worldgen,
                    sim.world.deltas.get(&cid),
                    b_count,
                );
                if slot.tier == ChunkLodTier::Near
                    && let Some(collider) = Collider::trimesh_from_mesh(&active_mesh)
                {
                    commands
                        .entity(slot.entity)
                        .insert((RigidBody::Static, collider));
                }
                let _ = assets.meshes.insert(mesh_comp.0.id(), active_mesh);
            }
        }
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
    let total_verts = grid * grid + 4 * grid;
    let mut positions = Vec::with_capacity(total_verts);
    let mut normals = Vec::with_capacity(total_verts);
    let mut uvs = Vec::with_capacity(total_verts);
    let mut colors = Vec::with_capacity(total_verts);
    let mut vertex_dirs = Vec::with_capacity(grid * grid);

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

            vertex_dirs.push(dir);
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

    let mut indices = Vec::with_capacity(subdivisions * subdivisions * 6 + 4 * subdivisions * 6);
    for iy in 0..subdivisions {
        for ix in 0..subdivisions {
            let i0 = (iy * grid + ix) as u32;
            let i1 = i0 + 1;
            let i2 = i0 + grid as u32;
            let i3 = i2 + 1;
            indices.extend_from_slice(&[i0, i1, i2, i1, i3, i2]);
        }
    }

    // Add 4.0m downward mesh skirts along all 4 outer chunk edges to seal LOD T-junctions.
    let bottom_edge: Vec<usize> = (0..grid).collect();
    let top_edge: Vec<usize> = (0..grid).map(|ix| subdivisions * grid + ix).collect();
    let left_edge: Vec<usize> = (0..grid).map(|iy| iy * grid).collect();
    let right_edge: Vec<usize> = (0..grid).map(|iy| iy * grid + subdivisions).collect();

    for (edge, flip_winding) in [
        (bottom_edge, true),
        (top_edge, false),
        (left_edge, false),
        (right_edge, true),
    ] {
        let skirt_base = positions.len() as u32;
        for &surf_idx in &edge {
            let drop = (vertex_dirs[surf_idx] * CHUNK_SKIRT_DEPTH_M).as_vec3();
            let p = Vec3::from_array(positions[surf_idx]) - drop;
            positions.push(p.to_array());
            normals.push(normals[surf_idx]);
            uvs.push(uvs[surf_idx]);
            colors.push(colors[surf_idx]);
        }
        for i in 0..subdivisions {
            let v0 = edge[i] as u32;
            let v1 = edge[i + 1] as u32;
            let k0 = skirt_base + i as u32;
            let k1 = k0 + 1;
            if flip_winding {
                indices.extend_from_slice(&[v0, k0, v1, v1, k0, k1]);
            } else {
                indices.extend_from_slice(&[v0, v1, k0, v1, k1, k0]);
            }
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

/// Spawns grass tufts, pebbles, and solid surface boulders aligned to `local_up` on a near chunk.
fn spawn_chunk_clutter(
    commands: &mut Commands,
    chunk_id: ChunkId,
    worldgen: &WorldGenerator,
    delta: Option<&ChunkDelta>,
    handles: &PlanetRenderHandles,
    origin: &FloatingOriginRes,
) -> Entity {
    let planet = worldgen.config();
    let center_dir = chunk_id.center_dir(planet.chunks_per_face);
    let center_world = worldgen.ground_position(center_dir);
    let center_local = origin.0.world_to_local(center_world);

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

    let mut boulder_shapes: Vec<(Vec3, Quat, Collider)> = Vec::new();
    let mut entity_cmds = commands.spawn((
        Transform::from_translation(center_local),
        Visibility::default(),
        WorldPos64 {
            pos: center_world,
            rot: DQuat::IDENTITY,
        },
    ));
    entity_cmds.with_children(|parent| {
        let candidates = 110usize;
        for idx in 0..candidates {
            let u = f64::from(next_f32());
            let v = f64::from(next_f32());
            let yaw = f64::from(next_f32()) * std::f64::consts::TAU;
            let scale_r = 0.75 + next_f32() * 0.65;
            let is_boulder_candidate = idx % 18 == 0;
            let is_pebble_candidate = !is_boulder_candidate && idx % 5 == 0;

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

            if is_boulder_candidate {
                let b_radius = 0.68 * scale_r;
                let b_height = 1.05 * scale_r;
                let boulder_center = local_pos + normal.as_vec3() * (b_height * 0.35);
                parent.spawn((
                    Mesh3d(handles.pebble_mesh.clone()),
                    MeshMaterial3d(handles.pebble_mat.clone()),
                    Transform::from_translation(boulder_center)
                        .with_rotation(local_rot)
                        .with_scale(Vec3::new(
                            b_radius / 0.24,
                            (b_height * 0.5) / 0.24,
                            b_radius / 0.24,
                        )),
                    vis_range.clone(),
                ));
                boulder_shapes.push((
                    boulder_center,
                    local_rot,
                    Collider::cylinder(b_radius, b_height),
                ));
            } else if is_pebble_candidate {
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
    });
    if !boulder_shapes.is_empty() {
        entity_cmds.insert((
            RigidBody::Static,
            Collider::compound(boulder_shapes),
            Position(center_local),
            Rotation(Quat::IDENTITY),
        ));
    }
    entity_cmds.id()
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

    #[test]
    fn chunk_mesh_generation_produces_4m_downward_boundary_skirts() {
        let cfg = PlanetConfig::default();
        let worldgen = WorldGenerator::new(cfg);
        let cid = ChunkId {
            face: 2,
            ix: 7,
            iy: 7,
        };
        let subdiv = 14usize;
        let grid = subdiv + 1;
        let (mesh, center_world) = build_chunk_mesh(cid, subdiv, &worldgen, None, 0);
        let verts = extract_positions_and_normals(&mesh, center_world);

        assert_eq!(verts.len(), grid * grid + 4 * grid);

        // Verify the first skirt strip (bottom edge iy = 0) extends 4.0m toward planet center.
        let skirt_offset = grid * grid;
        for ix in 0..grid {
            let (surf_p, _) = verts[ix];
            let (skirt_p, _) = verts[skirt_offset + ix];
            let inward_dir = -surf_p.normalize();
            let drop = (skirt_p - surf_p).dot(inward_dir);
            assert!(
                (drop - CHUNK_SKIRT_DEPTH_M).abs() < 1e-2,
                "expected 4.0m inward skirt at ix={ix}, got drop={drop}"
            );
        }
    }
}
