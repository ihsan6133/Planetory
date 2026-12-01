//! Spherical cube-sphere terrain mesh generation, environmental scar updates,
//! ocean sphere, atmospheric scattering shell, and deep-space starfield.

use std::collections::{HashMap, HashSet};

use bevy::{
    asset::RenderAssetUsages,
    camera::visibility::VisibilityRange,
    ecs::system::SystemParam,
    mesh::{Indices, PrimitiveTopology},
    prelude::*,
};
use glam::{DQuat, DVec3};
use planetory_sim::{
    Biome, ChunkDelta, ChunkId, PlanetConfig, WorldGenerator, great_circle_distance,
};

use super::materials::{
    AtmosphereMaterial, AtmosphereUniform, OceanUniform, OceanWaterMaterial, PlanetSurfaceMaterial,
    PlanetSurfaceUniform,
};
use super::state::{FloatingOriginRes, SimWorldRes, WorldPos64};

/// Tracks active coarse & high-detail chunk entities and shared planetary shader material handles.
#[derive(Resource)]
pub struct PlanetRenderHandles {
    pub surface_mat: Handle<PlanetSurfaceMaterial>,
    pub atmo_mat: Handle<AtmosphereMaterial>,
    pub ocean_mat: Handle<OceanWaterMaterial>,
    pub coarse_chunks: HashMap<ChunkId, Entity>,
    pub detail_chunks: HashMap<ChunkId, Entity>,
}

/// Marker for planetary surface chunk meshes.
#[derive(Component)]
pub struct TerrainChunkMesh {
    pub chunk_id: ChunkId,
    pub is_detail: bool,
}

/// Spawns the global coarse planetary sphere, ocean sphere, atmospheric shell, sun light, and starfield.
pub fn setup_planet_environment(
    mut commands: Commands,
    mut meshes: ResMut<Assets<Mesh>>,
    mut std_materials: ResMut<Assets<StandardMaterial>>,
    mut surface_mats: ResMut<Assets<PlanetSurfaceMaterial>>,
    mut atmo_mats: ResMut<Assets<AtmosphereMaterial>>,
    mut ocean_mats: ResMut<Assets<OceanWaterMaterial>>,
    sim: Res<SimWorldRes>,
) {
    let planet = &sim.world.config;
    let sun_dir = sim.world.sun_dir().as_vec3();

    let surface_mat = surface_mats.add(PlanetSurfaceMaterial {
        params: PlanetSurfaceUniform {
            sun_dir_ambient: Vec4::new(sun_dir.x, sun_dir.y, sun_dir.z, 0.35),
            planet_center_radius: Vec4::new(0.0, 0.0, 0.0, planet.radius as f32),
            fx_params: Vec4::new(0.0, 1.35, 0.0, 0.0),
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
                    start_margin: 390.0..460.0,
                    end_margin: 28000.0..30000.0,
                    use_aabb: false,
                },
                TerrainChunkMesh {
                    chunk_id: cid,
                    is_detail: false,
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

    // Directional Sun light for PBR industrial structures & machines.
    commands.spawn((
        DirectionalLight {
            illuminance: 18_000.0,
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
        coarse_chunks,
        detail_chunks: HashMap::new(),
    });
}

/// Bundled planetary shader material asset handles for chunk & atmosphere updates.
#[derive(SystemParam)]
pub struct PlanetShaderMaterials<'w> {
    pub meshes: ResMut<'w, Assets<Mesh>>,
    pub surface: ResMut<'w, Assets<PlanetSurfaceMaterial>>,
    pub atmo: ResMut<'w, Assets<AtmosphereMaterial>>,
    pub ocean: ResMut<'w, Assets<OceanWaterMaterial>>,
}

/// Streams high-detail (`14x14`) terrain meshes near the camera/player, rebuilds chunks modified
/// by environmental scars/foundations/forest clearings, and updates global shader uniforms.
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

    if let Some(mat) = assets.surface.get_mut(&handles.surface_mat) {
        mat.params.sun_dir_ambient = Vec4::new(sun_dir.x, sun_dir.y, sun_dir.z, 0.35);
        mat.params.planet_center_radius = Vec4::new(
            planet_center_local.x,
            planet_center_local.y,
            planet_center_local.z,
            planet.radius as f32,
        );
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

    // Stream high-detail chunk meshes within 540m of player.
    let active_detail_ids: HashSet<ChunkId> =
        ChunkId::chunks_within_radius(sim.world.player.dir, 520.0, &planet)
            .into_iter()
            .collect();

    let to_despawn: Vec<ChunkId> = handles
        .detail_chunks
        .keys()
        .copied()
        .filter(|id| !active_detail_ids.contains(id))
        .collect();
    for cid in to_despawn {
        if let Some(ent) = handles.detail_chunks.remove(&cid) {
            commands.entity(ent).despawn();
        }
    }

    // Count buildings per chunk for orbital night-side amber illumination intensity.
    let mut building_counts: HashMap<ChunkId, u32> = HashMap::new();
    for b in &sim.world.factory.buildings {
        *building_counts.entry(b.chunk_id).or_default() += 1;
    }

    for &cid in &active_detail_ids {
        if !handles.detail_chunks.contains_key(&cid) {
            let b_count = building_counts.get(&cid).copied().unwrap_or(0);
            let (mesh, center_world) = build_chunk_mesh(
                cid,
                12,
                &sim.world.worldgen,
                sim.world.deltas.get(&cid),
                b_count,
            );
            let ent = commands
                .spawn((
                    Mesh3d(assets.meshes.add(mesh)),
                    MeshMaterial3d(handles.surface_mat.clone()),
                    Transform::default(),
                    WorldPos64 {
                        pos: center_world,
                        rot: DQuat::IDENTITY,
                    },
                    VisibilityRange {
                        start_margin: 0.0..0.0,
                        end_margin: 450.0..540.0,
                        use_aabb: false,
                    },
                    TerrainChunkMesh {
                        chunk_id: cid,
                        is_detail: true,
                    },
                ))
                .id();
            handles.detail_chunks.insert(cid, ent);
        }
    }

    // Rebuild any chunk meshes flagged dirty by environmental scars / tree clearing / foundations.
    let dirty_list: Vec<ChunkId> = sim.chunk_mesh_dirty.drain(..).collect();
    let unique_dirty: HashSet<ChunkId> = dirty_list.into_iter().collect();
    for cid in unique_dirty {
        let b_count = building_counts.get(&cid).copied().unwrap_or(0);
        if let Some(&coarse_ent) = handles.coarse_chunks.get(&cid)
            && let Ok(mesh_handle) = q_mesh_handles.get(coarse_ent)
        {
            let (new_mesh, _) = build_chunk_mesh(
                cid,
                4,
                &sim.world.worldgen,
                sim.world.deltas.get(&cid),
                b_count,
            );
            let _ = assets.meshes.insert(mesh_handle.0.id(), new_mesh);
        }
        if let Some(&detail_ent) = handles.detail_chunks.get(&cid)
            && let Ok(mesh_handle) = q_mesh_handles.get(detail_ent)
        {
            let (new_mesh, _) = build_chunk_mesh(
                cid,
                12,
                &sim.world.worldgen,
                sim.world.deltas.get(&cid),
                b_count,
            );
            let _ = assets.meshes.insert(mesh_handle.0.id(), new_mesh);
        }
    }
}

/// Builds a local-origin cube-sphere terrain patch mesh with biome colors, environmental scars,
/// and night-side industrial light density baked into vertex attributes.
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
            let world_p = dir * (planet.radius + sample.elevation);
            positions.push((world_p - center_world).as_vec3().to_array());
            normals.push(dir.as_vec3().to_array());

            let mut col = match sample.biome {
                Biome::Ocean => [0.16, 0.28, 0.34],
                Biome::CoastBeach => [0.76, 0.70, 0.50],
                Biome::TemperateGrassland => [0.32, 0.58, 0.24],
                Biome::DenseForest => [0.16, 0.42, 0.19],
                Biome::HighlandHills => [0.42, 0.48, 0.31],
                Biome::AlpineRock => [0.62, 0.64, 0.68],
            };

            let mut local_scar = base_scar;
            if let Some(d) = delta {
                // Concrete foundation pads leave visible industrial gray patches even from orbit.
                for fnd in &d.foundations {
                    let f_dir = DVec3::from_array(fnd.dir);
                    if great_circle_distance(dir, f_dir, planet.radius)
                        <= f64::from(fnd.radius) + 3.0
                    {
                        col = [0.56, 0.57, 0.59];
                        local_scar = local_scar.max(0.5);
                    }
                }
                if !d.cleared_trees.is_empty() && sample.biome == Biome::DenseForest {
                    // Cleared forest patches transition toward dusty ochre soil visible from orbit.
                    let t = (d.cleared_trees.len() as f32 / 12.0).min(0.8);
                    col = [
                        col[0] * (1.0 - t) + 0.48 * t,
                        col[1] * (1.0 - t) + 0.40 * t,
                        col[2] * (1.0 - t) + 0.26 * t,
                    ];
                }
            }

            colors.push([col[0], col[1], col[2], 1.0]);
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

    // Recompute smooth local geometric normals from displaced terrain heights.
    let mut accum_normals = vec![Vec3::ZERO; positions.len()];
    for tri in indices.chunks_exact(3) {
        let a = Vec3::from_array(positions[tri[0] as usize]);
        let b = Vec3::from_array(positions[tri[1] as usize]);
        let c = Vec3::from_array(positions[tri[2] as usize]);
        let n = (b - a).cross(c - a);
        accum_normals[tri[0] as usize] += n;
        accum_normals[tri[1] as usize] += n;
        accum_normals[tri[2] as usize] += n;
    }
    for (idx, n) in accum_normals.into_iter().enumerate() {
        let fallback = Vec3::from_array(normals[idx]);
        let resolved = if n.length_squared() > 1e-8 {
            n.normalize()
        } else {
            fallback
        };
        normals[idx] = resolved.to_array();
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
    let _ = PlanetConfig::default();
    (mesh, center_world)
}
