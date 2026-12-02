//! Visual synchronization of Planetory's data-oriented simulation into Bevy 0.18 ECS:
//! hierarchical `VisibilityRange` building LODs, status LEDs, stylized industrial materials,
//! spline belts with moving item pools, trains, ships with wakes, native villages/raiders, and rockets.

use std::collections::{HashMap, HashSet};

use avian3d::prelude::{Collider, Position, RigidBody, Rotation};
use bevy::{
    asset::RenderAssetUsages,
    camera::visibility::VisibilityRange,
    ecs::system::SystemParam,
    light::NotShadowCaster,
    mesh::{Indices, PrimitiveTopology},
    prelude::*,
};
use glam::{DQuat, DVec3};
use planetory_sim::{
    AlertLevel, BuildingKind, ChunkId, ItemKind, MachineStatus, NativeWeapon, ResourceKind,
    ResourceVein, RocketPhase, SnapConfig, WorldGenerator, build_geodesic_spline,
    great_circle_distance, surface_basis, surface_orientation, validate_freeform_placement,
};

use super::materials::{
    BeltFlowMaterial, BeltFlowUniform, StylizedPropMaterial, with_normalized_height_uv,
};
use super::state::{FloatingOriginRes, PlayerControlState, SimWorldRes, ToolMode, WorldPos64};

/// Radial embed depth (meters below `sample_terrain_radius`) anchoring trees and ore boulders into sloped ground.
pub const PROP_GROUND_EMBED_M: f64 = 0.15;

/// Marker component on spawned 3D mineral ore boulder entities.
#[derive(Component)]
pub struct OreRockVisual;

/// Marker component on spawned tree root entities.
#[derive(Component)]
pub struct TreeVisual;

/// Placement specification for one grounded 3D ore boulder in a vein cluster.
#[derive(Clone, Copy, Debug)]
pub struct GroundedOreRockSpec {
    pub world_base_pos: DVec3,
    pub normal: DVec3,
    pub radius: f32,
    pub height: f32,
    pub yaw: f64,
}

/// Computes deterministic grounded placements for a 3D ore boulder cluster representing `vein`,
/// embedding every boulder's base `0.15m` beneath its local `sample_terrain_radius`.
#[must_use]
pub fn compute_ore_cluster_specs(
    vein: &ResourceVein,
    worldgen: &WorldGenerator,
) -> Vec<GroundedOreRockSpec> {
    let planet_r = worldgen.config().radius;
    let center_dir = vein.dir.normalize_or_zero();
    let (east, north, _) = surface_basis(center_dir);

    let mut state = worldgen.config().seed
        ^ u64::from(vein.id).wrapping_mul(0x9E37_79B9_7F4A_7C15)
        ^ 0x0E_B0_01_DE_AD_C0_DE_u64;
    let mut next_f64 = || -> f64 {
        state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        ((z ^ (z >> 31)) >> 11) as f64 / ((1u64 << 53) as f64)
    };

    let mut rocks = Vec::with_capacity(8);
    // Central primary outcrop boulder anchored directly on vein direction.
    let center_r = worldgen.sample_terrain_radius(center_dir);
    rocks.push(GroundedOreRockSpec {
        world_base_pos: center_dir * (center_r - PROP_GROUND_EMBED_M),
        normal: worldgen.sample_terrain_normal(center_dir),
        radius: 0.92,
        height: 1.38,
        yaw: next_f64() * std::f64::consts::TAU,
    });

    // Scatter 7 smaller boulder formations across the deposit footprint, each grounded at its own terrain radius.
    let outer_count = 7usize;
    let max_offset = f64::from(vein.radius * 0.72).clamp(2.4, 5.8);
    for k in 0..outer_count {
        let base_angle = (k as f64 / outer_count as f64) * std::f64::consts::TAU;
        let angle = base_angle + (next_f64() - 0.5) * 0.55;
        let dist = 1.65 + next_f64() * (max_offset - 1.65);
        let offset_tan = east * (angle.cos() * dist) + north * (angle.sin() * dist);
        let rock_dir = (center_dir + offset_tan / planet_r).normalize();
        let rock_r = worldgen.sample_terrain_radius(rock_dir);
        rocks.push(GroundedOreRockSpec {
            world_base_pos: rock_dir * (rock_r - PROP_GROUND_EMBED_M),
            normal: worldgen.sample_terrain_normal(rock_dir),
            radius: 0.48 + (next_f64() as f32) * 0.36,
            height: 0.68 + (next_f64() as f32) * 0.55,
            yaw: next_f64() * std::f64::consts::TAU,
        });
    }

    rocks
}

/// Computes deterministic tree root base world position embedded `0.15m` below `sample_terrain_radius`.
#[must_use]
pub fn grounded_tree_base(tree_dir: DVec3, worldgen: &WorldGenerator) -> DVec3 {
    let dir = tree_dir.normalize_or_zero();
    dir * (worldgen.sample_terrain_radius(dir) - PROP_GROUND_EMBED_M)
}

/// Returns `true` if `tree_dir` encroaches within any mineral vein's clear radius.
#[must_use]
pub fn tree_overlaps_any_vein<'a>(
    tree_dir: DVec3,
    veins: impl IntoIterator<Item = &'a ResourceVein>,
    planet_radius: f64,
) -> bool {
    veins
        .into_iter()
        .any(|v| great_circle_distance(tree_dir, v.dir, planet_radius) <= f64::from(v.radius) + 1.8)
}

/// Shared procedural mesh and stylized industrial material cache.
#[derive(Resource)]
pub struct VisualAssetBank {
    pub unit_box: Handle<Mesh>,
    pub unit_cyl: Handle<Mesh>,
    pub unit_cone: Handle<Mesh>,
    pub unit_sphere: Handle<Mesh>,
    pub ore_rock_mesh: Handle<Mesh>,
    pub belt_mat: Handle<BeltFlowMaterial>,
    pub steel_mat: Handle<StylizedPropMaterial>,
    pub hazard_yellow_mat: Handle<StylizedPropMaterial>,
    pub safety_orange_mat: Handle<StylizedPropMaterial>,
    pub concrete_mat: Handle<StylizedPropMaterial>,
    pub solar_blue_mat: Handle<StylizedPropMaterial>,
    pub wood_trunk_mat: Handle<StylizedPropMaterial>,
    pub foliage_mat: Handle<StylizedPropMaterial>,
    pub led_green_mat: Handle<StandardMaterial>,
    pub led_amber_mat: Handle<StandardMaterial>,
    pub led_red_mat: Handle<StandardMaterial>,
    pub led_idle_mat: Handle<StandardMaterial>,
    pub orbital_glow_mat: Handle<StylizedPropMaterial>,
    pub native_hut_mat: Handle<StylizedPropMaterial>,
    pub campfire_mat: Handle<StandardMaterial>,
    pub raider_mat: Handle<StylizedPropMaterial>,
    pub rocket_body_mat: Handle<StylizedPropMaterial>,
    pub plume_mat: Handle<StandardMaterial>,
    pub rail_mat: Handle<StylizedPropMaterial>,
    pub wake_mat: Handle<StandardMaterial>,
    pub item_mats: HashMap<ItemKind, Handle<StylizedPropMaterial>>,
    pub vein_mats: HashMap<ResourceKind, Handle<StylizedPropMaterial>>,
}

/// Tracks active visual root entities mapped from simulation IDs.
#[derive(Resource, Default)]
pub struct SyncedVisualRegistry {
    pub buildings: HashMap<u32, BuildingVisualEntry>,
    pub belts: HashMap<u32, Entity>,
    pub rail_meshes: HashMap<u32, Entity>,
    pub chunk_flora: HashMap<ChunkId, (usize, Vec<Entity>)>,
    pub veins_spawned: HashSet<u32>,
    pub settlements_spawned: HashSet<u32>,
    pub item_pool: Vec<Entity>,
    pub train_pool: Vec<Entity>,
    pub ship_pool: Vec<Entity>,
    pub raider_pool: Vec<Entity>,
    pub arrow_pool: Vec<Entity>,
    pub rocket_pool: Vec<Entity>,
    pub satellite_pool: Vec<Entity>,
}

/// Visual handles for a building's root entity and status LED indicator.
pub struct BuildingVisualEntry {
    pub root: Entity,
    pub led_entity: Entity,
    pub last_status: MachineStatus,
}

/// Startup system building the stylized industrial material palette & base meshes.
pub fn init_visual_asset_bank(
    mut commands: Commands,
    mut meshes: ResMut<Assets<Mesh>>,
    mut mats: ResMut<Assets<StandardMaterial>>,
    mut prop_mats: ResMut<Assets<StylizedPropMaterial>>,
    mut belt_mats: ResMut<Assets<BeltFlowMaterial>>,
) {
    let mut item_mats = HashMap::new();
    for &kind in ItemKind::ALL {
        let [r, g, b] = kind.meta().color_rgb;
        item_mats.insert(
            kind,
            prop_mats.add(StylizedPropMaterial::new(
                Color::srgb_u8(r, g, b),
                0.55,
                0.0,
                LinearRgba::BLACK,
                false,
                0.25,
                false,
            )),
        );
    }

    let mut vein_mats = HashMap::new();
    vein_mats.insert(
        ResourceKind::IronOre,
        prop_mats.add(StylizedPropMaterial::new(
            Color::srgb(0.42, 0.56, 0.72),
            0.52,
            0.35,
            LinearRgba::BLACK,
            false,
            0.75,
            false,
        )),
    );
    vein_mats.insert(
        ResourceKind::CopperOre,
        prop_mats.add(StylizedPropMaterial::new(
            Color::srgb(0.86, 0.46, 0.22),
            0.55,
            0.32,
            LinearRgba::BLACK,
            false,
            0.75,
            false,
        )),
    );
    vein_mats.insert(
        ResourceKind::Coal,
        prop_mats.add(StylizedPropMaterial::new(
            Color::srgb(0.14, 0.15, 0.17),
            0.90,
            0.0,
            LinearRgba::BLACK,
            false,
            0.75,
            false,
        )),
    );
    vein_mats.insert(
        ResourceKind::Stone,
        prop_mats.add(StylizedPropMaterial::new(
            Color::srgb(0.62, 0.60, 0.54),
            0.90,
            0.0,
            LinearRgba::BLACK,
            false,
            0.75,
            false,
        )),
    );
    vein_mats.insert(
        ResourceKind::CrudeOil,
        prop_mats.add(StylizedPropMaterial::new(
            Color::srgb(0.12, 0.08, 0.18),
            0.20,
            0.15,
            LinearRgba::BLACK,
            false,
            0.60,
            false,
        )),
    );

    let bank = VisualAssetBank {
        unit_box: meshes.add(with_normalized_height_uv(Mesh::from(Cuboid::new(
            1.0, 1.0, 1.0,
        )))),
        unit_cyl: meshes.add(with_normalized_height_uv(Mesh::from(Cylinder::new(
            0.5, 1.0,
        )))),
        unit_cone: meshes.add(with_normalized_height_uv(Mesh::from(Cone::new(0.5, 1.0)))),
        unit_sphere: meshes.add(with_normalized_height_uv(Sphere::new(0.5).mesh().uv(12, 8))),
        ore_rock_mesh: meshes.add(build_ore_rock_mesh()),
        belt_mat: belt_mats.add(BeltFlowMaterial {
            params: BeltFlowUniform {
                base_color: LinearRgba::new(0.18, 0.20, 0.24, 1.0),
                chevron_color: LinearRgba::new(0.95, 0.68, 0.08, 1.0),
                params: Vec4::new(1.6, 10.0, 0.0, 0.0),
            },
        }),
        steel_mat: prop_mats.add(StylizedPropMaterial::new(
            Color::srgb(0.32, 0.36, 0.40),
            0.55,
            0.45,
            LinearRgba::BLACK,
            false,
            0.35,
            false,
        )),
        hazard_yellow_mat: prop_mats.add(StylizedPropMaterial::new(
            Color::srgb(0.95, 0.72, 0.04),
            0.50,
            0.0,
            LinearRgba::BLACK,
            false,
            0.30,
            false,
        )),
        safety_orange_mat: prop_mats.add(StylizedPropMaterial::new(
            Color::srgb(0.91, 0.36, 0.03),
            0.50,
            0.0,
            LinearRgba::BLACK,
            false,
            0.30,
            false,
        )),
        concrete_mat: prop_mats.add(StylizedPropMaterial::new(
            Color::srgb(0.64, 0.65, 0.67),
            0.94,
            0.0,
            LinearRgba::BLACK,
            false,
            0.25,
            false,
        )),
        solar_blue_mat: prop_mats.add(StylizedPropMaterial::new(
            Color::srgb(0.14, 0.36, 0.72),
            0.25,
            0.35,
            LinearRgba::BLACK,
            false,
            0.20,
            false,
        )),
        wood_trunk_mat: prop_mats.add(StylizedPropMaterial::new(
            Color::srgb(0.38, 0.24, 0.14),
            0.94,
            0.0,
            LinearRgba::BLACK,
            false,
            0.70,
            false,
        )),
        foliage_mat: prop_mats.add(StylizedPropMaterial::new(
            Color::srgb(0.18, 0.44, 0.18),
            0.94,
            0.0,
            LinearRgba::BLACK,
            true,
            1.0,
            false,
        )),
        led_green_mat: mats.add(StandardMaterial {
            base_color: Color::srgb(0.2, 1.0, 0.3),
            emissive: LinearRgba::new(0.4, 3.2, 0.6, 1.0),
            ..default()
        }),
        led_amber_mat: mats.add(StandardMaterial {
            base_color: Color::srgb(1.0, 0.75, 0.1),
            emissive: LinearRgba::new(3.0, 2.0, 0.2, 1.0),
            ..default()
        }),
        led_red_mat: mats.add(StandardMaterial {
            base_color: Color::srgb(1.0, 0.18, 0.15),
            emissive: LinearRgba::new(3.5, 0.3, 0.2, 1.0),
            ..default()
        }),
        led_idle_mat: mats.add(StandardMaterial {
            base_color: Color::srgb(0.35, 0.65, 0.95),
            emissive: LinearRgba::new(0.4, 0.9, 1.8, 1.0),
            ..default()
        }),
        orbital_glow_mat: prop_mats.add(StylizedPropMaterial::new(
            Color::srgb(1.0, 0.65, 0.2),
            0.40,
            0.0,
            LinearRgba::new(2.4, 1.1, 0.25, 1.0),
            false,
            0.0,
            false,
        )),
        native_hut_mat: prop_mats.add(StylizedPropMaterial::new(
            Color::srgb(0.68, 0.52, 0.34),
            0.94,
            0.0,
            LinearRgba::BLACK,
            false,
            0.55,
            false,
        )),
        campfire_mat: mats.add(StandardMaterial {
            base_color: Color::srgb(1.0, 0.45, 0.1),
            emissive: LinearRgba::new(3.5, 1.2, 0.2, 1.0),
            ..default()
        }),
        raider_mat: prop_mats.add(StylizedPropMaterial::new(
            Color::srgb(0.78, 0.24, 0.18),
            0.68,
            0.0,
            LinearRgba::BLACK,
            false,
            0.35,
            false,
        )),
        rocket_body_mat: prop_mats.add(StylizedPropMaterial::new(
            Color::srgb(0.93, 0.94, 0.96),
            0.35,
            0.25,
            LinearRgba::BLACK,
            false,
            0.25,
            false,
        )),
        plume_mat: mats.add(StandardMaterial {
            base_color: Color::srgb(1.0, 0.68, 0.15),
            emissive: LinearRgba::new(4.5, 2.2, 0.4, 1.0),
            unlit: true,
            ..default()
        }),
        rail_mat: prop_mats.add(StylizedPropMaterial::new(
            Color::srgb(0.45, 0.46, 0.48),
            0.55,
            0.45,
            LinearRgba::BLACK,
            false,
            0.0,
            false,
        )),
        wake_mat: mats.add(StandardMaterial {
            base_color: Color::srgba(0.85, 0.96, 1.0, 0.72),
            alpha_mode: AlphaMode::Blend,
            unlit: true,
            ..default()
        }),
        item_mats,
        vein_mats,
    };

    commands.insert_resource(bank);
    commands.init_resource::<SyncedVisualRegistry>();
}

/// Spawns grounded tree entities with trunks, canopies, and colliders for a single terrain chunk.
fn spawn_chunk_flora_trees(
    commands: &mut Commands,
    cid: ChunkId,
    world: &planetory_sim::PlanetoryWorld,
    origin: &FloatingOriginRes,
    bank: &VisualAssetBank,
) -> Vec<Entity> {
    let chunk = world
        .chunk_cache
        .get(&cid)
        .cloned()
        .unwrap_or_else(|| world.worldgen.generate_chunk(cid));
    let cleared = world
        .deltas
        .get(&cid)
        .map(|d| d.cleared_trees.as_slice())
        .unwrap_or(&[]);
    let active_trees = WorldGenerator::active_trees(&chunk, cleared);
    let mut spawned = Vec::with_capacity(active_trees.len());
    for tree in active_trees {
        if tree_overlaps_any_vein(tree.dir, world.factory.veins.values(), world.config.radius) {
            continue;
        }
        let tree_dir = tree.dir.normalize_or_zero();
        let tree_base_pos = grounded_tree_base(tree_dir, &world.worldgen);
        let rot = surface_orientation(tree_dir, f64::from(tree.index) * 1.1);
        let local_pos = origin.0.world_to_local(tree_base_pos);
        let local_rot = rot.as_quat();
        let trunk_h = tree.height * 0.5;
        let root = commands
            .spawn((
                Transform::from_translation(local_pos).with_rotation(local_rot),
                Visibility::default(),
                WorldPos64 {
                    pos: tree_base_pos,
                    rot,
                },
                TreeVisual,
                RigidBody::Static,
                Collider::compound(vec![(
                    Vec3::new(0.0, trunk_h * 0.5, 0.0),
                    Quat::IDENTITY,
                    Collider::cylinder(0.32, trunk_h),
                )]),
                Position(local_pos),
                Rotation(local_rot),
                VisibilityRange {
                    start_margin: 0.0..0.0,
                    end_margin: 340.0..410.0,
                    use_aabb: false,
                },
            ))
            .with_children(|parent| {
                let tree_vis = VisibilityRange {
                    start_margin: 0.0..0.0,
                    end_margin: 260.0..330.0,
                    use_aabb: false,
                };
                parent.spawn((
                    Mesh3d(bank.unit_cyl.clone()),
                    MeshMaterial3d(bank.wood_trunk_mat.clone()),
                    Transform::from_xyz(0.0, trunk_h * 0.5, 0.0)
                        .with_scale(Vec3::new(0.45, trunk_h, 0.45)),
                    tree_vis.clone(),
                ));
                parent.spawn((
                    Mesh3d(bank.unit_cone.clone()),
                    MeshMaterial3d(bank.foliage_mat.clone()),
                    Transform::from_xyz(0.0, tree.height * 0.65, 0.0).with_scale(Vec3::new(
                        tree.canopy_radius * 2.0,
                        tree.height * 0.72,
                        tree.canopy_radius * 2.0,
                    )),
                    tree_vis,
                ));
            })
            .id();
        spawned.push(root);
    }
    spawned
}

/// Synchronizes all factory structures, LODs, status LEDs, flora, veins, belts, trains, ships,
/// native raiders, and rockets into Bevy entities relative to `FloatingOrigin`.
pub fn sync_world_visuals_system(
    mut commands: Commands,
    mut meshes: ResMut<Assets<Mesh>>,
    sim: Res<SimWorldRes>,
    origin: Res<FloatingOriginRes>,
    bank: Res<VisualAssetBank>,
    mut registry: ResMut<SyncedVisualRegistry>,
    mut q_led_mat: Query<&mut MeshMaterial3d<StandardMaterial>>,
) {
    let world = &sim.world;

    // 1. Buildings + 3-tier VisibilityRange LODs + Status LED updates.
    let active_b_ids: HashSet<u32> = world.factory.buildings.iter().map(|b| b.id).collect();
    let dead_b_ids: Vec<u32> = registry
        .buildings
        .keys()
        .copied()
        .filter(|id| !active_b_ids.contains(id))
        .collect();
    for id in dead_b_ids {
        if let Some(entry) = registry.buildings.remove(&id) {
            commands.entity(entry.root).despawn();
        }
    }

    for b in &world.factory.buildings {
        if let Some(entry) = registry.buildings.get_mut(&b.id) {
            if entry.last_status != b.status {
                entry.last_status = b.status;
                if let Ok(mut mat_comp) = q_led_mat.get_mut(entry.led_entity) {
                    mat_comp.0 = status_led_material(b.status, &bank);
                }
            }
            continue;
        }
        let rot = surface_orientation(b.dir, f64::from(b.yaw));
        let led_mat = status_led_material(b.status, &bank);
        let (root, led_entity) =
            spawn_building_hierarchy(&mut commands, b.kind, b.pos, rot, led_mat, &bank, &origin);
        registry.buildings.insert(
            b.id,
            BuildingVisualEntry {
                root,
                led_entity,
                last_status: b.status,
            },
        );
    }

    // 2. Conveyor Belt Spline Meshes.
    let active_belt_ids: HashSet<u32> = world.factory.belts.iter().map(|b| b.id).collect();
    let dead_belts: Vec<u32> = registry
        .belts
        .keys()
        .copied()
        .filter(|id| !active_belt_ids.contains(id))
        .collect();
    for id in dead_belts {
        if let Some(ent) = registry.belts.remove(&id) {
            commands.entity(ent).despawn();
        }
    }
    for belt in &world.factory.belts {
        if !registry.belts.contains_key(&belt.id) && belt.spline_points.len() >= 2 {
            let center = belt.spline_points[0];
            let mesh = build_spline_ribbon_mesh(&belt.spline_points, center, 0.72);
            let ent = commands
                .spawn((
                    Mesh3d(meshes.add(mesh)),
                    MeshMaterial3d(bank.belt_mat.clone()),
                    Transform::default(),
                    WorldPos64 {
                        pos: center,
                        rot: DQuat::IDENTITY,
                    },
                ))
                .id();
            registry.belts.insert(belt.id, ent);
        }
    }

    // 3. Rail Splines for Trains.
    for train in &world.factory.trains {
        if !registry.rail_meshes.contains_key(&train.id) && train.rail_points.len() >= 2 {
            let center = train.rail_points[0];
            let mesh = build_spline_ribbon_mesh(&train.rail_points, center, 1.35);
            let ent = commands
                .spawn((
                    Mesh3d(meshes.add(mesh)),
                    MeshMaterial3d(bank.rail_mat.clone()),
                    Transform::default(),
                    WorldPos64 {
                        pos: center,
                        rot: DQuat::IDENTITY,
                    },
                ))
                .id();
            registry.rail_meshes.insert(train.id, ent);
        }
    }

    // 4. Resource Veins within 520m of player: spawn individually grounded 3D ore boulder clusters.
    for vein in world.factory.veins.values() {
        if registry.veins_spawned.contains(&vein.id) {
            continue;
        }
        if great_circle_distance(vein.dir, world.player.dir, world.config.radius) <= 520.0 {
            let mat = bank
                .vein_mats
                .get(&vein.kind)
                .cloned()
                .unwrap_or_else(|| bank.steel_mat.clone());
            for spec in compute_ore_cluster_specs(vein, &world.worldgen) {
                let rot = surface_orientation(spec.normal, spec.yaw);
                let local_pos = origin.0.world_to_local(spec.world_base_pos);
                let local_rot = rot.as_quat();
                commands
                    .spawn((
                        Transform::from_translation(local_pos).with_rotation(local_rot),
                        Visibility::default(),
                        WorldPos64 {
                            pos: spec.world_base_pos,
                            rot,
                        },
                        OreRockVisual,
                        RigidBody::Static,
                        Collider::compound(vec![(
                            Vec3::new(0.0, spec.height * 0.5, 0.0),
                            Quat::IDENTITY,
                            Collider::cylinder(spec.radius * 0.85, spec.height),
                        )]),
                        Position(local_pos),
                        Rotation(local_rot),
                        VisibilityRange {
                            start_margin: 0.0..0.0,
                            end_margin: 420.0..500.0,
                            use_aabb: false,
                        },
                    ))
                    .with_children(|parent| {
                        parent.spawn((
                            Mesh3d(bank.ore_rock_mesh.clone()),
                            MeshMaterial3d(mat.clone()),
                            Transform::from_scale(Vec3::new(
                                spec.radius * 2.0,
                                spec.height,
                                spec.radius * 2.0,
                            )),
                            VisibilityRange {
                                start_margin: 0.0..0.0,
                                end_margin: 420.0..500.0,
                                use_aabb: false,
                            },
                        ));
                    });
            }
            registry.veins_spawned.insert(vein.id);
        }
    }

    // 5. Procedural Forests in nearby chunks (refresh whenever trees are cleared!).
    let near_chunks: HashSet<ChunkId> =
        ChunkId::chunks_within_radius(world.player.dir, 360.0, &world.config)
            .into_iter()
            .collect();
    let stale_flora: Vec<ChunkId> = registry
        .chunk_flora
        .keys()
        .copied()
        .filter(|cid| !near_chunks.contains(cid))
        .collect();
    for cid in stale_flora {
        if let Some((_, ents)) = registry.chunk_flora.remove(&cid) {
            for e in ents {
                commands.entity(e).despawn();
            }
        }
    }
    let mut pending_tree_chunks: Vec<(f64, ChunkId, usize)> = near_chunks
        .iter()
        .filter_map(|&cid| {
            let cleared_len = world.deltas.get(&cid).map_or(0, |d| d.cleared_trees.len());
            let needs_spawn = match registry.chunk_flora.get(&cid) {
                None => true,
                Some((prev_len, _)) => *prev_len != cleared_len,
            };
            needs_spawn.then(|| {
                let d = planetory_sim::great_circle_distance(
                    world.player.dir,
                    cid.center_dir(world.config.chunks_per_face),
                    world.config.radius,
                );
                (d, cid, cleared_len)
            })
        })
        .collect();
    pending_tree_chunks.sort_by(|a, b| a.0.total_cmp(&b.0));
    let tree_chunk_budget = if registry.chunk_flora.len() < 8 { 4 } else { 1 };
    for (_, cid, cleared_len) in pending_tree_chunks.into_iter().take(tree_chunk_budget) {
        if let Some((_, old_ents)) = registry.chunk_flora.remove(&cid) {
            for e in old_ents {
                commands.entity(e).despawn();
            }
        }
        let spawned = spawn_chunk_flora_trees(&mut commands, cid, world, &origin, &bank);
        registry.chunk_flora.insert(cid, (cleared_len, spawned));
    }

    // 6. Native Humanoid Settlements (Huts + Glowing Campfires).
    for s in &world.natives.settlements {
        if registry.settlements_spawned.contains(&s.blueprint.id) {
            continue;
        }
        registry.settlements_spawned.insert(s.blueprint.id);
        let c_rot = surface_orientation(s.blueprint.center_dir, 0.0);
        commands.spawn((
            Mesh3d(bank.unit_sphere.clone()),
            MeshMaterial3d(bank.campfire_mat.clone()),
            Transform::from_scale(Vec3::splat(1.4)),
            WorldPos64 {
                pos: s.blueprint.campfire_pos + s.blueprint.center_dir * 0.6,
                rot: c_rot,
            },
            NotShadowCaster,
        ));
        for (idx, &h_pos) in s.blueprint.house_positions.iter().enumerate() {
            let h_dir = h_pos.normalize_or_zero();
            let h_rot = surface_orientation(h_dir, idx as f64 * 0.9);
            let local_pos = origin.0.world_to_local(h_pos);
            let local_rot = h_rot.as_quat();
            commands
                .spawn((
                    Transform::from_translation(local_pos).with_rotation(local_rot),
                    Visibility::default(),
                    WorldPos64 {
                        pos: h_pos,
                        rot: h_rot,
                    },
                    RigidBody::Static,
                    Collider::compound(vec![(
                        Vec3::new(0.0, 1.3, 0.0),
                        Quat::IDENTITY,
                        Collider::cuboid(3.2, 2.6, 3.2),
                    )]),
                    Position(local_pos),
                    Rotation(local_rot),
                    VisibilityRange {
                        start_margin: 0.0..0.0,
                        end_margin: 550.0..650.0,
                        use_aabb: false,
                    },
                ))
                .with_children(|p| {
                    let hut_vis = VisibilityRange {
                        start_margin: 0.0..0.0,
                        end_margin: 550.0..650.0,
                        use_aabb: false,
                    };
                    p.spawn((
                        Mesh3d(bank.unit_box.clone()),
                        MeshMaterial3d(bank.native_hut_mat.clone()),
                        Transform::from_xyz(0.0, 1.3, 0.0).with_scale(Vec3::new(3.2, 2.6, 3.2)),
                        hut_vis.clone(),
                    ));
                    p.spawn((
                        Mesh3d(bank.unit_cone.clone()),
                        MeshMaterial3d(bank.safety_orange_mat.clone()),
                        Transform::from_xyz(0.0, 3.3, 0.0).with_scale(Vec3::new(4.2, 1.8, 4.2)),
                        hut_vis,
                    ));
                });
        }
    }
}

/// Read-only simulation view context used by pooled dynamic entity synchronization.
#[derive(SystemParam)]
pub struct PoolSyncContext<'w> {
    pub origin: Res<'w, FloatingOriginRes>,
    pub sim: Res<'w, SimWorldRes>,
    pub bank: Res<'w, VisualAssetBank>,
    pub control: Res<'w, PlayerControlState>,
}

/// Updates pooled dynamic visuals: moving belt items, trains, ships (with wakes), raiders, arrows,
/// rockets (with exhaust plumes), and deployed orbital satellites!
pub fn sync_dynamic_pools_system(
    mut commands: Commands,
    ctx: PoolSyncContext,
    mut registry: ResMut<SyncedVisualRegistry>,
    mut q_pool_items: Query<(
        &mut Transform,
        &mut Visibility,
        &mut MeshMaterial3d<StylizedPropMaterial>,
    )>,
    mut gizmos: Gizmos,
) {
    let origin = &ctx.origin;
    let sim = &ctx.sim;
    let bank = &ctx.bank;
    let control = &ctx.control;
    let world = &sim.world;

    // 1. Pooled conveyor belt items (close range only for performance!).
    let mut item_transforms: Vec<(Vec3, Quat, ItemKind)> = Vec::new();
    for belt in &world.factory.belts {
        if great_circle_distance(belt.start_dir, world.player.dir, world.config.radius) > 220.0 {
            continue;
        }
        for slot in &belt.items {
            let p = planetory_sim::factory::sample_polyline(
                &belt.spline_points,
                f64::from(slot.progress),
            );
            let dir = p.normalize_or_zero();
            let local_p = origin.0.world_to_local(p + dir * 0.25);
            let rot = surface_orientation(dir, 0.0).as_quat();
            item_transforms.push((local_p, rot, slot.kind));
        }
    }
    sync_simple_pool(
        &mut commands,
        &mut registry.item_pool,
        item_transforms.len(),
        &bank.unit_box,
        &bank.steel_mat,
        &mut q_pool_items,
        |idx| {
            let (pos, rot, kind) = item_transforms[idx];
            let mat = bank
                .item_mats
                .get(&kind)
                .cloned()
                .unwrap_or_else(|| bank.steel_mat.clone());
            (
                Transform::from_translation(pos)
                    .with_rotation(rot)
                    .with_scale(Vec3::splat(0.42)),
                mat,
            )
        },
    );

    // 2. Pooled Cargo Trains.
    sync_simple_pool(
        &mut commands,
        &mut registry.train_pool,
        world.factory.trains.len(),
        &bank.unit_box,
        &bank.safety_orange_mat,
        &mut q_pool_items,
        |idx| {
            let t = &world.factory.trains[idx];
            let pos = origin.0.world_to_local(t.current_pos + t.current_dir * 1.1);
            let rot = surface_orientation(t.current_dir, 0.0).as_quat();
            (
                Transform::from_translation(pos)
                    .with_rotation(rot)
                    .with_scale(Vec3::new(2.2, 2.0, 5.2)),
                bank.safety_orange_mat.clone(),
            )
        },
    );

    // 3. Pooled Oceanic Cargo Ships + crisp shoreline/wake gizmo trails & night headlights.
    sync_simple_pool(
        &mut commands,
        &mut registry.ship_pool,
        world.factory.ships.len(),
        &bank.unit_box,
        &bank.hazard_yellow_mat,
        &mut q_pool_items,
        |idx| {
            let s = &world.factory.ships[idx];
            let pos = origin.0.world_to_local(s.current_pos + s.current_dir * 1.4);
            let rot = surface_orientation(s.current_dir, 0.0).as_quat();
            (
                Transform::from_translation(pos)
                    .with_rotation(rot)
                    .with_scale(Vec3::new(3.4, 2.4, 8.8)),
                bank.hazard_yellow_mat.clone(),
            )
        },
    );
    for ship in &world.factory.ships {
        let local_pos = origin
            .0
            .world_to_local(ship.current_pos + ship.current_dir * 0.35);
        let right = ship
            .current_dir
            .cross(ship.heading_tangent)
            .normalize_or_zero()
            .as_vec3();
        let back = (-ship.heading_tangent).as_vec3();
        gizmos.line(
            local_pos,
            local_pos + back * 14.0 + right * 4.5,
            Color::srgba(0.85, 0.96, 1.0, 0.85),
        );
        gizmos.line(
            local_pos,
            local_pos + back * 14.0 - right * 4.5,
            Color::srgba(0.85, 0.96, 1.0, 0.85),
        );
        // Headlight cone ray.
        gizmos.line(
            local_pos,
            local_pos - back * 12.0,
            Color::srgb(1.0, 0.92, 0.55),
        );
    }

    // 4. Pooled Native Raiders + weapon indicator gizmos (Knife/Spear/Bow).
    sync_simple_pool(
        &mut commands,
        &mut registry.raider_pool,
        world.natives.raiders.len(),
        &bank.unit_cyl,
        &bank.raider_mat,
        &mut q_pool_items,
        |idx| {
            let r = &world.natives.raiders[idx];
            let pos = origin.0.world_to_local(r.pos + r.dir * 1.0);
            let rot = surface_orientation(r.dir, 0.0).as_quat();
            let mat = match r.weapon {
                NativeWeapon::Knife => bank.raider_mat.clone(),
                NativeWeapon::Spear => bank.safety_orange_mat.clone(),
                NativeWeapon::Bow => bank.hazard_yellow_mat.clone(),
            };
            (
                Transform::from_translation(pos)
                    .with_rotation(rot)
                    .with_scale(Vec3::new(0.8, 1.9, 0.8)),
                mat,
            )
        },
    );
    for raider in &world.natives.raiders {
        let lp = origin.0.world_to_local(raider.pos + raider.dir * 1.4);
        let up = raider.dir.as_vec3();
        let weapon_col = match raider.weapon {
            NativeWeapon::Knife => Color::srgb(0.9, 0.25, 0.2),
            NativeWeapon::Spear => Color::srgb(1.0, 0.55, 0.1),
            NativeWeapon::Bow => Color::srgb(1.0, 0.9, 0.2),
        };
        gizmos.line(lp, lp + up * 1.4, weapon_col);
    }

    // 5. Pooled Flying Arrows + Turret Tracer Shots.
    sync_simple_pool(
        &mut commands,
        &mut registry.arrow_pool,
        world.natives.arrows.len(),
        &bank.unit_box,
        &bank.hazard_yellow_mat,
        &mut q_pool_items,
        |idx| {
            let a = &world.natives.arrows[idx];
            let pos = origin.0.world_to_local(a.pos);
            (
                Transform::from_translation(pos).with_scale(Vec3::new(0.15, 0.15, 0.9)),
                bank.hazard_yellow_mat.clone(),
            )
        },
    );
    for &(from, to) in &sim.last_report.natives.turret_shots {
        gizmos.line(
            origin
                .0
                .world_to_local(from + from.normalize_or_zero() * 2.2),
            origin.0.world_to_local(to + to.normalize_or_zero() * 1.1),
            Color::srgb(1.0, 0.85, 0.2),
        );
    }

    // 6. Active Rockets & Exhaust Plumes & Trajectory Arcs.
    sync_simple_pool(
        &mut commands,
        &mut registry.rocket_pool,
        world.orbital.rockets.len(),
        &bank.unit_cyl,
        &bank.rocket_body_mat,
        &mut q_pool_items,
        |idx| {
            let rk = &world.orbital.rockets[idx];
            let pos = origin.0.world_to_local(rk.pos);
            let fwd = rk.forward_dir.normalize_or_zero().as_vec3();
            let rot = Quat::from_rotation_arc(
                Vec3::Y,
                if fwd.length_squared() > 0.5 {
                    fwd
                } else {
                    Vec3::Y
                },
            );
            (
                Transform::from_translation(pos)
                    .with_rotation(rot)
                    .with_scale(Vec3::new(2.2, 12.0, 2.2)),
                bank.rocket_body_mat.clone(),
            )
        },
    );
    for rk in &world.orbital.rockets {
        let lp = origin.0.world_to_local(rk.pos);
        if rk.phase == RocketPhase::AscentBurn && rk.throttle > 0.05 {
            let exhaust = (-rk.forward_dir).as_vec3() * (14.0 * rk.throttle as f32);
            gizmos.line(lp, lp + exhaust, Color::srgb(1.0, 0.55, 0.1));
        }
        if rk.trajectory_trail.len() >= 2 {
            for win in rk.trajectory_trail.windows(2) {
                gizmos.line(
                    origin.0.world_to_local(win[0]),
                    origin.0.world_to_local(win[1]),
                    Color::srgba(0.35, 0.85, 1.0, 0.75),
                );
            }
        }
    }

    // 7. Deployed Orbital Satellites!
    sync_simple_pool(
        &mut commands,
        &mut registry.satellite_pool,
        world.orbital.satellites.len(),
        &bank.unit_box,
        &bank.orbital_glow_mat,
        &mut q_pool_items,
        |idx| {
            let sat = &world.orbital.satellites[idx];
            let pos = origin.0.world_to_local(sat.pos);
            let rot = surface_orientation(sat.pos.normalize_or_zero(), 0.0).as_quat();
            (
                Transform::from_translation(pos)
                    .with_rotation(rot)
                    .with_scale(Vec3::new(9.0, 2.2, 2.8)),
                bank.orbital_glow_mat.clone(),
            )
        },
    );

    // 8. Settlement Alertness Beacons & Placement Ghost / Smart-Snap Alignment Guide.
    for s in &world.natives.settlements {
        if s.alert_level != AlertLevel::Neutral {
            let lp = origin.0.world_to_local(s.blueprint.center_pos);
            let up = s.blueprint.center_dir.as_vec3();
            let col = if s.alert_level == AlertLevel::Hostile {
                Color::srgb(1.0, 0.15, 0.15)
            } else {
                Color::srgb(1.0, 0.72, 0.15)
            };
            gizmos.line(lp, lp + up * 22.0, col);
        }
    }

    if let Some(aim_dir) = control.aim_dir {
        let aim_pos = world.worldgen.surface_or_sea_position(aim_dir);
        let local_aim = origin.0.world_to_local(aim_pos);
        let up = aim_dir.as_vec3();

        if control.tool_mode == ToolMode::BuildSelected
            && let Some(Some(selected_item)) = world.player.hotbar.get(world.player.selected_hotbar)
            && let Some(b_kind) = BuildingKind::from_item(*selected_item)
        {
            let anchors: Vec<_> = world
                .factory
                .buildings
                .iter()
                .map(|b| planetory_sim::PlacementAnchor {
                    id: b.id,
                    kind: b.kind,
                    dir: b.dir,
                    yaw: b.yaw,
                })
                .collect();
            let veins: Vec<_> = world.factory.veins.values().copied().collect();
            let check = validate_freeform_placement(
                b_kind,
                aim_dir,
                control.build_yaw,
                control.snap,
                &anchors,
                &veins,
                &world.worldgen,
            );
            let (ghost_pos, ghost_rot, valid_col, guide) = match check {
                Ok(val) => (
                    origin.0.world_to_local(val.world_pos + val.dir * 1.5),
                    surface_orientation(val.dir, f64::from(val.yaw)).as_quat(),
                    Color::srgb(0.2, 0.95, 0.4),
                    val.snap_guide,
                ),
                Err(_) => (
                    local_aim + up * 1.5,
                    surface_orientation(aim_dir, f64::from(control.build_yaw)).as_quat(),
                    Color::srgb(0.95, 0.2, 0.2),
                    None,
                ),
            };
            let r = b_kind.footprint_radius() as f32;
            gizmos.cube(
                Transform::from_translation(ghost_pos)
                    .with_rotation(ghost_rot)
                    .with_scale(Vec3::new(r * 1.4, 2.8, r * 1.4)),
                valid_col,
            );
            if let Some(g) = guide {
                gizmos.line(
                    origin.0.world_to_local(g.from_pos + aim_dir * 1.2),
                    origin.0.world_to_local(g.to_pos + aim_dir * 1.2),
                    Color::srgb(0.25, 0.85, 1.0),
                );
            }
        } else if let Some(pending_dir) = control.pending_start_dir {
            let (pts, _) = build_geodesic_spline(pending_dir, aim_dir, None, 0.7, &world.worldgen);
            for win in pts.windows(2) {
                gizmos.line(
                    origin.0.world_to_local(win[0]),
                    origin.0.world_to_local(win[1]),
                    Color::srgb(0.98, 0.76, 0.12),
                );
            }
        } else {
            gizmos.line(
                local_aim,
                local_aim + up * 4.5,
                Color::srgb(0.95, 0.95, 0.95),
            );
        }
    }
    let _ = SnapConfig::default();
}

fn status_led_material(status: MachineStatus, bank: &VisualAssetBank) -> Handle<StandardMaterial> {
    match status {
        MachineStatus::Running => bank.led_green_mat.clone(),
        MachineStatus::InputStarved | MachineStatus::OutputBlocked => bank.led_amber_mat.clone(),
        MachineStatus::Unpowered => bank.led_red_mat.clone(),
        MachineStatus::Idle => bank.led_idle_mat.clone(),
    }
}

/// Spawns a building entity with 3 hierarchical `VisibilityRange` LOD levels, static physics collider,
/// and a status LED beacon.
fn spawn_building_hierarchy(
    commands: &mut Commands,
    kind: BuildingKind,
    pos: DVec3,
    rot: DQuat,
    led_mat: Handle<StandardMaterial>,
    bank: &VisualAssetBank,
    origin: &FloatingOriginRes,
) -> (Entity, Entity) {
    let mut led_entity = Entity::PLACEHOLDER;

    let (body_scale, accent_mat) = match kind {
        BuildingKind::Foundation => (Vec3::new(10.0, 0.6, 10.0), bank.concrete_mat.clone()),
        BuildingKind::Miner => (Vec3::new(4.2, 3.6, 4.2), bank.hazard_yellow_mat.clone()),
        BuildingKind::Smelter => (Vec3::new(4.2, 4.4, 4.2), bank.safety_orange_mat.clone()),
        BuildingKind::Assembler => (Vec3::new(5.2, 3.4, 5.2), bank.solar_blue_mat.clone()),
        BuildingKind::CoalGenerator => (Vec3::new(5.6, 4.2, 5.0), bank.steel_mat.clone()),
        BuildingKind::SolarPanel => (Vec3::new(5.0, 0.4, 5.0), bank.solar_blue_mat.clone()),
        BuildingKind::PowerPole => (Vec3::new(0.7, 7.5, 0.7), bank.hazard_yellow_mat.clone()),
        BuildingKind::StorageContainer => (Vec3::new(3.4, 2.6, 3.4), bank.steel_mat.clone()),
        BuildingKind::Pumpjack => (Vec3::new(4.8, 5.0, 4.8), bank.safety_orange_mat.clone()),
        BuildingKind::TrainStation => (Vec3::new(7.5, 3.6, 5.0), bank.safety_orange_mat.clone()),
        BuildingKind::PortDock => (Vec3::new(11.0, 2.4, 8.0), bank.concrete_mat.clone()),
        BuildingKind::GunTurret => (Vec3::new(2.8, 3.2, 2.8), bank.safety_orange_mat.clone()),
        BuildingKind::RocketSilo => (Vec3::new(14.0, 4.5, 14.0), bank.concrete_mat.clone()),
        BuildingKind::RadarTower => (Vec3::new(3.0, 8.0, 3.0), bank.solar_blue_mat.clone()),
    };

    let local_pos = origin.0.world_to_local(pos);
    let local_rot = rot.as_quat();
    let collider = Collider::compound(vec![(
        Vec3::new(0.0, body_scale.y * 0.5, 0.0),
        Quat::IDENTITY,
        Collider::cuboid(body_scale.x, body_scale.y, body_scale.z),
    )]);

    let root = commands
        .spawn((
            Transform::from_translation(local_pos).with_rotation(local_rot),
            Visibility::default(),
            WorldPos64 { pos, rot },
            RigidBody::Static,
            collider,
            Position(local_pos),
            Rotation(local_rot),
        ))
        .with_children(|parent| {
            // LOD0: Detailed stylized industrial mesh (0..220m).
            let lod0_vis = VisibilityRange {
                start_margin: 0.0..0.0,
                end_margin: 195.0..235.0,
                use_aabb: false,
            };
            parent
                .spawn((
                    Mesh3d(bank.unit_box.clone()),
                    MeshMaterial3d(bank.steel_mat.clone()),
                    Transform::from_xyz(0.0, body_scale.y * 0.5, 0.0).with_scale(body_scale),
                    lod0_vis.clone(),
                ))
                .with_children(|det| {
                    // Safety accent top cap or secondary silhouette part.
                    det.spawn((
                        Mesh3d(bank.unit_box.clone()),
                        MeshMaterial3d(accent_mat.clone()),
                        Transform::from_xyz(0.0, 0.55, 0.0).with_scale(Vec3::new(0.82, 0.25, 0.82)),
                        lod0_vis.clone(),
                    ));
                    if matches!(kind, BuildingKind::Smelter | BuildingKind::CoalGenerator) {
                        det.spawn((
                            Mesh3d(bank.unit_cyl.clone()),
                            MeshMaterial3d(bank.steel_mat.clone()),
                            Transform::from_xyz(0.25, 0.9, 0.25)
                                .with_scale(Vec3::new(0.22, 0.9, 0.22)),
                            lod0_vis.clone(),
                        ));
                    } else if kind == BuildingKind::RocketSilo {
                        det.spawn((
                            Mesh3d(bank.unit_cyl.clone()),
                            MeshMaterial3d(bank.rocket_body_mat.clone()),
                            Transform::from_xyz(0.0, 1.4, 0.0)
                                .with_scale(Vec3::new(0.24, 2.2, 0.24)),
                            lod0_vis.clone(),
                        ));
                        det.spawn((
                            Mesh3d(bank.unit_box.clone()),
                            MeshMaterial3d(bank.safety_orange_mat.clone()),
                            Transform::from_xyz(0.32, 1.3, 0.0)
                                .with_scale(Vec3::new(0.14, 2.4, 0.14)),
                            lod0_vis,
                        ));
                    }
                });

            // LOD1: Simplified mid-range industrial silhouette (195..680m).
            parent.spawn((
                Mesh3d(bank.unit_box.clone()),
                MeshMaterial3d(accent_mat),
                Transform::from_xyz(0.0, body_scale.y * 0.5, 0.0).with_scale(body_scale),
                NotShadowCaster,
                VisibilityRange {
                    start_margin: 190.0..230.0,
                    end_margin: 620.0..720.0,
                    use_aabb: false,
                },
            ));

            // LOD2: High-altitude / orbital illuminated factory beacon (600..28000m).
            parent.spawn((
                Mesh3d(bank.unit_sphere.clone()),
                MeshMaterial3d(bank.orbital_glow_mat.clone()),
                Transform::from_xyz(0.0, body_scale.y + 3.0, 0.0).with_scale(Vec3::splat(6.5)),
                NotShadowCaster,
                VisibilityRange {
                    start_margin: 580.0..660.0,
                    end_margin: 26000.0..28000.0,
                    use_aabb: false,
                },
            ));

            // Status LED Beacon (readable at surface & mid altitude).
            if kind != BuildingKind::Foundation {
                led_entity = parent
                    .spawn((
                        Mesh3d(bank.unit_sphere.clone()),
                        MeshMaterial3d(led_mat),
                        Transform::from_xyz(0.0, body_scale.y + 1.1, 0.0)
                            .with_scale(Vec3::splat(0.95)),
                        NotShadowCaster,
                    ))
                    .id();
            }
        })
        .id();

    (root, led_entity)
}

/// Builds a continuous spline ribbon mesh relative to `origin_world` with UVs for animated belt shaders.
fn build_spline_ribbon_mesh(points: &[DVec3], origin_world: DVec3, half_width: f32) -> Mesh {
    let mut positions = Vec::with_capacity(points.len() * 2);
    let mut normals = Vec::with_capacity(points.len() * 2);
    let mut uvs = Vec::with_capacity(points.len() * 2);
    let mut indices = Vec::with_capacity((points.len() - 1) * 6);

    let mut accum_len = 0.0_f32;
    for i in 0..points.len() {
        let p = points[i];
        let up = p.normalize_or_zero();
        let tangent = if i + 1 < points.len() {
            (points[i + 1] - p).normalize_or_zero()
        } else {
            (p - points[i - 1]).normalize_or_zero()
        };
        if i > 0 {
            accum_len += (p - points[i - 1]).length() as f32;
        }
        let side = up.cross(tangent).normalize_or_zero().as_vec3() * half_width;
        let local_p = (p - origin_world).as_vec3();

        positions.push((local_p - side).to_array());
        positions.push((local_p + side).to_array());
        let n = up.as_vec3().to_array();
        normals.push(n);
        normals.push(n);
        let v = accum_len * 0.25;
        uvs.push([0.0, v]);
        uvs.push([1.0, v]);
    }

    for i in 0..(points.len() as u32 - 1) {
        let a = i * 2;
        let b = a + 1;
        let c = a + 2;
        let d = a + 3;
        indices.extend_from_slice(&[a, b, c, b, d, c]);
    }

    let mut mesh = Mesh::new(
        PrimitiveTopology::TriangleList,
        RenderAssetUsages::default(),
    );
    mesh.insert_attribute(Mesh::ATTRIBUTE_POSITION, positions);
    mesh.insert_attribute(Mesh::ATTRIBUTE_NORMAL, normals);
    mesh.insert_attribute(Mesh::ATTRIBUTE_UV_0, uvs);
    mesh.insert_indices(Indices::U32(indices));
    let _ = surface_basis;
    mesh
}

fn sync_simple_pool<F>(
    commands: &mut Commands,
    pool: &mut Vec<Entity>,
    needed: usize,
    mesh: &Handle<Mesh>,
    default_mat: &Handle<StylizedPropMaterial>,
    q_items: &mut Query<(
        &mut Transform,
        &mut Visibility,
        &mut MeshMaterial3d<StylizedPropMaterial>,
    )>,
    mut fill_fn: F,
) where
    F: FnMut(usize) -> (Transform, Handle<StylizedPropMaterial>),
{
    while pool.len() < needed {
        let ent = commands
            .spawn((
                Mesh3d(mesh.clone()),
                MeshMaterial3d(default_mat.clone()),
                Transform::default(),
                Visibility::Hidden,
            ))
            .id();
        pool.push(ent);
    }

    for (idx, &ent) in pool.iter().enumerate() {
        if let Ok((mut tf, mut vis, mut mat_comp)) = q_items.get_mut(ent) {
            if idx < needed {
                let (new_tf, new_mat) = fill_fn(idx);
                *tf = new_tf;
                *vis = Visibility::Visible;
                mat_comp.0 = new_mat;
            } else {
                *vis = Visibility::Hidden;
            }
        }
    }
}

/// Builds an indexed, smooth-shaded 3D ore boulder mesh with bottom seated strictly at `y = 0.0`,
/// crown apex at `y = 1.0`, normalized vertical `uv.y` gradient coordinates, and vertex-averaged smooth normals.
#[must_use]
fn build_ore_rock_mesh() -> Mesh {
    const SIDES: usize = 10;
    let ring = |y: f32, r_base: f32, phase: f32, wobble: f32| -> [Vec3; SIDES] {
        std::array::from_fn(|i| {
            let a = (i as f32 / SIDES as f32) * std::f32::consts::TAU + phase;
            let r = r_base * (1.0 + wobble * (a * 3.0 + y * 5.0).sin());
            Vec3::new(a.cos() * r, y, a.sin() * r)
        })
    };

    let r0 = ring(0.0, 0.48, 0.0, 0.08);
    let r1 = ring(0.42, 0.56, 0.22, 0.14);
    let r2 = ring(0.78, 0.36, 0.44, 0.15);
    let apex = Vec3::new(0.03, 1.0, -0.02);

    let mut raw_pos = Vec::with_capacity(SIDES * 3 + 1);
    raw_pos.extend_from_slice(&r0);
    raw_pos.extend_from_slice(&r1);
    raw_pos.extend_from_slice(&r2);
    raw_pos.push(apex);
    let apex_idx = (SIDES * 3) as u32;

    let mut indices = Vec::with_capacity(SIDES * 15);
    for i in 0..SIDES {
        let next = (i + 1) % SIDES;
        let i0 = i as u32;
        let n0 = next as u32;
        let i1 = (SIDES + i) as u32;
        let n1 = (SIDES + next) as u32;
        let i2 = (SIDES * 2 + i) as u32;
        let n2 = (SIDES * 2 + next) as u32;
        indices.extend_from_slice(&[
            i0, i1, n0, n0, i1, n1, i1, i2, n1, n1, i2, n2, i2, apex_idx, n2,
        ]);
    }

    let mut accum_normals = vec![Vec3::ZERO; raw_pos.len()];
    for tri in indices.chunks_exact(3) {
        let (a, b, c) = (
            raw_pos[tri[0] as usize],
            raw_pos[tri[1] as usize],
            raw_pos[tri[2] as usize],
        );
        let face_area_n = (b - a).cross(c - a);
        for &vi in tri {
            accum_normals[vi as usize] += face_area_n;
        }
    }

    let positions: Vec<[f32; 3]> = raw_pos.iter().map(|p| p.to_array()).collect();
    let normals: Vec<[f32; 3]> = accum_normals
        .iter()
        .enumerate()
        .map(|(idx, n)| {
            if idx == apex_idx as usize {
                Vec3::Y.to_array()
            } else {
                n.normalize_or(Vec3::Y).to_array()
            }
        })
        .collect();
    let uvs: Vec<[f32; 2]> = raw_pos
        .iter()
        .enumerate()
        .map(|(idx, p)| [(idx % SIDES) as f32 / SIDES as f32, p.y.clamp(0.0, 1.0)])
        .collect();

    let mut mesh = Mesh::new(
        PrimitiveTopology::TriangleList,
        RenderAssetUsages::default(),
    );
    mesh.insert_attribute(Mesh::ATTRIBUTE_POSITION, positions);
    mesh.insert_attribute(Mesh::ATTRIBUTE_NORMAL, normals);
    mesh.insert_attribute(Mesh::ATTRIBUTE_UV_0, uvs);
    mesh.insert_indices(Indices::U32(indices));
    mesh
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::game::PlanetoryHeadlessPlugin;
    use bevy::app::App;

    fn init_bank_and_mats(app: &mut App) {
        let mut meshes = app.world_mut().resource_mut::<Assets<Mesh>>();
        let unit_box = meshes.add(Cuboid::new(1.0, 1.0, 1.0));
        let unit_cyl = meshes.add(Cylinder::new(0.5, 1.0));
        let unit_cone = meshes.add(Cone::new(0.5, 1.0));
        let unit_sphere = meshes.add(Sphere::new(0.5).mesh().uv(8, 6));
        let ore_rock_mesh = meshes.add(build_ore_rock_mesh());
        let dummy_std_mat = Handle::<StandardMaterial>::default();
        let dummy_prop_mat = Handle::<StylizedPropMaterial>::default();
        let mut item_mats = HashMap::new();
        for &kind in ItemKind::ALL {
            item_mats.insert(kind, dummy_prop_mat.clone());
        }
        let mut vein_mats = HashMap::new();
        for kind in [
            ResourceKind::IronOre,
            ResourceKind::CopperOre,
            ResourceKind::Coal,
            ResourceKind::Stone,
            ResourceKind::CrudeOil,
        ] {
            vein_mats.insert(kind, dummy_prop_mat.clone());
        }
        let bank = VisualAssetBank {
            unit_box,
            unit_cyl,
            unit_cone,
            unit_sphere,
            ore_rock_mesh,
            belt_mat: Handle::<BeltFlowMaterial>::default(),
            steel_mat: dummy_prop_mat.clone(),
            hazard_yellow_mat: dummy_prop_mat.clone(),
            safety_orange_mat: dummy_prop_mat.clone(),
            concrete_mat: dummy_prop_mat.clone(),
            solar_blue_mat: dummy_prop_mat.clone(),
            wood_trunk_mat: dummy_prop_mat.clone(),
            foliage_mat: dummy_prop_mat.clone(),
            led_green_mat: dummy_std_mat.clone(),
            led_amber_mat: dummy_std_mat.clone(),
            led_red_mat: dummy_std_mat.clone(),
            led_idle_mat: dummy_std_mat.clone(),
            orbital_glow_mat: dummy_prop_mat.clone(),
            native_hut_mat: dummy_prop_mat.clone(),
            campfire_mat: dummy_std_mat.clone(),
            raider_mat: dummy_prop_mat.clone(),
            rocket_body_mat: dummy_prop_mat.clone(),
            plume_mat: dummy_std_mat.clone(),
            rail_mat: dummy_prop_mat,
            wake_mat: dummy_std_mat,
            item_mats,
            vein_mats,
        };
        app.insert_resource(bank);
        app.init_resource::<SyncedVisualRegistry>();
    }

    #[test]
    fn spawned_ore_rocks_and_trees_ground_within_embed_band_on_sloped_terrain() {
        let mut app = App::new();
        app.add_plugins((MinimalPlugins, TransformPlugin, PlanetoryHeadlessPlugin));
        init_bank_and_mats(&mut app);
        app.add_systems(Update, sync_world_visuals_system);
        app.finish();
        app.cleanup();

        // Pick a sloped non-flat hillside site near player spawn so terrain radius varies noticeably across a vein.
        let sloped_dir = {
            let mut sim = app.world_mut().resource_mut::<SimWorldRes>();
            let base = sim.world.player.dir;
            let (east, north, _) = surface_basis(base);
            let mut chosen = base;
            let mut max_slope = 0.0_f64;
            for ring in 1..=20 {
                let d = (base
                    + (east * f64::from(ring) * 14.0 + north * 22.0) / sim.world.config.radius)
                    .normalize();
                let s = sim.world.worldgen.sample_terrain(d);
                let n = sim.world.worldgen.sample_terrain_normal(d);
                let slope_deg = n.dot(d).clamp(-1.0, 1.0).acos().to_degrees();
                if s.elevation > 2.0 && slope_deg > max_slope {
                    max_slope = slope_deg;
                    chosen = d;
                }
            }
            sim.world.player.dir = chosen;
            sim.world.player.pos = sim.world.worldgen.ground_position(chosen);
            let test_vein = ResourceVein {
                id: 777_001,
                kind: ResourceKind::IronOre,
                dir: chosen,
                world_pos: sim.world.worldgen.ground_position(chosen),
                radius: 7.5,
                max_amount: 5000,
            };
            sim.world.factory.veins.insert(test_vein.id, test_vein);
            chosen
        };

        app.update();

        let rock_positions: Vec<DVec3> = {
            let world_ref = app.world_mut();
            let mut q_rocks = world_ref.query_filtered::<&WorldPos64, With<OreRockVisual>>();
            q_rocks.iter(world_ref).map(|wp| wp.pos).collect()
        };
        let tree_positions: Vec<DVec3> = {
            let world_ref = app.world_mut();
            let mut q_trees = world_ref.query_filtered::<&WorldPos64, With<TreeVisual>>();
            q_trees.iter(world_ref).map(|wp| wp.pos).collect()
        };

        let sim = app.world().resource::<SimWorldRes>();
        let worldgen = &sim.world.worldgen;

        assert!(
            rock_positions.len() >= 8,
            "expected multi-rock ore cluster around {sloped_dir:?}, got {}",
            rock_positions.len()
        );
        for pos in rock_positions {
            let r_dir = pos.normalize();
            let terrain_r = worldgen.sample_terrain_radius(r_dir);
            let delta = pos.length() - terrain_r;
            assert!(
                (-0.25..=0.02).contains(&delta),
                "ore rock base out of [-0.25, +0.02] band at {r_dir:?}: delta={delta}"
            );
        }

        for pos in tree_positions {
            let t_dir = pos.normalize();
            let terrain_r = worldgen.sample_terrain_radius(t_dir);
            let delta = pos.length() - terrain_r;
            assert!(
                (-0.25..=0.02).contains(&delta),
                "tree base out of [-0.25, +0.02] band at {t_dir:?}: delta={delta}"
            );
            assert!(
                !tree_overlaps_any_vein(
                    t_dir,
                    sim.world.factory.veins.values(),
                    sim.world.config.radius
                ),
                "spawned tree overlapped mineral vein"
            );
        }
    }

    #[test]
    fn ore_rock_mesh_uses_indexed_smooth_normals_and_vertical_uv_gradient() {
        let mesh = build_ore_rock_mesh();
        let Some(bevy::mesh::Indices::U32(indices)) = mesh.indices() else {
            panic!("ore rock mesh must use indexed triangle vertices for smooth shading");
        };
        assert!(!indices.is_empty());

        let Some(bevy::mesh::VertexAttributeValues::Float32x3(positions)) =
            mesh.attribute(Mesh::ATTRIBUTE_POSITION)
        else {
            panic!("missing ore rock positions");
        };
        let Some(bevy::mesh::VertexAttributeValues::Float32x3(normals)) =
            mesh.attribute(Mesh::ATTRIBUTE_NORMAL)
        else {
            panic!("missing ore rock normals");
        };
        let Some(bevy::mesh::VertexAttributeValues::Float32x2(uvs)) =
            mesh.attribute(Mesh::ATTRIBUTE_UV_0)
        else {
            panic!("missing ore rock vertical UV coordinates");
        };

        assert_eq!(positions.len(), normals.len());
        assert_eq!(positions.len(), uvs.len());
        assert!(
            positions.len() < indices.len(),
            "smooth indexed ore mesh should share vertices instead of duplicating flat triangles"
        );
        for n in normals {
            let len = Vec3::from_array(*n).length();
            assert!((len - 1.0).abs() < 1e-4, "expected unit normal, got {len}");
        }
        let min_v = uvs.iter().map(|u| u[1]).fold(f32::INFINITY, f32::min);
        let max_v = uvs.iter().map(|u| u[1]).fold(f32::NEG_INFINITY, f32::max);
        assert!((min_v - 0.0).abs() < 1e-4);
        assert!((max_v - 1.0).abs() < 1e-4);
    }
}
