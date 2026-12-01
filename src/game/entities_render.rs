//! Visual synchronization of Planetory's data-oriented simulation into Bevy 0.18 ECS:
//! hierarchical `VisibilityRange` building LODs, status LEDs, stylized industrial materials,
//! spline belts with moving item pools, trains, ships with wakes, native villages/raiders, and rockets.

use std::collections::{HashMap, HashSet};

use avian3d::prelude::{Collider, Position, RigidBody, Rotation};
use bevy::{
    asset::RenderAssetUsages,
    camera::visibility::VisibilityRange,
    ecs::system::SystemParam,
    mesh::{Indices, PrimitiveTopology},
    prelude::*,
};
use glam::{DQuat, DVec3};
use planetory_sim::{
    AlertLevel, BuildingKind, ChunkId, ItemKind, MachineStatus, NativeWeapon, ResourceKind,
    RocketPhase, SnapConfig, WorldGenerator, build_geodesic_spline, great_circle_distance,
    surface_basis, surface_orientation, validate_freeform_placement,
};

use super::materials::{BeltFlowMaterial, BeltFlowUniform};
use super::state::{FloatingOriginRes, PlayerControlState, SimWorldRes, ToolMode, WorldPos64};

/// Shared procedural mesh and stylized industrial material cache.
#[derive(Resource)]
pub struct VisualAssetBank {
    pub unit_box: Handle<Mesh>,
    pub unit_cyl: Handle<Mesh>,
    pub unit_cone: Handle<Mesh>,
    pub unit_sphere: Handle<Mesh>,
    pub belt_mat: Handle<BeltFlowMaterial>,
    pub steel_mat: Handle<StandardMaterial>,
    pub hazard_yellow_mat: Handle<StandardMaterial>,
    pub safety_orange_mat: Handle<StandardMaterial>,
    pub concrete_mat: Handle<StandardMaterial>,
    pub solar_blue_mat: Handle<StandardMaterial>,
    pub wood_trunk_mat: Handle<StandardMaterial>,
    pub foliage_mat: Handle<StandardMaterial>,
    pub led_green_mat: Handle<StandardMaterial>,
    pub led_amber_mat: Handle<StandardMaterial>,
    pub led_red_mat: Handle<StandardMaterial>,
    pub led_idle_mat: Handle<StandardMaterial>,
    pub orbital_glow_mat: Handle<StandardMaterial>,
    pub native_hut_mat: Handle<StandardMaterial>,
    pub campfire_mat: Handle<StandardMaterial>,
    pub raider_mat: Handle<StandardMaterial>,
    pub rocket_body_mat: Handle<StandardMaterial>,
    pub plume_mat: Handle<StandardMaterial>,
    pub rail_mat: Handle<StandardMaterial>,
    pub wake_mat: Handle<StandardMaterial>,
    pub item_mats: HashMap<ItemKind, Handle<StandardMaterial>>,
    pub vein_mats: HashMap<ResourceKind, Handle<StandardMaterial>>,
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
    mut belt_mats: ResMut<Assets<BeltFlowMaterial>>,
) {
    let mut item_mats = HashMap::new();
    for &kind in ItemKind::ALL {
        let [r, g, b] = kind.meta().color_rgb;
        item_mats.insert(
            kind,
            mats.add(StandardMaterial {
                base_color: Color::srgb_u8(r, g, b),
                perceptual_roughness: 0.45,
                ..default()
            }),
        );
    }

    let mut vein_mats = HashMap::new();
    vein_mats.insert(
        ResourceKind::IronOre,
        mats.add(StandardMaterial {
            base_color: Color::srgb(0.42, 0.56, 0.72),
            metallic: 0.45,
            perceptual_roughness: 0.4,
            ..default()
        }),
    );
    vein_mats.insert(
        ResourceKind::CopperOre,
        mats.add(StandardMaterial {
            base_color: Color::srgb(0.86, 0.46, 0.22),
            metallic: 0.4,
            perceptual_roughness: 0.45,
            ..default()
        }),
    );
    vein_mats.insert(
        ResourceKind::Coal,
        mats.add(StandardMaterial {
            base_color: Color::srgb(0.14, 0.15, 0.17),
            perceptual_roughness: 0.85,
            ..default()
        }),
    );
    vein_mats.insert(
        ResourceKind::Stone,
        mats.add(StandardMaterial {
            base_color: Color::srgb(0.62, 0.60, 0.54),
            perceptual_roughness: 0.85,
            ..default()
        }),
    );
    vein_mats.insert(
        ResourceKind::CrudeOil,
        mats.add(StandardMaterial {
            base_color: Color::srgb(0.12, 0.08, 0.18),
            perceptual_roughness: 0.15,
            metallic: 0.2,
            ..default()
        }),
    );

    let bank = VisualAssetBank {
        unit_box: meshes.add(Cuboid::new(1.0, 1.0, 1.0)),
        unit_cyl: meshes.add(Cylinder::new(0.5, 1.0)),
        unit_cone: meshes.add(Cone::new(0.5, 1.0)),
        unit_sphere: meshes.add(Sphere::new(0.5).mesh().uv(12, 8)),
        belt_mat: belt_mats.add(BeltFlowMaterial {
            params: BeltFlowUniform {
                base_color: LinearRgba::new(0.18, 0.20, 0.24, 1.0),
                chevron_color: LinearRgba::new(0.95, 0.68, 0.08, 1.0),
                params: Vec4::new(1.6, 10.0, 0.0, 0.0),
            },
        }),
        steel_mat: mats.add(StandardMaterial {
            base_color: Color::srgb(0.32, 0.36, 0.40),
            metallic: 0.55,
            perceptual_roughness: 0.55,
            ..default()
        }),
        hazard_yellow_mat: mats.add(StandardMaterial {
            base_color: Color::srgb(0.95, 0.72, 0.04),
            perceptual_roughness: 0.45,
            ..default()
        }),
        safety_orange_mat: mats.add(StandardMaterial {
            base_color: Color::srgb(0.91, 0.36, 0.03),
            perceptual_roughness: 0.45,
            ..default()
        }),
        concrete_mat: mats.add(StandardMaterial {
            base_color: Color::srgb(0.64, 0.65, 0.67),
            perceptual_roughness: 0.9,
            ..default()
        }),
        solar_blue_mat: mats.add(StandardMaterial {
            base_color: Color::srgb(0.14, 0.36, 0.72),
            metallic: 0.4,
            perceptual_roughness: 0.2,
            ..default()
        }),
        wood_trunk_mat: mats.add(StandardMaterial {
            base_color: Color::srgb(0.42, 0.28, 0.16),
            perceptual_roughness: 0.9,
            ..default()
        }),
        foliage_mat: mats.add(StandardMaterial {
            base_color: Color::srgb(0.18, 0.46, 0.21),
            perceptual_roughness: 0.8,
            ..default()
        }),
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
        orbital_glow_mat: mats.add(StandardMaterial {
            base_color: Color::srgb(1.0, 0.65, 0.2),
            emissive: LinearRgba::new(3.2, 1.5, 0.3, 1.0),
            unlit: true,
            ..default()
        }),
        native_hut_mat: mats.add(StandardMaterial {
            base_color: Color::srgb(0.68, 0.52, 0.34),
            perceptual_roughness: 0.9,
            ..default()
        }),
        campfire_mat: mats.add(StandardMaterial {
            base_color: Color::srgb(1.0, 0.45, 0.1),
            emissive: LinearRgba::new(3.5, 1.2, 0.2, 1.0),
            ..default()
        }),
        raider_mat: mats.add(StandardMaterial {
            base_color: Color::srgb(0.78, 0.24, 0.18),
            perceptual_roughness: 0.65,
            ..default()
        }),
        rocket_body_mat: mats.add(StandardMaterial {
            base_color: Color::srgb(0.93, 0.94, 0.96),
            metallic: 0.3,
            perceptual_roughness: 0.35,
            ..default()
        }),
        plume_mat: mats.add(StandardMaterial {
            base_color: Color::srgb(1.0, 0.68, 0.15),
            emissive: LinearRgba::new(4.5, 2.2, 0.4, 1.0),
            unlit: true,
            ..default()
        }),
        rail_mat: mats.add(StandardMaterial {
            base_color: Color::srgb(0.45, 0.46, 0.48),
            metallic: 0.6,
            perceptual_roughness: 0.5,
            ..default()
        }),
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

    // 4. Resource Veins within 520m of player (with solid central ore node outcrop collider).
    for vein in world.factory.veins.values() {
        if registry.veins_spawned.contains(&vein.id) {
            continue;
        }
        if great_circle_distance(vein.dir, world.player.dir, world.config.radius) <= 520.0 {
            let rot = surface_orientation(vein.dir, (vein.id as f64) * 0.7);
            let vein_world_pos = vein.world_pos + vein.dir * 0.15;
            let local_pos = origin.0.world_to_local(vein_world_pos);
            let local_rot = rot.as_quat();
            let mat = bank
                .vein_mats
                .get(&vein.kind)
                .cloned()
                .unwrap_or_else(|| bank.steel_mat.clone());
            commands
                .spawn((
                    Transform::from_translation(local_pos).with_rotation(local_rot),
                    Visibility::default(),
                    WorldPos64 {
                        pos: vein_world_pos,
                        rot,
                    },
                    RigidBody::Static,
                    Collider::compound(vec![(
                        Vec3::new(0.0, 0.7, 0.0),
                        Quat::IDENTITY,
                        Collider::cylinder(0.95, 1.4),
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
                        Mesh3d(bank.unit_cyl.clone()),
                        MeshMaterial3d(mat.clone()),
                        Transform::from_scale(Vec3::new(
                            vein.radius * 1.4,
                            0.45,
                            vein.radius * 1.4,
                        )),
                    ));
                    parent.spawn((
                        Mesh3d(bank.unit_cyl.clone()),
                        MeshMaterial3d(mat),
                        Transform::from_xyz(0.0, 0.7, 0.0).with_scale(Vec3::new(1.9, 1.4, 1.9)),
                    ));
                });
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
    for &cid in &near_chunks {
        let cleared_len = world.deltas.get(&cid).map_or(0, |d| d.cleared_trees.len());
        let needs_spawn = match registry.chunk_flora.get(&cid) {
            None => true,
            Some((prev_len, _)) => *prev_len != cleared_len,
        };
        if needs_spawn {
            if let Some((_, old_ents)) = registry.chunk_flora.remove(&cid) {
                for e in old_ents {
                    commands.entity(e).despawn();
                }
            }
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
                let rot = surface_orientation(tree.dir, f64::from(tree.index) * 1.1);
                let local_pos = origin.0.world_to_local(tree.world_pos);
                let local_rot = rot.as_quat();
                let trunk_h = tree.height * 0.5;
                let root = commands
                    .spawn((
                        Transform::from_translation(local_pos).with_rotation(local_rot),
                        Visibility::default(),
                        WorldPos64 {
                            pos: tree.world_pos,
                            rot,
                        },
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
                        parent.spawn((
                            Mesh3d(bank.unit_cyl.clone()),
                            MeshMaterial3d(bank.wood_trunk_mat.clone()),
                            Transform::from_xyz(0.0, trunk_h * 0.5, 0.0)
                                .with_scale(Vec3::new(0.45, trunk_h, 0.45)),
                        ));
                        parent.spawn((
                            Mesh3d(bank.unit_cone.clone()),
                            MeshMaterial3d(bank.foliage_mat.clone()),
                            Transform::from_xyz(0.0, tree.height * 0.65, 0.0).with_scale(
                                Vec3::new(
                                    tree.canopy_radius * 2.0,
                                    tree.height * 0.72,
                                    tree.canopy_radius * 2.0,
                                ),
                            ),
                        ));
                    })
                    .id();
                spawned.push(root);
            }
            registry.chunk_flora.insert(cid, (cleared_len, spawned));
        }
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
                    p.spawn((
                        Mesh3d(bank.unit_box.clone()),
                        MeshMaterial3d(bank.native_hut_mat.clone()),
                        Transform::from_xyz(0.0, 1.3, 0.0).with_scale(Vec3::new(3.2, 2.6, 3.2)),
                    ));
                    p.spawn((
                        Mesh3d(bank.unit_cone.clone()),
                        MeshMaterial3d(bank.safety_orange_mat.clone()),
                        Transform::from_xyz(0.0, 3.3, 0.0).with_scale(Vec3::new(4.2, 1.8, 4.2)),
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
        &mut MeshMaterial3d<StandardMaterial>,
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
            parent
                .spawn((
                    Mesh3d(bank.unit_box.clone()),
                    MeshMaterial3d(bank.steel_mat.clone()),
                    Transform::from_xyz(0.0, body_scale.y * 0.5, 0.0).with_scale(body_scale),
                    VisibilityRange {
                        start_margin: 0.0..0.0,
                        end_margin: 195.0..235.0,
                        use_aabb: false,
                    },
                ))
                .with_children(|det| {
                    // Safety accent top cap or secondary silhouette part.
                    det.spawn((
                        Mesh3d(bank.unit_box.clone()),
                        MeshMaterial3d(accent_mat.clone()),
                        Transform::from_xyz(0.0, 0.55, 0.0).with_scale(Vec3::new(0.82, 0.25, 0.82)),
                    ));
                    if matches!(kind, BuildingKind::Smelter | BuildingKind::CoalGenerator) {
                        det.spawn((
                            Mesh3d(bank.unit_cyl.clone()),
                            MeshMaterial3d(bank.steel_mat.clone()),
                            Transform::from_xyz(0.25, 0.9, 0.25)
                                .with_scale(Vec3::new(0.22, 0.9, 0.22)),
                        ));
                    } else if kind == BuildingKind::RocketSilo {
                        det.spawn((
                            Mesh3d(bank.unit_cyl.clone()),
                            MeshMaterial3d(bank.rocket_body_mat.clone()),
                            Transform::from_xyz(0.0, 1.4, 0.0)
                                .with_scale(Vec3::new(0.24, 2.2, 0.24)),
                        ));
                        det.spawn((
                            Mesh3d(bank.unit_box.clone()),
                            MeshMaterial3d(bank.safety_orange_mat.clone()),
                            Transform::from_xyz(0.32, 1.3, 0.0)
                                .with_scale(Vec3::new(0.14, 2.4, 0.14)),
                        ));
                    }
                });

            // LOD1: Simplified mid-range industrial silhouette (195..680m).
            parent.spawn((
                Mesh3d(bank.unit_box.clone()),
                MeshMaterial3d(accent_mat),
                Transform::from_xyz(0.0, body_scale.y * 0.5, 0.0).with_scale(body_scale),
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
    default_mat: &Handle<StandardMaterial>,
    q_items: &mut Query<(
        &mut Transform,
        &mut Visibility,
        &mut MeshMaterial3d<StandardMaterial>,
    )>,
    mut fill_fn: F,
) where
    F: FnMut(usize) -> (Transform, Handle<StandardMaterial>),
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
