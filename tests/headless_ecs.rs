//! Headless Bevy 0.18 ECS integration tests exercising `PlanetoryHeadlessPlugin`,
//! message pipelines, floating-origin transform synchronization, sparse saves, and rocket launches.

use std::time::Duration;

use bevy::prelude::*;
use bevy::time::TimeUpdateStrategy;
use glam::DVec3;
use planetory::PlanetoryHeadlessPlugin;
use planetory::game::player_camera::{
    MainPlanetCamera, PlayerEntity, intersect_ray_sphere, setup_player_and_camera,
    step_player_physics_system, sync_camera_zoom_and_projection_system,
};
use planetory::game::state::{
    FloatingOriginRes, HarvestOrStrikeMsg, LaunchRocketMsg, PlaceBeltMsg, PlaceBuildingMsg,
    PlayerControlState, SimWorldRes, SparsePersistenceMsg, WorldPos64,
    sync_floating_origin_transforms_system,
};
use planetory::game::world_render::build_chunk_mesh;
use planetory_sim::{
    BuildingKind, ChunkDelta, ChunkId, FoundationRecord, ItemKind, PlanetConfig, ResourceKind,
    WorldGenerator, surface_basis, surface_orientation,
};
use tempfile::TempDir;

fn build_headless_test_app() -> App {
    let mut app = App::new();
    app.add_plugins((MinimalPlugins, TransformPlugin, PlanetoryHeadlessPlugin));
    app.insert_resource(TimeUpdateStrategy::ManualDuration(Duration::from_secs_f32(
        0.05,
    )));
    app.finish();
    app.cleanup();
    app
}

#[test]
fn headless_ecs_message_pipeline_places_buildings_belts_and_syncs_floating_origin() {
    let mut app = build_headless_test_app();
    let dir_temp = TempDir::new().unwrap();

    // Point save path to isolated temp directory and place a test WorldPos64 entity.
    let (spawn_dir, iron_dir, target_dir) = {
        let mut sim = app.world_mut().resource_mut::<SimWorldRes>();
        sim.save_dir = dir_temp.path().to_path_buf();
        let spawn = sim.world.player.dir;
        let iron = sim
            .world
            .factory
            .veins
            .values()
            .find(|v| v.kind == ResourceKind::IronOre)
            .unwrap()
            .dir;
        let (east, _, _) = surface_basis(iron);
        let smelter = (iron + east * (10.0 / sim.world.config.radius)).normalize();
        (spawn, iron, smelter)
    };

    let marker_world_pos = spawn_dir * 1600.0;
    let marker_ent = app
        .world_mut()
        .spawn((
            Transform::default(),
            WorldPos64 {
                pos: marker_world_pos,
                rot: surface_orientation(spawn_dir, 0.0),
            },
        ))
        .id();

    // Step 1: Send Harvest + Place Miner + Place Smelter + Place Belt messages.
    app.world_mut().write_message(HarvestOrStrikeMsg {
        target_dir: iron_dir,
    });
    app.world_mut().write_message(PlaceBuildingMsg {
        kind: BuildingKind::Miner,
        target_dir: iron_dir,
        yaw: 0.0,
    });
    app.world_mut().write_message(PlaceBuildingMsg {
        kind: BuildingKind::Smelter,
        target_dir,
        yaw: 0.25,
    });
    app.world_mut().write_message(PlaceBeltMsg {
        start_dir: iron_dir,
        end_dir: target_dir,
    });

    app.update();

    {
        let sim = app.world().resource::<SimWorldRes>();
        assert_eq!(sim.world.factory.buildings.len(), 2);
        assert_eq!(sim.world.factory.belts.len(), 1);
        assert!(sim.world.player.inventory.count_of(ItemKind::IronOre) >= 2);
    }

    // Verify floating origin re-centered onto player and synced WorldPos64 -> Transform.
    {
        let origin = app.world().resource::<FloatingOriginRes>();
        let expected_local = origin.0.world_to_local(marker_world_pos);
        let actual_tf = app.world().entity(marker_ent).get::<Transform>().unwrap();
        assert!(actual_tf.translation.distance(expected_local) < 1e-3);
        assert!(actual_tf.rotation.as_dquat().is_normalized());
    }

    // Step 2: Sparse save & reload via ECS messages.
    app.world_mut()
        .write_message(SparsePersistenceMsg { is_save: true });
    app.update();
    assert!(dir_temp.path().join("world_meta.plsave").exists());

    app.world_mut()
        .write_message(SparsePersistenceMsg { is_save: false });
    app.update();
    {
        let sim = app.world().resource::<SimWorldRes>();
        assert!(sim.last_status_msg.contains("Loaded"));
    }
}

#[test]
fn headless_ecs_rocket_launch_message_reaches_orbit() {
    let mut app = build_headless_test_app();

    let silo_id = {
        let mut sim = app.world_mut().resource_mut::<SimWorldRes>();
        sim.world.player.inventory.insert(ItemKind::RocketSilo, 1);
        let s_dir = sim.world.player.dir;
        let sid = sim
            .world
            .place_from_inventory(BuildingKind::RocketSilo, s_dir, 0.0, Default::default())
            .unwrap();
        let silo = sim.world.factory.get_building_mut(sid).unwrap();
        silo.rocket_parts_loaded = 10;
        silo.rocket_fuel_loaded = 20;
        silo.satellite_loaded = true;
        sid
    };

    app.world_mut().write_message(LaunchRocketMsg { silo_id });

    for _ in 0..1600 {
        app.update();
        let sim = app.world().resource::<SimWorldRes>();
        if !sim.world.orbital.satellites.is_empty() {
            break;
        }
    }

    let sim = app.world().resource::<SimWorldRes>();
    assert_eq!(sim.world.orbital.satellites.len(), 1);
    assert!(sim.world.orbital.satellites[0].elements.is_stable_orbit);
}

#[test]
fn chunk_mesh_generation_bakes_environmental_scars_and_ray_hits_sphere() {
    let cfg = PlanetConfig::default();
    let worldgen = WorldGenerator::new(cfg);
    let spawn = worldgen.find_safe_spawn_dir();
    let cid = ChunkId::from_dir(spawn, cfg.chunks_per_face);
    let center_dir = cid.center_dir(cfg.chunks_per_face);

    let mut delta = ChunkDelta::empty(cid);
    delta.pollution_scar = 0.7;
    delta.foundations.push(FoundationRecord {
        dir: center_dir.to_array(),
        yaw: 0.0,
        radius: 6.0,
    });

    let (mesh, center) = build_chunk_mesh(cid, 32, &worldgen, Some(&delta), 4);
    assert!(center.length() > cfg.radius * 0.9);
    assert!(mesh.attribute(Mesh::ATTRIBUTE_POSITION).is_some());
    assert!(mesh.attribute(Mesh::ATTRIBUTE_COLOR).is_some());
    let bevy::mesh::VertexAttributeValues::Float32x2(uvs) =
        mesh.attribute(Mesh::ATTRIBUTE_UV_0).unwrap()
    else {
        panic!("expected Float32x2 UVs");
    };
    let bevy::mesh::VertexAttributeValues::Float32x4(colors) =
        mesh.attribute(Mesh::ATTRIBUTE_COLOR).unwrap()
    else {
        panic!("expected Float32x4 colors");
    };
    // uv.x encodes scar >= 0.7, uv.y encodes night-light density > 0, color.r encodes concrete pad mask.
    assert!(uvs.iter().any(|uv| uv[0] >= 0.69 && uv[1] > 0.5));
    assert!(colors.iter().any(|c| c[0] >= 0.99));

    let hit = intersect_ray_sphere(DVec3::new(3000.0, 0.0, 0.0), DVec3::NEG_X, cfg.radius);
    assert!(hit.is_some());
    assert!((hit.unwrap().length() - cfg.radius).abs() < 1e-6);
}

#[test]
fn floating_origin_recenter_preserves_exact_relative_offsets_across_player_camera_and_chunks() {
    let mut app = build_headless_test_app();
    app.add_systems(Startup, setup_player_and_camera)
        .add_systems(FixedUpdate, step_player_physics_system)
        .add_systems(
            PostUpdate,
            sync_camera_zoom_and_projection_system
                .after(sync_floating_origin_transforms_system)
                .before(bevy::transform::TransformSystems::Propagate),
        );

    // Run initial update to spawn player + child camera at origin.
    app.update();

    let (chunk_world_pos, initial_player_dir) = {
        let sim = app.world().resource::<SimWorldRes>();
        let d = sim.world.player.dir;
        let (east, _, _) = surface_basis(d);
        let chunk_dir = (d + east * (320.0 / sim.world.config.radius)).normalize();
        (sim.world.worldgen.ground_position(chunk_dir), d)
    };

    let chunk_ent = app
        .world_mut()
        .spawn((
            Transform::default(),
            WorldPos64 {
                pos: chunk_world_pos,
                rot: glam::DQuat::IDENTITY,
            },
        ))
        .id();

    app.update();

    // Teleport player well past recenter_threshold (128m) to trigger floating-origin shift.
    let shifted_world_pos = {
        let mut sim = app.world_mut().resource_mut::<SimWorldRes>();
        let (east, _, _) = surface_basis(initial_player_dir);
        let new_dir = (initial_player_dir + east * (260.0 / sim.world.config.radius)).normalize();
        let new_pos = sim.world.worldgen.surface_or_sea_position(new_dir);
        sim.world.player.dir = new_dir;
        sim.world.player.pos = new_pos;
        let mut control = app.world_mut().resource_mut::<PlayerControlState>();
        control.target_zoom_distance = 25.0;
        new_pos
    };

    app.update();

    let origin = app.world().resource::<FloatingOriginRes>();
    assert!(
        origin.0.world_pos.distance(shifted_world_pos) < 35.0,
        "floating origin should have recentered near player"
    );

    let player_ent = app
        .world_mut()
        .query_filtered::<Entity, With<PlayerEntity>>()
        .single(app.world())
        .unwrap();
    let player_tf = *app.world().entity(player_ent).get::<Transform>().unwrap();
    let chunk_tf = *app.world().entity(chunk_ent).get::<Transform>().unwrap();
    let cam_gtf = *app
        .world_mut()
        .query_filtered::<&GlobalTransform, With<MainPlanetCamera>>()
        .single(app.world())
        .unwrap();

    // Relative offset between player and nearby chunk must match exact f64 difference within f32 eps.
    let expected_rel = (chunk_world_pos - shifted_world_pos).as_vec3();
    let actual_rel = chunk_tf.translation - player_tf.translation;
    assert!(
        actual_rel.distance(expected_rel) < 1e-2,
        "relative offset drifted across origin shift: actual={actual_rel:?} vs expected={expected_rel:?}"
    );

    // Camera GlobalTransform must reflect propagated PostUpdate transform relative to player.
    assert!(cam_gtf.translation().distance(player_tf.translation) >= 1.7);
}
