//! Planetory Bevy 0.18 ECS plugins (headless simulation + full 3D rendering & UI).

pub mod entities_render;
pub mod materials;
pub mod player_camera;
pub mod state;
pub mod ui;
pub mod world_render;

use bevy::{app::AppExit, asset::embedded_asset, prelude::*, transform::TransformSystems};
use bevy_egui::{EguiPlugin, EguiPrimaryContextPass};

use entities_render::{
    init_visual_asset_bank, sync_dynamic_pools_system, sync_world_visuals_system,
};
use materials::{AtmosphereMaterial, BeltFlowMaterial, OceanWaterMaterial, PlanetTerrainMaterial};
use player_camera::{
    handle_player_input_system, setup_player_and_camera, step_player_physics_system,
    sync_camera_zoom_and_projection_system,
};
use state::{
    FloatingOriginRes, HarvestOrStrikeMsg, LaunchRocketMsg, PlaceBeltMsg, PlaceBuildingMsg,
    PlayerControlState, SimWorldRes, SparsePersistenceMsg, UiOverlayState,
    process_game_messages_system, recenter_floating_origin_system, step_simulation_system,
    sync_floating_origin_transforms_system,
};
use ui::draw_planetory_ui_system;
use world_render::{setup_planet_environment, update_planet_chunks_and_shaders};

/// Headless Bevy ECS plugin registering deterministic resources, messages, simulation stepping,
/// and atomic `PostUpdate` floating-origin synchronization without requiring GPU or windowing.
pub struct PlanetoryHeadlessPlugin;

impl Plugin for PlanetoryHeadlessPlugin {
    fn build(&self, app: &mut App) {
        app.init_resource::<SimWorldRes>()
            .init_resource::<FloatingOriginRes>()
            .init_resource::<PlayerControlState>()
            .init_resource::<UiOverlayState>()
            .add_message::<HarvestOrStrikeMsg>()
            .add_message::<PlaceBuildingMsg>()
            .add_message::<PlaceBeltMsg>()
            .add_message::<LaunchRocketMsg>()
            .add_message::<SparsePersistenceMsg>()
            .add_systems(
                Update,
                (process_game_messages_system, step_simulation_system).chain(),
            )
            .add_systems(
                PostUpdate,
                (
                    recenter_floating_origin_system,
                    sync_floating_origin_transforms_system,
                )
                    .chain()
                    .before(TransformSystems::Propagate),
            );
    }
}

/// Optional smoke-test frame limit causing clean exit after `remaining` frames render.
#[derive(Resource, Default)]
pub struct SmokeExitConfig {
    pub remaining_frames: Option<u32>,
}

fn tick_smoke_exit_system(
    mut cfg: ResMut<SmokeExitConfig>,
    mut exit_writer: MessageWriter<AppExit>,
) {
    if let Some(ref mut rem) = cfg.remaining_frames {
        if *rem == 0 {
            exit_writer.write(AppExit::Success);
        } else {
            *rem -= 1;
        }
    }
}

/// Full client plugin pairing `PlanetoryHeadlessPlugin` with strict schedule ordering:
/// `FixedUpdate` player physics -> `PostUpdate` origin recenter & atomic transform sync ->
/// camera/zoom sync & render updates -> `TransformSystems::Propagate`.
pub struct PlanetoryClientPlugin;

impl Plugin for PlanetoryClientPlugin {
    fn build(&self, app: &mut App) {
        embedded_asset!(app, "shaders/planet_surface.wgsl");
        embedded_asset!(app, "shaders/atmosphere.wgsl");
        embedded_asset!(app, "shaders/ocean_water.wgsl");
        embedded_asset!(app, "shaders/belt_flow.wgsl");

        app.init_resource::<SmokeExitConfig>()
            .insert_resource(ClearColor(Color::srgb(0.01, 0.015, 0.03)))
            .insert_resource(GlobalAmbientLight {
                color: Color::srgb(0.75, 0.85, 1.0),
                brightness: 260.0,
                ..default()
            })
            .add_plugins((
                EguiPlugin::default(),
                MaterialPlugin::<PlanetTerrainMaterial>::default(),
                MaterialPlugin::<AtmosphereMaterial>::default(),
                MaterialPlugin::<OceanWaterMaterial>::default(),
                MaterialPlugin::<BeltFlowMaterial>::default(),
                PlanetoryHeadlessPlugin,
            ))
            .add_systems(
                Startup,
                (
                    init_visual_asset_bank,
                    setup_planet_environment,
                    setup_player_and_camera,
                ),
            )
            .add_systems(FixedUpdate, step_player_physics_system)
            .add_systems(Update, (handle_player_input_system, tick_smoke_exit_system))
            .add_systems(
                PostUpdate,
                (
                    sync_camera_zoom_and_projection_system,
                    update_planet_chunks_and_shaders,
                    sync_world_visuals_system,
                    sync_dynamic_pools_system,
                )
                    .chain()
                    .after(sync_floating_origin_transforms_system)
                    .before(TransformSystems::Propagate),
            )
            .add_systems(EguiPrimaryContextPass, draw_planetory_ui_system);
    }
}
