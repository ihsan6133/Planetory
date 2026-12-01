//! Planetory Bevy 0.18 ECS plugins (headless simulation + full 3D rendering & UI).

pub mod entities_render;
pub mod materials;
pub mod player_camera;
pub mod state;
pub mod ui;
pub mod world_render;

use bevy::prelude::*;
use bevy_egui::{EguiPlugin, EguiPrimaryContextPass};

use entities_render::{
    init_visual_asset_bank, sync_dynamic_pools_system, sync_world_visuals_system,
};
use materials::{AtmosphereMaterial, BeltFlowMaterial, OceanWaterMaterial, PlanetSurfaceMaterial};
use player_camera::{
    handle_player_input_system, setup_player_and_camera, update_player_and_camera_system,
};
use state::{
    FloatingOriginRes, HarvestOrStrikeMsg, LaunchRocketMsg, PlaceBeltMsg, PlaceBuildingMsg,
    PlayerControlState, SimWorldRes, SparsePersistenceMsg, UiOverlayState,
    process_game_messages_system, step_simulation_system, sync_floating_origin_transforms_system,
};
use ui::draw_planetory_ui_system;
use world_render::{setup_planet_environment, update_planet_chunks_and_shaders};

/// Headless Bevy ECS plugin registering deterministic resources, messages, simulation stepping,
/// and floating-origin transform synchronization without requiring GPU or windowing.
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
                (
                    process_game_messages_system,
                    step_simulation_system,
                    sync_floating_origin_transforms_system,
                )
                    .chain(),
            );
    }
}

/// Full client plugin pairing `PlanetoryHeadlessPlugin` with custom WGSL shaders,
/// hierarchical `VisibilityRange` LODs, spherical player camera, and `bevy_egui` HUD.
pub struct PlanetoryClientPlugin;

impl Plugin for PlanetoryClientPlugin {
    fn build(&self, app: &mut App) {
        app.insert_resource(ClearColor(Color::srgb(0.01, 0.015, 0.03)))
            .insert_resource(GlobalAmbientLight {
                color: Color::srgb(0.75, 0.85, 1.0),
                brightness: 260.0,
                ..default()
            })
            .add_plugins((
                EguiPlugin::default(),
                MaterialPlugin::<PlanetSurfaceMaterial>::default(),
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
            .add_systems(
                Update,
                (
                    handle_player_input_system,
                    update_player_and_camera_system,
                    update_planet_chunks_and_shaders,
                    sync_world_visuals_system,
                    sync_dynamic_pools_system,
                )
                    .chain()
                    .after(sync_floating_origin_transforms_system),
            )
            .add_systems(EguiPrimaryContextPass, draw_planetory_ui_system);
    }
}
