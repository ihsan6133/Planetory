//! Planetory Bevy 0.18 ECS plugins (headless simulation + full 3D rendering & UI).

pub mod entities_render;
pub mod materials;
pub mod player_camera;
pub mod state;
pub mod ui;
pub mod world_render;

use std::collections::{HashMap, HashSet};

use avian3d::prelude::{Gravity, PhysicsDebugPlugin, PhysicsGizmos, PhysicsPlugins};
use bevy::{
    app::AppExit,
    asset::embedded_asset,
    diagnostic::{DiagnosticsPlugin, DiagnosticsStore, FrameTimeDiagnosticsPlugin},
    light::DirectionalLightShadowMap,
    prelude::*,
    render::{Extract, ExtractSchedule, Render, RenderApp, RenderSystems, view::ExtractedWindows},
    transform::TransformSystems,
};
use bevy_egui::{EguiPlugin, EguiPrimaryContextPass};

use entities_render::{
    init_visual_asset_bank, sync_dynamic_pools_system, sync_world_visuals_system,
};
use materials::{
    AtmosphereMaterial, BeltFlowMaterial, OceanWaterMaterial, PlanetTerrainMaterial,
    StylizedPropMaterial,
};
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

/// Headless Bevy ECS plugin registering deterministic resources, messages, `avian3d` collision
/// (with global gravity disabled in favor of radial planetary gravity), simulation stepping,
/// and atomic `PostUpdate` floating-origin synchronization.
pub struct PlanetoryHeadlessPlugin;

impl Plugin for PlanetoryHeadlessPlugin {
    fn build(&self, app: &mut App) {
        if !app.is_plugin_added::<AssetPlugin>() {
            app.add_plugins(AssetPlugin::default());
        }
        if !app.is_plugin_added::<bevy::scene::ScenePlugin>() {
            app.add_plugins(bevy::scene::ScenePlugin);
        }
        if !app.world().contains_resource::<Assets<Mesh>>() {
            app.init_asset::<Mesh>();
        }

        app.add_plugins(PhysicsPlugins::default())
            .insert_resource(Gravity::ZERO)
            .init_resource::<SimWorldRes>()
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
    diagnostics: Option<Res<DiagnosticsStore>>,
    mut exit_writer: MessageWriter<AppExit>,
) {
    if let Some(ref mut rem) = cfg.remaining_frames {
        if *rem == 0 {
            let fps = diagnostics
                .as_deref()
                .and_then(|store| store.get(&FrameTimeDiagnosticsPlugin::FPS))
                .and_then(|d| d.smoothed().or_else(|| d.value()));
            if let Some(fps_val) = fps {
                info!("Smoke exit after requested frames; smoothed FPS={fps_val:.1}");
            }
            exit_writer.write(AppExit::Success);
        } else {
            *rem -= 1;
        }
    }
}

fn disable_physics_debug_by_default(mut config_store: ResMut<GizmoConfigStore>) {
    let (gizmo_cfg, _) = config_store.config_mut::<PhysicsGizmos>();
    gizmo_cfg.enabled = false;
}

/// Full client plugin pairing `PlanetoryHeadlessPlugin` with strict schedule ordering:
/// `FixedUpdate` player physics -> `PostUpdate` origin recenter & atomic transform sync ->
/// camera/zoom sync & render updates -> `TransformSystems::Propagate`.
pub struct PlanetoryClientPlugin;

impl Plugin for PlanetoryClientPlugin {
    fn build(&self, app: &mut App) {
        bevy::shader::load_shader_library!(app, "shaders/common_lighting.wgsl");
        embedded_asset!(app, "shaders/planet_surface.wgsl");
        embedded_asset!(app, "shaders/atmosphere.wgsl");
        embedded_asset!(app, "shaders/ocean_water.wgsl");
        embedded_asset!(app, "shaders/belt_flow.wgsl");
        embedded_asset!(app, "shaders/prop_stylized.wgsl");

        app.init_resource::<SmokeExitConfig>()
            .insert_resource(ClearColor(Color::srgb(0.16, 0.52, 0.94)))
            .insert_resource(DirectionalLightShadowMap { size: 1024 })
            .insert_resource(GlobalAmbientLight {
                color: Color::srgb(0.55, 0.76, 0.98),
                brightness: 560.0,
                ..default()
            })
            .add_plugins((
                EguiPlugin {
                    bindless_mode_array_size: None,
                    ..default()
                },
                MaterialPlugin::<PlanetTerrainMaterial>::default(),
                MaterialPlugin::<AtmosphereMaterial>::default(),
                MaterialPlugin::<OceanWaterMaterial>::default(),
                MaterialPlugin::<BeltFlowMaterial>::default(),
                MaterialPlugin::<StylizedPropMaterial>::default(),
                PhysicsDebugPlugin,
                PlanetoryHeadlessPlugin,
            ));

        if !app.is_plugin_added::<DiagnosticsPlugin>() {
            app.add_plugins(DiagnosticsPlugin);
        }
        if !app.is_plugin_added::<FrameTimeDiagnosticsPlugin>() {
            app.add_plugins(FrameTimeDiagnosticsPlugin::default());
        }

        app.add_systems(
            Startup,
            (
                init_visual_asset_bank,
                setup_planet_environment,
                setup_player_and_camera,
                disable_physics_debug_by_default,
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

    fn finish(&self, app: &mut App) {
        if let Some(render_app) = app.get_sub_app_mut(RenderApp) {
            render_app
                .init_resource::<MinimizedWindowGuardState>()
                .add_systems(ExtractSchedule, extract_minimized_windows)
                .add_systems(
                    Render,
                    guard_minimized_window_surfaces
                        .in_set(RenderSystems::PrepareMeshes)
                        .before(RenderSystems::ManageViews),
                );
        }
    }
}

/// Tracks minimized (`0x0` physical resolution) windows and their last valid swapchain dimensions.
#[derive(Resource, Default)]
struct MinimizedWindowGuardState {
    minimized_entities: HashSet<Entity>,
    last_valid_sizes: HashMap<Entity, (u32, u32)>,
}

fn extract_minimized_windows(
    windows: Extract<Query<(Entity, &Window)>>,
    mut guard: ResMut<MinimizedWindowGuardState>,
) {
    guard.minimized_entities.clear();
    for (entity, window) in windows.iter() {
        let w = window.resolution.physical_width();
        let h = window.resolution.physical_height();
        if w == 0 || h == 0 {
            guard.minimized_entities.insert(entity);
        } else if w > 1 && h > 1 {
            guard.last_valid_sizes.insert(entity, (w, h));
        }
    }
}

fn apply_minimized_surface_guard(
    entity: Entity,
    physical_width: &mut u32,
    physical_height: &mut u32,
    size_changed: &mut bool,
    guard: &mut MinimizedWindowGuardState,
) {
    let is_minimized = guard.minimized_entities.contains(&entity)
        || (*physical_width <= 1 && *physical_height <= 1);
    if is_minimized && let Some(&(valid_w, valid_h)) = guard.last_valid_sizes.get(&entity) {
        // Prevent `extract_windows` (0,0)->(1,1) clamping from calling DX12 `ResizeBuffers(1,1)`
        // on an iconic HWND, which triggers DXGI_ERROR_INVALID_CALL (0x887A0001).
        *physical_width = valid_w;
        *physical_height = valid_h;
        *size_changed = false;
    } else if *physical_width > 1 && *physical_height > 1 {
        guard
            .last_valid_sizes
            .insert(entity, (*physical_width, *physical_height));
    }
}

fn guard_minimized_window_surfaces(
    mut extracted_windows: ResMut<ExtractedWindows>,
    mut guard: ResMut<MinimizedWindowGuardState>,
) {
    for (&entity, ext_win) in &mut extracted_windows.windows {
        apply_minimized_surface_guard(
            entity,
            &mut ext_win.physical_width,
            &mut ext_win.physical_height,
            &mut ext_win.size_changed,
            &mut guard,
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn minimized_window_surface_guard_skips_1x1_reconfigure_and_restores_cleanly() {
        let mut guard = MinimizedWindowGuardState::default();
        let win = Entity::from_bits(7);

        // Active 1440x860 window records valid swapchain size.
        let (mut w, mut h, mut changed) = (1440, 860, false);
        apply_minimized_surface_guard(win, &mut w, &mut h, &mut changed, &mut guard);
        assert_eq!((w, h, changed), (1440, 860, false));

        // Minimize: Bevy's extract_windows clamps 0x0 -> 1x1 and sets size_changed=true.
        guard.minimized_entities.insert(win);
        (w, h, changed) = (1, 1, true);
        apply_minimized_surface_guard(win, &mut w, &mut h, &mut changed, &mut guard);
        assert_eq!((w, h, changed), (1440, 860, false));

        // Restore at a different resolution (1920x991) permits reconfiguration normally.
        guard.minimized_entities.clear();
        (w, h, changed) = (1920, 991, true);
        apply_minimized_surface_guard(win, &mut w, &mut h, &mut changed, &mut guard);
        assert_eq!((w, h, changed), (1920, 991, true));
    }
}
