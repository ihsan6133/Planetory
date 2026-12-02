//! True first-person spherical planetary player controller using Levi-Civita parallel transport
//! for roll-free mouse-look across curved hills and poles, child eye camera at `(0.0, 1.75, 0.0)`,
//! and cursor capture management around `bevy_egui` menus.

use std::time::Duration;

use avian3d::prelude::*;
use bevy::{
    camera::Exposure,
    core_pipeline::tonemapping::Tonemapping,
    ecs::system::SystemParam,
    input::mouse::{AccumulatedMouseMotion, AccumulatedMouseScroll},
    pbr::{DistanceFog, FogFalloff},
    prelude::*,
    render::view::NoIndirectDrawing,
    window::{CursorGrabMode, CursorOptions, PrimaryWindow},
};
use glam::{DMat3, DQuat, DVec3};
use planetory_sim::{BuildingKind, WorldGenerator, surface_basis, surface_orientation};

use super::state::{
    CameraViewMode, FloatingOriginRes, HarvestOrStrikeMsg, PlaceBeltMsg, PlaceBuildingMsg,
    PlayerControlState, SimWorldRes, SparsePersistenceMsg, ToolMode, UiOverlayState, WorldPos64,
};

/// Eye height above the player entity's local origin in meters (`+Y` along planetary up).
pub const EYE_HEIGHT_M: f32 = 1.75;

/// Horizontal capsule collider radius in meters around the player.
pub const PLAYER_COLLIDER_RADIUS_M: f32 = 0.4;

/// Total vertical capsule collider height in meters (feet to crown).
pub const PLAYER_COLLIDER_HEIGHT_M: f32 = 1.75;

/// Coyote-time grace window (seconds) allowing jump shortly after stepping off ground.
pub const PLAYER_COYOTE_TIME_S: f32 = 0.1;

/// Initial upward speed along `local_up` applied on jump impulse (m/s).
pub const PLAYER_JUMP_SPEED_MPS: f64 = 6.2;

/// Maximum radial distance from `sample_terrain_radius` considered grounded when descending (m).
pub const PLAYER_GROUND_SNAP_EPS_M: f64 = 0.05;

/// Maximum climbable terrain slope angle (degrees) enforced by 4-point cliff probes.
pub const PLAYER_MAX_CLIMB_SLOPE_DEG: f64 = 50.0;

/// Strict vertical pitch limit in radians (`85°`).
pub const MAX_PITCH_RAD: f32 = 85.0 * std::f32::consts::PI / 180.0;

/// Marker component for the root first-person player entity (carries no visible body mesh).
#[derive(Component)]
pub struct PlayerEntity;

/// Marker component for the active 3D child camera attached at player eye height.
#[derive(Component)]
pub struct MainPlanetCamera;

/// Applies vertical mouse delta to pitch and clamps strictly within `[-85°, +85°]`.
#[must_use]
pub fn apply_clamped_pitch(current_pitch: f32, mouse_delta_y: f32, sensitivity: f32) -> f32 {
    (current_pitch - mouse_delta_y * sensitivity).clamp(-MAX_PITCH_RAD, MAX_PITCH_RAD)
}

/// Parallel-transports `prev_forward` from `prev_up` to `new_up`, re-orthogonalizes it
/// strictly perpendicular to `new_up`, and rotates by `yaw_delta` around `new_up`.
#[must_use]
pub fn parallel_transport_forward(
    prev_forward: DVec3,
    prev_up: DVec3,
    new_up: DVec3,
    yaw_delta: f64,
) -> DVec3 {
    let up = new_up.normalize_or_zero();
    let old_up = prev_up.normalize_or_zero();

    // Rotate forward smoothly with the minimal geodesic arc between `old_up` and `up`
    // so walking straight across poles or steep ridges induces zero roll or gimbal flip.
    let transported = if old_up.length_squared() > 0.5 && up.length_squared() > 0.5 {
        let dot = old_up.dot(up).clamp(-1.0, 1.0);
        if dot < 0.999_999_9 && dot > -0.999_999 {
            DQuat::from_rotation_arc(old_up, up) * prev_forward
        } else {
            prev_forward
        }
    } else {
        prev_forward
    };

    // Re-orthogonalize against `new_up`.
    let mut ortho_fwd = transported - up * transported.dot(up);
    if ortho_fwd.length_squared() < 1e-10 {
        let (_, north, _) = surface_basis(up);
        ortho_fwd = north;
    } else {
        ortho_fwd = ortho_fwd.normalize();
    }

    if yaw_delta.abs() > 0.0 {
        let yaw_rot = DQuat::from_axis_angle(up, yaw_delta);
        ortho_fwd = yaw_rot * ortho_fwd;
        ortho_fwd = (ortho_fwd - up * ortho_fwd.dot(up)).normalize();
    }

    ortho_fwd
}

/// Constructs a right-handed `DQuat` where local `+Y = local_up`, local `-Z = forward`, and local `+X = right`.
#[must_use]
pub fn orientation_from_up_forward(local_up: DVec3, forward: DVec3) -> DQuat {
    let up = local_up.normalize_or_zero();
    let mut fwd = forward - up * forward.dot(up);
    if fwd.length_squared() < 1e-10 {
        fwd = surface_basis(up).1;
    } else {
        fwd = fwd.normalize();
    }
    let right = fwd.cross(up).normalize();
    DQuat::from_mat3(&DMat3::from_cols(right, up, -fwd)).normalize()
}

/// Returns `true` when gameplay cursor capture/lock should be active (no egui menu open).
#[must_use]
pub const fn should_capture_cursor(cursor_locked: bool, ui: &UiOverlayState) -> bool {
    let any_menu_open = ui.show_inventory
        || ui.show_logistics_dashboard
        || ui.show_controls_help
        || ui.inspected_building_id.is_some();
    cursor_locked && !any_menu_open
}

/// Applies cursor grab/visibility only on state transitions so Bevy's `Changed<CursorOptions>`
/// does not trigger OS cursor re-grab syscalls every frame.
pub fn sync_cursor_options(mut cursor_opts: Mut<'_, CursorOptions>, capture: bool) {
    let desired_grab = if capture {
        CursorGrabMode::Locked
    } else {
        CursorGrabMode::None
    };
    let desired_visible = !capture;
    if cursor_opts.grab_mode != desired_grab {
        cursor_opts.grab_mode = desired_grab;
    }
    if cursor_opts.visible != desired_visible {
        cursor_opts.visible = desired_visible;
    }
}

/// Smoothly damps `current` toward `target` using frame-rate-independent exponential decay.
#[must_use]
pub fn exp_damp(current: f32, target: f32, lambda: f32, dt: f32) -> f32 {
    let alpha = 1.0 - (-lambda * dt.max(0.0)).exp();
    let next = current + (target - current) * alpha;
    if (target - next).abs() < 1e-4 {
        target
    } else {
        next
    }
}

/// Computes `PerspectiveProjection::near` (`>= 0.15` on surface), scaling smoothly with altitude
/// toward orbit to preserve depth-buffer precision across planetary scales.
#[must_use]
pub fn compute_camera_near_plane(camera_altitude_m: f64) -> f32 {
    let alt = camera_altitude_m.max(0.0) as f32;
    (0.15 + alt * 0.005).clamp(0.15, 25.0)
}

/// Clamps `candidate_cam_world` so its radial distance from the planet center is always
/// `>= terrain_radius(camera_dir) + 1.75m`, preventing underground or sea-bed clipping.
#[must_use]
pub fn clamp_camera_above_terrain(candidate_cam_world: DVec3, worldgen: &WorldGenerator) -> DVec3 {
    let cam_dir = candidate_cam_world.normalize_or_zero();
    if cam_dir.length_squared() < 0.5 {
        return candidate_cam_world;
    }
    let terrain_r = worldgen.surface_or_sea_position(cam_dir).length();
    let min_cam_r = terrain_r + f64::from(EYE_HEIGHT_M);
    if candidate_cam_world.length() < min_cam_r {
        cam_dir * min_cam_r
    } else {
        candidate_cam_world
    }
}

/// Filters tangent velocity by sampling terrain height & normal at the center and at 4
/// orthogonal horizontal offsets (`±east * collider_radius`, `±north * collider_radius`)
/// to prevent sideways clipping into steep cliffs and block climbing slopes steeper than
/// `max_slope_deg`.
#[must_use]
pub fn filter_steep_cliff_velocity(
    worldgen: &WorldGenerator,
    pos: DVec3,
    horiz_vel: DVec3,
    collider_radius: f64,
    max_slope_deg: f64,
) -> DVec3 {
    filter_steep_cliff_velocity_with(
        pos,
        horiz_vel,
        collider_radius,
        max_slope_deg,
        |dir| worldgen.sample_terrain_radius(dir),
        |dir| worldgen.sample_terrain_normal(dir),
    )
}

fn filter_steep_cliff_velocity_with<R, N>(
    pos: DVec3,
    horiz_vel: DVec3,
    collider_radius: f64,
    max_slope_deg: f64,
    sample_radius: R,
    sample_normal: N,
) -> DVec3
where
    R: Fn(DVec3) -> f64,
    N: Fn(DVec3) -> DVec3,
{
    let dir = pos.normalize_or_zero();
    if dir.length_squared() < 0.5 || horiz_vel.length_squared() < 1e-12 {
        return DVec3::ZERO;
    }

    let max_rad = max_slope_deg.to_radians();
    let max_cos = max_rad.cos();
    let max_tan = max_rad.tan();
    let probe_r = collider_radius.max(0.05);

    let center_r = sample_radius(dir);
    let player_r = pos.length();
    let ref_r = player_r.max(center_r);
    let mut vel = horiz_vel - dir * horiz_vel.dot(dir);

    // Block direct uphill motion when already standing on terrain steeper than max_slope_deg.
    let center_n = sample_normal(dir);
    if player_r <= center_r + 0.15 && center_n.dot(dir) < max_cos {
        let downhill_tan = center_n - dir * center_n.dot(dir);
        if downhill_tan.length_squared() > 1e-10 {
            let uphill_dir = -downhill_tan.normalize();
            let uphill_comp = vel.dot(uphill_dir);
            if uphill_comp > 0.0 {
                vel -= uphill_dir * uphill_comp;
            }
        }
    }

    // Probe 4 horizontal points around `collider_radius` to block cliff clipping & steep climbs.
    let slope_ref_r = if player_r > center_r + 0.08 {
        player_r
    } else {
        center_r
    };
    let (east, north, _) = surface_basis(dir);
    for offset in [
        east * probe_r,
        -east * probe_r,
        north * probe_r,
        -north * probe_r,
    ] {
        let offset_dir = offset.normalize();
        let toward_probe = vel.dot(offset_dir);
        if toward_probe <= 0.0 {
            continue;
        }
        let sample_dir = (dir * ref_r + offset).normalize();
        let probe_height = sample_radius(sample_dir);
        let cliff_rise_tan = (probe_height - player_r) / probe_r;
        let slope_rise_tan = (probe_height - slope_ref_r) / probe_r;
        let probe_n = sample_normal(sample_dir);
        let probe_steep_uphill = probe_height > slope_ref_r && probe_n.dot(sample_dir) < max_cos;

        if cliff_rise_tan > max_tan || slope_rise_tan > max_tan || probe_steep_uphill {
            vel -= offset_dir * toward_probe;
        }
    }

    vel
}

/// Spawns the meshless first-person player entity with kinematic `avian3d` capsule collider
/// and attaches `Camera3d` as a child at `(0.0, 1.75, 0.0)`.
pub fn setup_player_and_camera(
    mut commands: Commands,
    sim: Res<SimWorldRes>,
    mut origin: ResMut<FloatingOriginRes>,
    mut control: ResMut<PlayerControlState>,
) {
    origin.0.world_pos = sim.world.player.pos;
    let local_up = sim.world.player.pos.normalize_or_zero();
    let (_, initial_forward, _) = surface_basis(local_up);
    control.last_up = local_up;
    control.forward = initial_forward;
    control.pending_yaw_delta = 0.0;

    let rot = orientation_from_up_forward(local_up, initial_forward);
    let local_pos = origin.0.world_to_local(sim.world.player.pos);
    let local_rot = rot.as_quat();
    let segment_len = PLAYER_COLLIDER_HEIGHT_M - 2.0 * PLAYER_COLLIDER_RADIUS_M;

    commands
        .spawn((
            Transform::from_translation(local_pos).with_rotation(local_rot),
            Visibility::default(),
            WorldPos64 {
                pos: sim.world.player.pos,
                rot,
            },
            RigidBody::Kinematic,
            CustomPositionIntegration,
            Position(local_pos),
            Rotation(local_rot),
            Collider::compound(vec![(
                Vec3::new(0.0, PLAYER_COLLIDER_HEIGHT_M * 0.5, 0.0),
                Quat::IDENTITY,
                Collider::capsule(PLAYER_COLLIDER_RADIUS_M, segment_len),
            )]),
            PlayerEntity,
        ))
        .with_children(|parent| {
            parent.spawn((
                Camera3d::default(),
                // Disable MSAA (default 4x) to sustain 60+ FPS at 1440x860 on GTX 1650 DX12
                // and avoid MSAA resolve interactions with egui overlay passes.
                Msaa::Off,
                // Work around wgpu-core 27 DX12 multi-draw-indirect stride assertion (32 vs 20).
                NoIndirectDrawing,
                Tonemapping::AcesFitted,
                Exposure::BLENDER,
                DistanceFog {
                    color: Color::srgba(0.42, 0.66, 0.90, 0.85),
                    falloff: FogFalloff::Linear {
                        start: 120.0,
                        end: 1150.0,
                    },
                    directional_light_color: Color::srgba(1.0, 0.85, 0.60, 0.25),
                    directional_light_exponent: 8.0,
                },
                Projection::Perspective(PerspectiveProjection {
                    far: 40_000.0,
                    near: 0.15,
                    ..default()
                }),
                Transform::from_xyz(0.0, EYE_HEIGHT_M, 0.0),
                MainPlanetCamera,
            ));
        });
}

/// Grouped raw keyboard and mouse input resources plus floating origin and optional physics gizmos.
#[derive(SystemParam)]
pub struct InputDevices<'w> {
    pub keys: Res<'w, ButtonInput<KeyCode>>,
    pub mouse_buttons: Res<'w, ButtonInput<MouseButton>>,
    pub mouse_motion: Res<'w, AccumulatedMouseMotion>,
    pub mouse_scroll: Res<'w, AccumulatedMouseScroll>,
    pub origin: Res<'w, FloatingOriginRes>,
    pub gizmos: Option<ResMut<'w, GizmoConfigStore>>,
    pub egui_global: Option<ResMut<'w, bevy_egui::EguiGlobalSettings>>,
}

/// Grouped buffered gameplay action message writers.
#[derive(SystemParam)]
pub struct ActionWriters<'w> {
    pub harvest: MessageWriter<'w, HarvestOrStrikeMsg>,
    pub place: MessageWriter<'w, PlaceBuildingMsg>,
    pub belt: MessageWriter<'w, PlaceBeltMsg>,
    pub save: MessageWriter<'w, SparsePersistenceMsg>,
}

/// Resolves the default `ToolMode` matching an equipped hotbar item.
#[must_use]
pub fn tool_mode_for_hotbar_item(item: Option<planetory_sim::ItemKind>) -> ToolMode {
    match item {
        Some(planetory_sim::ItemKind::BeltConveyor) => ToolMode::BeltSpline,
        Some(planetory_sim::ItemKind::Inserter) => ToolMode::InserterLink,
        Some(planetory_sim::ItemKind::TrainTrack | planetory_sim::ItemKind::Locomotive) => {
            ToolMode::RailRoute
        }
        Some(planetory_sim::ItemKind::CargoShip) => ToolMode::ShippingRoute,
        Some(k) if BuildingKind::from_item(k).is_some() => ToolMode::BuildSelected,
        _ => ToolMode::HarvestOrCombat,
    }
}

/// Applies menu toggles (`E`/`Tab`/`I`/`F`/`Esc`/`L`/`F1`), quick tool switches (`Q`/`X`),
/// and `1..9` hotbar selection or hotbar binding while the `'E'` menu is open.
pub fn apply_menu_and_hotbar_keys(
    keys: &ButtonInput<KeyCode>,
    sim: &mut SimWorldRes,
    control: &mut PlayerControlState,
    ui: &mut UiOverlayState,
) {
    if keys.just_pressed(KeyCode::Escape)
        && (ui.show_inventory
            || ui.inspected_building_id.is_some()
            || ui.show_logistics_dashboard
            || ui.show_controls_help)
    {
        ui.show_inventory = false;
        ui.inspected_building_id = None;
        ui.show_logistics_dashboard = false;
        ui.show_controls_help = false;
        ui.selected_player_slot = None;
        return;
    }

    // `E` toggles the Minecraft-style player Inventory & Crafting menu (`Tab` / `I` remain aliases).
    // If a machine inspector window is currently open, `E` closes it cleanly.
    if keys.just_pressed(KeyCode::KeyE) {
        if ui.inspected_building_id.is_some() {
            ui.inspected_building_id = None;
        } else {
            ui.show_inventory = !ui.show_inventory;
            if !ui.show_inventory {
                ui.selected_player_slot = None;
            }
        }
    }

    if keys.just_pressed(KeyCode::Tab) || keys.just_pressed(KeyCode::KeyI) {
        ui.show_inventory = !ui.show_inventory;
        if !ui.show_inventory {
            ui.selected_player_slot = None;
        }
    }
    if keys.just_pressed(KeyCode::KeyL) {
        ui.show_logistics_dashboard = !ui.show_logistics_dashboard;
    }
    if keys.just_pressed(KeyCode::F1) {
        ui.show_controls_help = !ui.show_controls_help;
    }

    if !ui.egui_wants_keyboard && !ui.show_inventory {
        if keys.just_pressed(KeyCode::KeyQ) {
            control.tool_mode = ToolMode::HarvestOrCombat;
            control.pending_start_dir = None;
            control.pending_start_building = None;
            sim.last_status_msg = "Tool: Mine / Harvest / Attack".into();
        }
        if keys.just_pressed(KeyCode::KeyX) {
            control.pending_start_dir = None;
            control.pending_start_building = None;
            control.tool_mode = if control.tool_mode == ToolMode::Dismantle {
                tool_mode_for_hotbar_item(
                    sim.world
                        .player
                        .hotbar
                        .get(sim.world.player.selected_hotbar)
                        .copied()
                        .flatten(),
                )
            } else {
                ToolMode::Dismantle
            };
        }
    }

    // Hotbar selection keys 1..9 (or hotbar bind when an inventory slot is picked in the E menu).
    let digit_keys = [
        KeyCode::Digit1,
        KeyCode::Digit2,
        KeyCode::Digit3,
        KeyCode::Digit4,
        KeyCode::Digit5,
        KeyCode::Digit6,
        KeyCode::Digit7,
        KeyCode::Digit8,
        KeyCode::Digit9,
    ];
    for (idx, &k) in digit_keys.iter().enumerate() {
        if !keys.just_pressed(k) {
            continue;
        }
        if ui.show_inventory
            && let Some(sel_idx) = ui.selected_player_slot
            && let Some(st) = sim
                .world
                .player
                .inventory
                .slots
                .get(sel_idx)
                .and_then(|s| s.stack)
        {
            sim.world.player.hotbar[idx] = Some(st.kind);
            sim.last_status_msg = format!("Bound {} to Hotbar [{}]", st.kind.meta().name, idx + 1);
            continue;
        }
        sim.world.player.selected_hotbar = idx;
        control.pending_start_dir = None;
        control.pending_start_building = None;
        let item_opt = sim.world.player.hotbar.get(idx).copied().flatten();
        control.tool_mode = tool_mode_for_hotbar_item(item_opt);
    }
}

/// Applies `[F]` building inspection toggle around the aimed/player surface direction.
pub fn handle_inspect_building_key(
    keys: &ButtonInput<KeyCode>,
    sim: &SimWorldRes,
    control: &PlayerControlState,
    ui: &mut UiOverlayState,
) {
    if !keys.just_pressed(KeyCode::KeyF) {
        return;
    }
    if ui.inspected_building_id.is_some() {
        ui.inspected_building_id = None;
        return;
    }
    let inspect_dir = control.aim_dir.unwrap_or(sim.world.player.dir);
    let planet = sim.world.config;
    if let Some(bid) = sim
        .world
        .factory
        .find_nearest_building(inspect_dir, 14.0, &planet)
    {
        ui.show_inventory = false;
        ui.selected_player_slot = None;
        ui.inspected_building_id = Some(bid);
    }
}

/// Reads keyboard/mouse input, handles tool selection, cursor capture around menus,
/// spherical mouse-look deltas, and cursor raycast interactions.
pub fn handle_player_input_system(
    mut input: InputDevices,
    mut sim: ResMut<SimWorldRes>,
    mut control: ResMut<PlayerControlState>,
    mut ui: ResMut<UiOverlayState>,
    q_cam: Query<(&Camera, &GlobalTransform), With<MainPlanetCamera>>,
    mut q_window: Query<(&Window, &mut CursorOptions), With<PrimaryWindow>>,
    mut writers: ActionWriters,
) {
    let keys = &input.keys;
    let mouse_buttons = &input.mouse_buttons;
    let mouse_motion = &input.mouse_motion;
    let mouse_scroll = &input.mouse_scroll;
    let origin = &input.origin;
    let harvest_writer = &mut writers.harvest;
    let place_writer = &mut writers.place;
    let belt_writer = &mut writers.belt;
    let save_writer = &mut writers.save;

    apply_menu_and_hotbar_keys(keys, &mut sim, &mut control, &mut ui);

    if keys.just_pressed(KeyCode::F3)
        && let Some(ref mut store) = input.gizmos
    {
        let (gizmo_cfg, _) = store.config_mut::<PhysicsGizmos>();
        gizmo_cfg.enabled = !gizmo_cfg.enabled;
        sim.last_status_msg = format!(
            "Physics collider debug view: {}",
            if gizmo_cfg.enabled { "ON" } else { "OFF" }
        );
    }
    if keys.just_pressed(KeyCode::KeyM) {
        control.cursor_locked = !control.cursor_locked;
    }
    if keys.just_pressed(KeyCode::KeyG) {
        control.snap.enabled = !control.snap.enabled;
        sim.last_status_msg = format!(
            "Smart alignment snapping: {}",
            if control.snap.enabled { "ON" } else { "OFF" }
        );
    }
    if keys.just_pressed(KeyCode::KeyR) {
        control.build_yaw =
            (control.build_yaw + std::f32::consts::FRAC_PI_4) % std::f32::consts::TAU;
    }
    if keys.just_pressed(KeyCode::F5) {
        save_writer.write(SparsePersistenceMsg { is_save: true });
    }
    if keys.just_pressed(KeyCode::F9) {
        save_writer.write(SparsePersistenceMsg { is_save: false });
    }
    if keys.just_pressed(KeyCode::KeyV) {
        control.view_mode = match control.view_mode {
            CameraViewMode::FollowRocket(_) => CameraViewMode::SurfaceOrOrbitZoom,
            CameraViewMode::SurfaceOrOrbitZoom => {
                if let Some(rk) = sim.world.orbital.rockets.last() {
                    CameraViewMode::FollowRocket(rk.id)
                } else {
                    CameraViewMode::SurfaceOrOrbitZoom
                }
            }
        };
    }

    // Capture/lock cursor during focused gameplay and release it whenever any egui menu opens or window blurs/minimizes.
    let Ok((window, cursor_opts)) = q_window.single_mut() else {
        return;
    };
    let capture = should_capture_cursor(control.cursor_locked, &ui)
        && window.focused
        && window.resolution.physical_width() > 0
        && window.resolution.physical_height() > 0;
    sync_cursor_options(cursor_opts, capture);
    if let Some(ref mut egui_global) = input.egui_global {
        let want_egui_pointer = !capture;
        if egui_global.enable_cursor_icon_updates != want_egui_pointer {
            egui_global.enable_cursor_icon_updates = want_egui_pointer;
            egui_global
                .input_system_settings
                .run_write_window_pointer_moved_messages_system = want_egui_pointer;
            egui_global
                .input_system_settings
                .run_write_pointer_button_messages_system = want_egui_pointer;
            egui_global
                .input_system_settings
                .run_write_mouse_wheel_messages_system = want_egui_pointer;
        }
    }

    // Accumulate horizontal yaw around `local_up` and clamped vertical pitch when captured or RMB-dragging.
    let rmb_drag =
        mouse_buttons.pressed(MouseButton::Right) && !ui.egui_wants_pointer && !ui.show_inventory;
    if capture || rmb_drag {
        let delta = mouse_motion.delta;
        control.pending_yaw_delta -= f64::from(delta.x) * 0.0032;
        control.pitch = apply_clamped_pitch(control.pitch, delta.y, 0.0032);
    }

    // Exponentially damped pullback zoom target from eye position `(0.0, 1.75, 0.0)` to orbit.
    if mouse_scroll.delta.y.abs() > 1e-4 && !ui.egui_wants_pointer {
        let zoom_scale = control.target_zoom_distance.max(4.0) * 0.16;
        control.target_zoom_distance =
            (control.target_zoom_distance - mouse_scroll.delta.y * zoom_scale).clamp(0.0, 4800.0);
        if control.target_zoom_distance < 2.2 {
            control.target_zoom_distance = 0.0;
        }
    }

    // Movement intent relative to player's parallel-transported tangent frame.
    apply_movement_and_jump_input(keys, &mut ui);

    // Raycast from center crosshair (when captured) or cursor onto planet sphere.
    control.aim_dir = None;
    if let Ok((camera, cam_tf)) = q_cam.single() {
        let screen_pt = if capture {
            Vec2::new(window.width() * 0.5, window.height() * 0.5)
        } else if let Some(pos) = window.cursor_position() {
            pos
        } else {
            Vec2::new(window.width() * 0.5, window.height() * 0.5)
        };

        if let Ok(ray) = camera.viewport_to_world(cam_tf, screen_pt) {
            let ray_orig_world = origin.0.local_to_world(ray.origin);
            let ray_dir = ray.direction.as_dvec3().normalize();
            let hit_r = sim.world.config.radius + 3.0;
            if let Some(hit_world) = intersect_ray_sphere(ray_orig_world, ray_dir, hit_r) {
                control.aim_dir = Some(hit_world.normalize_or_zero());
            }
        }
    }

    // Inspect nearest building with `F`.
    handle_inspect_building_key(keys, &sim, &control, &mut ui);

    // Primary Left-Click world action (only when UI isn't capturing pointer).
    if mouse_buttons.just_pressed(MouseButton::Left)
        && !ui.egui_wants_pointer
        && !should_block_world_click(&ui)
        && let Some(aim_dir) = control.aim_dir
    {
        dispatch_primary_click(
            aim_dir,
            &mut sim,
            &mut control,
            harvest_writer,
            place_writer,
            belt_writer,
        );
    }
}

fn apply_movement_and_jump_input(keys: &ButtonInput<KeyCode>, ui: &mut UiOverlayState) {
    if !ui.egui_wants_keyboard {
        let mut fwd = 0.0_f32;
        let mut right = 0.0_f32;
        if keys.pressed(KeyCode::KeyW) {
            fwd += 1.0;
        }
        if keys.pressed(KeyCode::KeyS) {
            fwd -= 1.0;
        }
        if keys.pressed(KeyCode::KeyD) {
            right += 1.0;
        }
        if keys.pressed(KeyCode::KeyA) {
            right -= 1.0;
        }
        ui.player_move_intent = Vec3::new(right, 0.0, fwd);
        ui.player_sprint = keys.pressed(KeyCode::ShiftLeft) || keys.pressed(KeyCode::ShiftRight);
        if keys.just_pressed(KeyCode::Space) {
            ui.jump_requested = true;
        }
    } else {
        ui.player_move_intent = Vec3::ZERO;
        ui.jump_requested = false;
    }
}

const fn should_block_world_click(ui: &UiOverlayState) -> bool {
    ui.show_inventory
        || ui.show_logistics_dashboard
        || ui.show_controls_help
        || ui.inspected_building_id.is_some()
}

fn dispatch_primary_click(
    aim_dir: DVec3,
    sim: &mut SimWorldRes,
    control: &mut PlayerControlState,
    harvest_writer: &mut MessageWriter<HarvestOrStrikeMsg>,
    place_writer: &mut MessageWriter<PlaceBuildingMsg>,
    belt_writer: &mut MessageWriter<PlaceBeltMsg>,
) {
    let planet = sim.world.config;
    match control.tool_mode {
        ToolMode::HarvestOrCombat => {
            harvest_writer.write(HarvestOrStrikeMsg {
                target_dir: aim_dir,
            });
        }
        ToolMode::BuildSelected => {
            if let Some(Some(item)) = sim
                .world
                .player
                .hotbar
                .get(sim.world.player.selected_hotbar)
                && let Some(kind) = BuildingKind::from_item(*item)
            {
                place_writer.write(PlaceBuildingMsg {
                    kind,
                    target_dir: aim_dir,
                    yaw: control.build_yaw,
                });
            }
        }
        ToolMode::BeltSpline => {
            if let Some(start) = control.pending_start_dir.take() {
                belt_writer.write(PlaceBeltMsg {
                    start_dir: start,
                    end_dir: aim_dir,
                });
            } else {
                control.pending_start_dir = Some(aim_dir);
                sim.last_status_msg =
                    "Belt start pinned — click destination to complete spline".into();
            }
        }
        ToolMode::InserterLink => {
            let picked = sim
                .world
                .factory
                .find_nearest_building(aim_dir, 12.0, &planet);
            if let Some(bid) = picked {
                if let Some(src_id) = control.pending_start_building.take() {
                    match sim.world.factory.place_inserter(src_id, bid) {
                        Ok(id) => sim.last_status_msg = format!("Linked Inserter Arm #{id}"),
                        Err(e) => sim.last_status_msg = format!("Inserter: {e}"),
                    }
                } else {
                    control.pending_start_building = Some(bid);
                    sim.last_status_msg = format!("Inserter source #{bid} selected — click target");
                }
            }
        }
        ToolMode::RailRoute => {
            let picked = sim
                .world
                .factory
                .find_nearest_building(aim_dir, 14.0, &planet)
                .filter(|&id| {
                    sim.world
                        .factory
                        .get_building(id)
                        .is_some_and(|b| b.kind == BuildingKind::TrainStation)
                });
            if let Some(sid) = picked {
                if let Some(st_a) = control.pending_start_building.take() {
                    let wg = &sim.world.worldgen;
                    match sim.world.factory.create_train_route(st_a, sid, wg) {
                        Ok(tid) => sim.last_status_msg = format!("Dispatched Cargo Train #{tid}!"),
                        Err(e) => sim.last_status_msg = format!("Rail route: {e}"),
                    }
                } else {
                    control.pending_start_building = Some(sid);
                    sim.last_status_msg =
                        format!("Station #{sid} selected — click destination station");
                }
            }
        }
        ToolMode::ShippingRoute => {
            let picked = sim
                .world
                .factory
                .find_nearest_building(aim_dir, 16.0, &planet)
                .filter(|&id| {
                    sim.world
                        .factory
                        .get_building(id)
                        .is_some_and(|b| b.kind == BuildingKind::PortDock)
                });
            if let Some(pid) = picked {
                if let Some(port_a) = control.pending_start_building.take() {
                    let wg = &sim.world.worldgen;
                    match sim.world.factory.create_ship_route(port_a, pid, wg) {
                        Ok(sid) => sim.last_status_msg = format!("Launched Cargo Vessel #{sid}!"),
                        Err(e) => sim.last_status_msg = format!("Shipping route: {e}"),
                    }
                } else {
                    control.pending_start_building = Some(pid);
                    sim.last_status_msg =
                        format!("Harbor #{pid} selected — click destination harbor");
                }
            }
        }
        ToolMode::Dismantle => {
            if let Some(bid) = sim
                .world
                .factory
                .find_nearest_building(aim_dir, 12.0, &planet)
                && let Some(kind) = sim.world.factory.remove_building(bid)
            {
                let _ = sim.world.player.inventory.insert(kind.as_item(), 1);
                sim.last_status_msg = format!("Dismantled {:?} into inventory", kind);
            }
        }
    }
}

/// Query alias for player physics state mutated around `MoveAndSlide` inside a `ParamSet`.
type PlayerPhysicsQuery<'w, 's> = Query<
    'w,
    's,
    (
        Entity,
        &'static Collider,
        &'static mut WorldPos64,
        &'static mut Position,
        &'static mut Rotation,
    ),
    With<PlayerEntity>,
>;

/// Fixed-timestep (`FixedUpdate`) player locomotion: discrete jump with coyote time, radial
/// planetary gravity (`-g * local_up`), 4-point cliff/slope blocking (`50°`), `avian3d`
/// `MoveAndSlide` against static terrain/prop/building colliders, and parallel-transport orientation.
pub fn step_player_physics_system(
    time: Res<Time<Fixed>>,
    mut sim: ResMut<SimWorldRes>,
    origin: Res<FloatingOriginRes>,
    mut control: ResMut<PlayerControlState>,
    mut ui: ResMut<UiOverlayState>,
    mut physics_params: ParamSet<(PlayerPhysicsQuery, MoveAndSlide)>,
) {
    let dt = f64::from(time.delta_secs().clamp(0.0, 0.05));
    if dt <= 0.0 {
        return;
    }
    let (player_ent, player_collider, start_rot) = {
        let mut q_player = physics_params.p0();
        let Ok((ent, collider, wp, _, _)) = q_player.single_mut() else {
            return;
        };
        (ent, collider.clone(), wp.rot)
    };

    let planet = sim.world.config;
    let curr_up = sim.world.player.pos.normalize_or_zero();
    let curr_fwd = parallel_transport_forward(control.forward, control.last_up, curr_up, 0.0);
    let curr_right = curr_fwd.cross(curr_up).normalize_or_zero();

    // Update coyote grace timer: full window while grounded, counts down while airborne.
    if sim.world.player.is_grounded {
        sim.world.player.coyote_timer_s = PLAYER_COYOTE_TIME_S;
    } else {
        sim.world.player.coyote_timer_s = (sim.world.player.coyote_timer_s - dt as f32).max(0.0);
    }

    // Consume discrete jump input ONLY on `just_pressed(Space)` when grounded or within coyote window.
    let mut radial_vel = sim.world.player.vel.dot(curr_up);
    if ui.jump_requested {
        ui.jump_requested = false;
        if sim.world.player.is_grounded || sim.world.player.coyote_timer_s > 0.0 {
            radial_vel = PLAYER_JUMP_SPEED_MPS;
            sim.world.player.is_grounded = false;
            sim.world.player.coyote_timer_s = 0.0;
        }
    }

    // Apply radial planetary gravity (`-9.81 * local_up`) every FixedUpdate tick.
    radial_vel -= planet.surface_gravity * dt;

    // Horizontal tangent velocity filtered across 4 collider-radius probes against >50 deg slopes/cliffs.
    let speed = if ui.player_sprint { 32.0 } else { 15.0 };
    let move_vec = curr_right * f64::from(ui.player_move_intent.x)
        + curr_fwd * f64::from(ui.player_move_intent.z);
    let raw_horiz_vel = if move_vec.length_squared() > 1e-4 {
        move_vec.normalize() * speed
    } else {
        DVec3::ZERO
    };
    let filtered_horiz = filter_steep_cliff_velocity(
        &sim.world.worldgen,
        sim.world.player.pos,
        raw_horiz_vel,
        f64::from(PLAYER_COLLIDER_RADIUS_M),
        PLAYER_MAX_CLIMB_SLOPE_DEG,
    );

    // Run Avian MoveAndSlide in floating-origin space against active terrain/building/tree/ore/boulder colliders.
    let sweep_vel = (filtered_horiz + curr_up * radial_vel).as_vec3();
    let start_local_pos = origin.0.world_to_local(sim.world.player.pos);
    let start_local_rot = start_rot.as_quat();
    let curr_up_f32 = curr_up.as_vec3();
    let filter = SpatialQueryFilter::from_excluded_entities([player_ent]);
    let mut hit_static_floor = false;
    let slide_out = physics_params.p1().move_and_slide(
        &player_collider,
        start_local_pos,
        start_local_rot,
        sweep_vel,
        Duration::from_secs_f64(dt),
        &MoveAndSlideConfig::default(),
        &filter,
        |hit| {
            if hit.normal.dot(curr_up_f32) > 0.65 {
                hit_static_floor = true;
            }
            MoveAndSlideHitResponse::Accept
        },
    );

    // Reconcile resolved local position back to double-precision spherical coordinates + unified terrain height.
    let mut next_world_pos = origin.0.local_to_world(slide_out.position);
    let mut next_dir = next_world_pos.normalize_or_zero();
    if next_dir.length_squared() < 0.5 {
        next_dir = curr_up;
        next_world_pos = sim.world.player.pos;
    }

    let terrain_r = sim.world.worldgen.sample_terrain_radius(next_dir);
    let mut resolved_r = next_world_pos.length();
    if resolved_r < terrain_r {
        resolved_r = terrain_r;
        next_world_pos = next_dir * resolved_r;
    }

    let next_up = next_dir;
    let projected_radial = f64::from(slide_out.projected_velocity.dot(next_up.as_vec3()));
    if (radial_vel > 0.0 && projected_radial < radial_vel * 0.5)
        || (radial_vel < 0.0 && (resolved_r <= terrain_r + 1e-6 || hit_static_floor))
    {
        radial_vel = projected_radial;
    }

    let feet_dist_m = resolved_r - terrain_r;
    let landed_on_terrain = radial_vel <= 0.0 && feet_dist_m <= PLAYER_GROUND_SNAP_EPS_M;
    let landed_on_structure = hit_static_floor && projected_radial <= 0.0 && radial_vel <= 0.0;
    let is_grounded = landed_on_terrain || landed_on_structure;

    if is_grounded && radial_vel < 0.0 {
        radial_vel = 0.0;
    }
    if landed_on_terrain && !hit_static_floor {
        next_world_pos = next_dir * terrain_r;
    }

    let final_horiz = slide_out.projected_velocity.as_dvec3()
        - next_up * slide_out.projected_velocity.as_dvec3().dot(next_up);
    sim.world.player.pos = next_world_pos;
    sim.world.player.dir = next_dir;
    sim.world.player.vel = final_horiz + next_up * radial_vel;
    sim.world.player.is_grounded = is_grounded;

    // Parallel-transport forward against `local_up = player_world_pos.normalize()` and apply yaw.
    let yaw_delta = control.pending_yaw_delta;
    control.pending_yaw_delta = 0.0;
    control.forward =
        parallel_transport_forward(control.forward, control.last_up, next_up, yaw_delta);
    control.last_up = next_up;

    let player_rot = orientation_from_up_forward(next_up, control.forward);
    let mut q_player = physics_params.p0();
    if let Ok((_, _, mut player_wp, mut phys_pos, mut phys_rot)) = q_player.single_mut() {
        player_wp.pos = sim.world.player.pos;
        player_wp.rot = player_rot;
        phys_pos.0 = origin.0.world_to_local(sim.world.player.pos);
        phys_rot.0 = player_rot.as_quat();
    }
}

/// Query alias for the child camera's local transform and perspective projection.
type CameraTransformQuery<'w, 's> = Query<
    'w,
    's,
    (&'static mut Transform, &'static mut Projection),
    (With<MainPlanetCamera>, Without<PlayerEntity>),
>;

/// Runs in `PostUpdate` AFTER floating-origin recentering/transform sync and BEFORE
/// `TransformSystems::Propagate`: exponentially damps zoom, clamps camera above terrain,
/// and scales `PerspectiveProjection::near` cleanly with altitude.
pub fn sync_camera_zoom_and_projection_system(
    time: Res<Time>,
    sim: Res<SimWorldRes>,
    mut control: ResMut<PlayerControlState>,
    q_player: Query<&WorldPos64, With<PlayerEntity>>,
    mut q_cam: CameraTransformQuery,
) {
    let dt = time.delta_secs().clamp(0.0, 0.05);
    control.zoom_distance = exp_damp(
        control.zoom_distance,
        control.target_zoom_distance,
        10.0,
        dt,
    );

    let Ok(player_wp) = q_player.single() else {
        return;
    };
    let Ok((mut cam_tf, mut projection)) = q_cam.single_mut() else {
        return;
    };

    let player_pos = player_wp.pos;
    let player_rot = player_wp.rot;
    let local_up = player_pos.normalize_or_zero();
    let inv_player = player_rot.inverse();
    let eye_world = player_pos + local_up * f64::from(EYE_HEIGHT_M);

    let desired_cam_world = if let CameraViewMode::FollowRocket(rid) = control.view_mode
        && let Some(rk) = sim.world.orbital.rockets.iter().find(|r| r.id == rid)
    {
        let up = rk.pos.normalize_or_zero();
        let view_rot = surface_orientation(up, 0.0);
        let back = (view_rot * DVec3::Z) * 42.0 + up * 16.0;
        let world_cam = clamp_camera_above_terrain(rk.pos + back, &sim.world.worldgen);
        let local_cam = (inv_player * (world_cam - player_pos)).as_vec3();
        let local_target = (inv_player * (rk.pos - player_pos)).as_vec3();
        let local_up_rocket = (inv_player * up).as_vec3();
        *cam_tf = Transform::from_translation(local_cam).looking_at(local_target, local_up_rocket);
        world_cam
    } else {
        let pitch_rot = Quat::from_rotation_x(control.pitch);
        let desired = if control.zoom_distance < 0.05 {
            eye_world
        } else {
            let local_offset =
                pitch_rot * Vec3::new(0.0, control.zoom_distance * 0.25, control.zoom_distance);
            eye_world + (player_rot * local_offset.as_dvec3())
        };

        let clamped_cam_world = clamp_camera_above_terrain(desired, &sim.world.worldgen);
        let local_cam = (inv_player * (clamped_cam_world - player_pos)).as_vec3();
        cam_tf.translation = local_cam;
        if control.zoom_distance < 0.05 {
            cam_tf.rotation = pitch_rot;
        } else if clamped_cam_world.distance(desired) > 0.25 {
            // If terrain clamp lifted the camera over a hill, aim smoothly back toward the player eye.
            cam_tf.look_at(Vec3::new(0.0, EYE_HEIGHT_M, 0.0), Vec3::Y);
        } else {
            cam_tf.rotation = pitch_rot;
        }
        clamped_cam_world
    };

    let cam_alt = (desired_cam_world.length() - sim.world.config.radius).max(0.0);
    if let Projection::Perspective(ref mut persp) = *projection {
        persp.near = compute_camera_near_plane(cam_alt);
    }
}

/// Ray-sphere intersection returning the nearest hit in front of `origin` (`t > 0`).
#[must_use]
pub fn intersect_ray_sphere(origin: DVec3, dir: DVec3, radius: f64) -> Option<DVec3> {
    let b = origin.dot(dir);
    let c = origin.length_squared() - radius * radius;
    let disc = b * b - c;
    if disc < 0.0 {
        return None;
    }
    let sqrt_d = disc.sqrt();
    let t1 = -b - sqrt_d;
    let t2 = -b + sqrt_d;
    let t = if t1 > 0.1 {
        t1
    } else if t2 > 0.1 {
        t2
    } else {
        return None;
    };
    Some(origin + dir * t)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pitch_clamps_strictly_within_85_degrees_under_extreme_mouse_input() {
        let max_deg = MAX_PITCH_RAD.to_degrees();
        assert!((max_deg - 85.0).abs() < 1e-4);

        // Extreme negative and positive mouse deltas must clamp strictly to [-85, +85] degrees.
        let p_up = apply_clamped_pitch(0.0, -500_000.0, 0.01);
        let p_down = apply_clamped_pitch(0.0, 500_000.0, 0.01);
        assert!((p_up - MAX_PITCH_RAD).abs() < 1e-6);
        assert!((p_down + MAX_PITCH_RAD).abs() < 1e-6);
        assert!(p_up.to_degrees() <= 85.0 + 1e-4);
        assert!(p_down.to_degrees() >= -85.0 - 1e-4);
    }

    #[test]
    fn parallel_transport_keeps_forward_perpendicular_across_curved_sphere_and_poles() {
        let mut up = DVec3::new(0.0, 0.2, 0.98).normalize();
        let mut fwd = surface_basis(up).1;

        // Walk continuously over the North Pole and around a curved spherical arc with yaw turns.
        for step in 0..360 {
            let yaw_delta = if step % 30 == 0 { 0.12 } else { 0.0 };
            let next_up = (up + fwd * 0.025).normalize();
            fwd = parallel_transport_forward(fwd, up, next_up, yaw_delta);
            up = next_up;

            let dot = fwd.dot(up).abs();
            assert!(
                dot < 1e-5,
                "forward drifted out of tangent plane at step {step}: dot={dot}"
            );
            assert!((fwd.length() - 1.0).abs() < 1e-6);

            // Verify resulting basis aligns +Y with `up` and -Z with `fwd` with zero roll.
            let rot = orientation_from_up_forward(up, fwd);
            assert!((rot * DVec3::Y).distance(up) < 1e-6);
            assert!((rot * -DVec3::Z).distance(fwd) < 1e-6);
        }
    }

    #[test]
    fn cursor_capture_releases_when_any_egui_menu_is_open() {
        let mut ui = UiOverlayState::default();
        assert!(should_capture_cursor(true, &ui));
        assert!(!should_capture_cursor(false, &ui));

        ui.show_inventory = true;
        assert!(!should_capture_cursor(true, &ui));
        ui.show_inventory = false;

        ui.show_logistics_dashboard = true;
        assert!(!should_capture_cursor(true, &ui));
        ui.show_logistics_dashboard = false;

        ui.show_controls_help = true;
        assert!(!should_capture_cursor(true, &ui));
        ui.show_controls_help = false;

        ui.inspected_building_id = Some(42);
        assert!(!should_capture_cursor(true, &ui));
    }

    #[test]
    fn setup_attaches_camera_as_child_of_meshless_player_at_eye_height() {
        let mut app = App::new();
        app.add_plugins((MinimalPlugins, TransformPlugin))
            .init_resource::<SimWorldRes>()
            .init_resource::<FloatingOriginRes>()
            .init_resource::<PlayerControlState>()
            .add_systems(Startup, setup_player_and_camera);

        app.update();

        let world = app.world_mut();
        let (player_ent, cam_ent) = {
            let mut q_player =
                world.query_filtered::<(Entity, Option<&Mesh3d>, &Children), With<PlayerEntity>>();
            let (player_ent, mesh_opt, children) = q_player.single(world).unwrap();
            assert!(
                mesh_opt.is_none(),
                "player entity must not carry a visible capsule mesh"
            );
            assert_eq!(children.len(), 1);
            (player_ent, children[0])
        };

        let mut q_cam = world.query_filtered::<(&Transform, &ChildOf), With<MainPlanetCamera>>();
        let (cam_tf, child_of) = q_cam.get(world, cam_ent).unwrap();
        assert_eq!(child_of.parent(), player_ent);
        assert!((cam_tf.translation - Vec3::new(0.0, 1.75, 0.0)).length() < 1e-5);
    }

    #[test]
    fn camera_altitude_clamp_never_falls_below_terrain_plus_eye_height() {
        let cfg = planetory_sim::PlanetConfig::default();
        let worldgen = WorldGenerator::new(cfg);

        for dir in [
            DVec3::X,
            -DVec3::X,
            DVec3::Y,
            -DVec3::Y,
            DVec3::new(0.4, -0.7, 0.5).normalize(),
            worldgen.find_safe_spawn_dir(),
        ] {
            let terrain_r = worldgen.surface_or_sea_position(dir).length();
            // Underground candidate far below terrain surface.
            let underground = dir * (terrain_r - 80.0);
            let clamped = clamp_camera_above_terrain(underground, &worldgen);
            assert!(
                clamped.length() >= terrain_r + f64::from(EYE_HEIGHT_M) - 1e-6,
                "camera clipped below terrain at {dir:?}"
            );

            // High-altitude orbital candidate stays untouched above surface.
            let orbital = dir * (terrain_r + 900.0);
            let orbital_clamped = clamp_camera_above_terrain(orbital, &worldgen);
            assert!((orbital_clamped.length() - (terrain_r + 900.0)).abs() < 1e-6);
        }

        // Verify near-plane stays >= 0.15 on surface and scales smoothly with altitude.
        assert!(compute_camera_near_plane(0.0) >= 0.15);
        assert!(compute_camera_near_plane(2500.0) > compute_camera_near_plane(10.0));
    }

    fn build_physics_test_app() -> App {
        use crate::game::PlanetoryHeadlessPlugin;
        use bevy::time::TimeUpdateStrategy;

        let mut app = App::new();
        app.insert_resource(TimeUpdateStrategy::ManualDuration(Duration::from_secs_f64(
            1.0 / 60.0,
        )))
        .add_plugins((MinimalPlugins, TransformPlugin, PlanetoryHeadlessPlugin))
        .add_systems(Startup, setup_player_and_camera)
        .add_systems(FixedUpdate, step_player_physics_system);
        app.finish();
        app.cleanup();
        app
    }

    #[test]
    fn holding_space_continuously_for_20_ticks_triggers_single_jump() {
        let mut app = build_physics_test_app();
        app.update(); // Startup & settle initial frame.

        let mut keys = ButtonInput::<KeyCode>::default();
        keys.press(KeyCode::Space);

        // Hold Space continuously for 20 fixed ticks (`pressed` is true on every tick;
        // `just_pressed` is true only on tick 0).
        let mut max_alt = 0.0_f64;
        for tick in 0..20 {
            if tick > 0 {
                keys.clear_just_pressed(KeyCode::Space);
            }
            assert!(keys.pressed(KeyCode::Space));
            {
                let mut ui = app.world_mut().resource_mut::<UiOverlayState>();
                apply_movement_and_jump_input(&keys, &mut ui);
            }
            app.update();

            let sim = app.world().resource::<SimWorldRes>();
            let terrain_r = sim
                .world
                .worldgen
                .sample_terrain_radius(sim.world.player.dir);
            let alt = sim.world.player.pos.length() - terrain_r;
            max_alt = max_alt.max(alt);

            if tick == 0 {
                assert!(
                    !sim.world.player.is_grounded,
                    "is_grounded must immediately become false on jump"
                );
            }
        }

        // Single jump with v0=6.2 m/s, g=9.81 m/s^2 peaks around ~1.96m (bounded well below 3m).
        assert!(
            max_alt > 0.5 && max_alt < 2.2,
            "single jump height must be bounded ballistic arc, got max_alt={max_alt}"
        );

        // Even if jump_requested is somehow re-asserted mid-air while climbing, no infinite flight occurs.
        {
            let mut ui = app.world_mut().resource_mut::<UiOverlayState>();
            ui.jump_requested = true;
        }
        app.update();
        let sim = app.world().resource::<SimWorldRes>();
        let terrain_r = sim
            .world
            .worldgen
            .sample_terrain_radius(sim.world.player.dir);
        let alt_after = sim.world.player.pos.length() - terrain_r;
        assert!(
            alt_after < 2.2,
            "airborne jump request must not produce upward flight, got {alt_after}"
        );
    }

    #[test]
    fn player_above_terrain_falls_under_radial_gravity_and_settles_grounded() {
        let mut app = build_physics_test_app();
        app.update();

        // Place player 15m above terrain in freefall.
        {
            let mut sim = app.world_mut().resource_mut::<SimWorldRes>();
            let dir = sim.world.player.dir;
            let terrain_r = sim.world.worldgen.sample_terrain_radius(dir);
            sim.world.player.pos = dir * (terrain_r + 15.0);
            sim.world.player.vel = DVec3::ZERO;
            sim.world.player.is_grounded = false;
            sim.world.player.coyote_timer_s = 0.0;
        }

        // Simulate 160 ticks (~2.67s at 60 Hz; freefall from 15m under 9.81 m/s^2 takes ~1.75s).
        for _ in 0..160 {
            app.update();
        }

        let sim = app.world().resource::<SimWorldRes>();
        let terrain_r = sim
            .world
            .worldgen
            .sample_terrain_radius(sim.world.player.dir);
        let final_alt = (sim.world.player.pos.length() - terrain_r).abs();
        assert!(
            sim.world.player.is_grounded,
            "player must settle grounded after landing; alt={final_alt}"
        );
        assert!(
            final_alt <= PLAYER_GROUND_SNAP_EPS_M,
            "player feet must rest at terrain_radius, off by {final_alt}"
        );
    }

    #[test]
    fn walking_horizontally_into_static_building_collider_stops_penetration() {
        let mut app = build_physics_test_app();
        app.update(); // Startup + initial FixedPostUpdate so Avian spatial index initializes.

        // Spawn a 4x4x4m static building collider 3.0m directly ahead along player's forward vector.
        let (wall_world_pos, wall_local_pos, wall_rot, player_start_pos, fwd_dir) = {
            let sim = app.world().resource::<SimWorldRes>();
            let origin = app.world().resource::<FloatingOriginRes>();
            let control = app.world().resource::<PlayerControlState>();
            let player_pos = sim.world.player.pos;
            let up = player_pos.normalize();
            let fwd = control.forward.normalize();
            let wall_world = player_pos + fwd * 3.0 + up * 2.0;
            let wall_local = origin.0.world_to_local(wall_world);
            let rot = orientation_from_up_forward(up, fwd).as_quat();
            (wall_world, wall_local, rot, player_pos, fwd)
        };

        app.world_mut().spawn((
            Transform::from_translation(wall_local_pos).with_rotation(wall_rot),
            WorldPos64 {
                pos: wall_world_pos,
                rot: DQuat::IDENTITY,
            },
            RigidBody::Static,
            Collider::cuboid(4.0, 4.0, 4.0),
            Position(wall_local_pos),
            Rotation(wall_rot),
        ));

        // Let Avian index the new static collider in FixedPostUpdate before walking forward.
        app.update();

        // Walk continuously toward the static building for 45 ticks (would travel ~11.25m unobstructed).
        {
            let mut ui = app.world_mut().resource_mut::<UiOverlayState>();
            ui.player_move_intent = Vec3::new(0.0, 0.0, 1.0);
        }
        for _ in 0..45 {
            app.update();
        }

        let sim = app.world().resource::<SimWorldRes>();
        let traveled_along_fwd = (sim.world.player.pos - player_start_pos).dot(fwd_dir);
        // Wall front face is at 3.0 - 2.0 = 1.0m, capsule radius = 0.4m => max forward travel ~0.6m.
        assert!(
            traveled_along_fwd < 0.85,
            "player penetrated static building collider! traveled={traveled_along_fwd}"
        );
    }

    #[test]
    fn steep_slope_and_four_point_cliff_filter_blocks_over_50_degrees() {
        let up = DVec3::Y;
        let r_base = 1500.0;
        let pos = up * r_base;
        let (east, north, _) = surface_basis(up);

        // Synthetic terrain with flat west/north/south and a 65-degree cliff wall to the east.
        let cliff_angle_tan = 65.0_f64.to_radians().tan();
        let sample_radius = |dir: DVec3| -> f64 {
            let e_dist = dir.dot(east) * r_base;
            if e_dist > 0.1 {
                r_base + (e_dist - 0.1) * cliff_angle_tan
            } else {
                r_base
            }
        };
        let sample_normal = |dir: DVec3| -> DVec3 {
            let e_dist = dir.dot(east) * r_base;
            if e_dist > 0.1 {
                (up - east * cliff_angle_tan).normalize()
            } else {
                up
            }
        };

        // Walking straight east into 65-deg cliff is blocked while north sliding remains free.
        let filtered_east = filter_steep_cliff_velocity_with(
            pos,
            east * 10.0,
            0.4,
            50.0,
            sample_radius,
            sample_normal,
        );
        assert!(
            filtered_east.length() < 1e-6,
            "expected >50 deg cliff to block uphill velocity, got {filtered_east:?}"
        );

        let filtered_diag = filter_steep_cliff_velocity_with(
            pos,
            (east + north).normalize() * 10.0,
            0.4,
            50.0,
            sample_radius,
            sample_normal,
        );
        assert!(filtered_diag.dot(east).abs() < 1e-6);
        assert!(filtered_diag.dot(north) > 5.0);

        // A gentle 35-degree hill remains climbable.
        let gentle_tan = 35.0_f64.to_radians().tan();
        let filtered_gentle = filter_steep_cliff_velocity_with(
            pos,
            east * 10.0,
            0.4,
            50.0,
            |dir| r_base + (dir.dot(east) * r_base).max(0.0) * gentle_tan,
            |_| (up - east * gentle_tan).normalize(),
        );
        assert!(
            filtered_gentle.dot(east) > 9.9,
            "expected 35 deg slope to stay climbable, got {filtered_gentle:?}"
        );
    }

    #[test]
    fn key_e_toggles_inventory_crafting_menu_and_esc_closes_overlays() {
        let mut keys = ButtonInput::<KeyCode>::default();
        let mut sim = SimWorldRes::default();
        let mut control = PlayerControlState::default();
        let mut ui = UiOverlayState::default();

        // Press E -> opens the 'E' Inventory & Crafting menu.
        keys.press(KeyCode::KeyE);
        apply_menu_and_hotbar_keys(&keys, &mut sim, &mut control, &mut ui);
        assert!(ui.show_inventory);
        assert!(!should_capture_cursor(control.cursor_locked, &ui));

        // Pressing E again closes it and clears slot selection.
        ui.selected_player_slot = Some(3);
        keys.release(KeyCode::KeyE);
        keys.clear();
        keys.press(KeyCode::KeyE);
        apply_menu_and_hotbar_keys(&keys, &mut sim, &mut control, &mut ui);
        assert!(!ui.show_inventory);
        assert_eq!(ui.selected_player_slot, None);
        assert!(should_capture_cursor(control.cursor_locked, &ui));

        // Opening E menu + pressing Escape closes all overlays cleanly.
        ui.show_inventory = true;
        ui.show_logistics_dashboard = true;
        keys.clear();
        keys.press(KeyCode::Escape);
        apply_menu_and_hotbar_keys(&keys, &mut sim, &mut control, &mut ui);
        assert!(!ui.show_inventory);
        assert!(!ui.show_logistics_dashboard);
    }

    #[test]
    fn hotbar_digits_select_tool_or_bind_selected_inventory_slot_in_e_menu() {
        let mut keys = ButtonInput::<KeyCode>::default();
        let mut sim = SimWorldRes::default();
        let mut control = PlayerControlState::default();
        let mut ui = UiOverlayState::default();

        // Pressing Q switches to hand/mine mode; pressing Digit6 selects BeltConveyor -> BeltSpline.
        keys.press(KeyCode::KeyQ);
        apply_menu_and_hotbar_keys(&keys, &mut sim, &mut control, &mut ui);
        assert_eq!(control.tool_mode, ToolMode::HarvestOrCombat);

        keys.clear();
        keys.press(KeyCode::Digit6);
        apply_menu_and_hotbar_keys(&keys, &mut sim, &mut control, &mut ui);
        assert_eq!(sim.world.player.selected_hotbar, 5);
        assert_eq!(control.tool_mode, ToolMode::BeltSpline);

        // When E menu is open with a selected inventory slot, Digit9 binds that item into slot 9.
        ui.show_inventory = true;
        let expected_kind = sim.world.player.inventory.slots[0].stack.unwrap().kind;
        ui.selected_player_slot = Some(0);
        keys.clear();
        keys.press(KeyCode::Digit9);
        apply_menu_and_hotbar_keys(&keys, &mut sim, &mut control, &mut ui);
        assert_eq!(sim.world.player.hotbar[8], Some(expected_kind));
    }

    #[test]
    fn sync_cursor_options_only_marks_changed_when_capture_state_transitions() {
        #[derive(Resource, Default)]
        struct DesiredCapture(bool);

        #[derive(Resource, Default)]
        struct CursorChangedCount(u32);

        fn apply_cursor(
            desired: Res<DesiredCapture>,
            mut q: Query<&mut CursorOptions, With<PrimaryWindow>>,
        ) {
            if let Ok(opts) = q.single_mut() {
                sync_cursor_options(opts, desired.0);
            }
        }

        fn count_cursor_changes(
            mut count: ResMut<CursorChangedCount>,
            q_changed: Query<Entity, (With<PrimaryWindow>, Changed<CursorOptions>)>,
        ) {
            count.0 += q_changed.iter().count() as u32;
        }

        let mut app = App::new();
        app.insert_resource(DesiredCapture(false));
        app.insert_resource(CursorChangedCount::default());
        app.world_mut()
            .spawn((Window::default(), CursorOptions::default(), PrimaryWindow));
        app.add_systems(Update, (apply_cursor, count_cursor_changes).chain());

        // Settle initial spawn Added/Changed tick before testing capture transitions.
        app.update();
        app.world_mut().resource_mut::<CursorChangedCount>().0 = 0;

        // Tick 2 transitions None->Locked: Changed<CursorOptions> fires once.
        app.world_mut().resource_mut::<DesiredCapture>().0 = true;
        app.update();
        assert_eq!(app.world().resource::<CursorChangedCount>().0, 1);

        // Tick 3 keeps capture=true: Changed<CursorOptions> must NOT fire repeatedly.
        app.update();
        assert_eq!(app.world().resource::<CursorChangedCount>().0, 1);

        // Tick 4 transitions Locked->None: Changed<CursorOptions> fires once more.
        app.world_mut().resource_mut::<DesiredCapture>().0 = false;
        app.update();
        assert_eq!(app.world().resource::<CursorChangedCount>().0, 2);

        // Tick 5 keeps capture=false: Changed<CursorOptions> must stay silent.
        app.update();
        assert_eq!(app.world().resource::<CursorChangedCount>().0, 2);
    }
}
