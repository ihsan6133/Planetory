//! True first-person spherical planetary player controller using Levi-Civita parallel transport
//! for roll-free mouse-look across curved hills and poles, child eye camera at `(0.0, 1.75, 0.0)`,
//! and cursor capture management around `bevy_egui` menus.

use bevy::{
    ecs::system::SystemParam,
    input::mouse::{AccumulatedMouseMotion, AccumulatedMouseScroll},
    prelude::*,
    render::view::NoIndirectDrawing,
    window::{CursorGrabMode, CursorOptions, PrimaryWindow},
};
use glam::{DMat3, DQuat, DVec3};
use planetory_sim::{
    BuildingKind, WorldGenerator, great_circle_distance, surface_basis, surface_orientation,
};

use super::state::{
    CameraViewMode, FloatingOriginRes, HarvestOrStrikeMsg, PlaceBeltMsg, PlaceBuildingMsg,
    PlayerControlState, SimWorldRes, SparsePersistenceMsg, ToolMode, UiOverlayState, WorldPos64,
};

/// Eye height above the player entity's local origin in meters (`+Y` along planetary up).
pub const EYE_HEIGHT_M: f32 = 1.75;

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

/// Spawns the meshless first-person player entity and attaches `Camera3d` as a child at `(0.0, 1.75, 0.0)`.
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

    commands
        .spawn((
            Transform::from_rotation(rot.as_quat()),
            Visibility::default(),
            WorldPos64 {
                pos: sim.world.player.pos,
                rot,
            },
            PlayerEntity,
        ))
        .with_children(|parent| {
            parent.spawn((
                Camera3d::default(),
                // Work around wgpu-core 27 DX12 multi-draw-indirect stride assertion (32 vs 20).
                NoIndirectDrawing,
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

/// Grouped raw keyboard and mouse input resources plus floating origin.
#[derive(SystemParam)]
pub struct InputDevices<'w> {
    pub keys: Res<'w, ButtonInput<KeyCode>>,
    pub mouse_buttons: Res<'w, ButtonInput<MouseButton>>,
    pub mouse_motion: Res<'w, AccumulatedMouseMotion>,
    pub mouse_scroll: Res<'w, AccumulatedMouseScroll>,
    pub origin: Res<'w, FloatingOriginRes>,
}

/// Grouped buffered gameplay action message writers.
#[derive(SystemParam)]
pub struct ActionWriters<'w> {
    pub harvest: MessageWriter<'w, HarvestOrStrikeMsg>,
    pub place: MessageWriter<'w, PlaceBuildingMsg>,
    pub belt: MessageWriter<'w, PlaceBeltMsg>,
    pub save: MessageWriter<'w, SparsePersistenceMsg>,
}

/// Reads keyboard/mouse input, handles tool selection, cursor capture around menus,
/// spherical mouse-look deltas, and cursor raycast interactions.
pub fn handle_player_input_system(
    input: InputDevices,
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

    // Toggle UI windows cleanly.
    if keys.just_pressed(KeyCode::Tab) || keys.just_pressed(KeyCode::KeyI) {
        ui.show_inventory = !ui.show_inventory;
    }
    if keys.just_pressed(KeyCode::KeyL) {
        ui.show_logistics_dashboard = !ui.show_logistics_dashboard;
    }
    if keys.just_pressed(KeyCode::F1) {
        ui.show_controls_help = !ui.show_controls_help;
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

    // Hotbar selection keys 1..9.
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
        if keys.just_pressed(k) {
            sim.world.player.selected_hotbar = idx;
            control.pending_start_dir = None;
            control.pending_start_building = None;
            if let Some(Some(item)) = sim.world.player.hotbar.get(idx) {
                control.tool_mode = if *item == planetory_sim::ItemKind::BeltConveyor {
                    ToolMode::BeltSpline
                } else if *item == planetory_sim::ItemKind::Inserter {
                    ToolMode::InserterLink
                } else {
                    ToolMode::BuildSelected
                };
            }
        }
    }

    // Capture/lock cursor during gameplay and release it whenever any egui menu is open.
    let capture = should_capture_cursor(control.cursor_locked, &ui);
    let Ok((window, mut cursor_opts)) = q_window.single_mut() else {
        return;
    };
    if capture {
        cursor_opts.grab_mode = CursorGrabMode::Locked;
        cursor_opts.visible = false;
    } else {
        cursor_opts.grab_mode = CursorGrabMode::None;
        cursor_opts.visible = true;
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
        ui.player_jetpack = keys.pressed(KeyCode::Space);
    } else {
        ui.player_move_intent = Vec3::ZERO;
        ui.player_jetpack = false;
    }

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

    // Inspect nearest building with `E`.
    if keys.just_pressed(KeyCode::KeyE) {
        let inspect_dir = control.aim_dir.unwrap_or(sim.world.player.dir);
        let radius = sim.world.config;
        if let Some(bid) = sim
            .world
            .factory
            .find_nearest_building(inspect_dir, 14.0, &radius)
        {
            ui.inspected_building_id = Some(bid);
        } else {
            ui.inspected_building_id = None;
        }
    }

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

/// Fixed-timestep (`FixedUpdate`) player locomotion, spherical gravity/jetpack physics,
/// and parallel-transport orientation update on `PlayerEntity`'s `WorldPos64`.
pub fn step_player_physics_system(
    time: Res<Time<Fixed>>,
    mut sim: ResMut<SimWorldRes>,
    mut control: ResMut<PlayerControlState>,
    ui: Res<UiOverlayState>,
    mut q_player: Query<&mut WorldPos64, With<PlayerEntity>>,
) {
    let dt = f64::from(time.delta_secs().clamp(0.0, 0.05));
    let planet = sim.world.config;

    // 1. Move along the player's current tangent frame.
    let curr_up = sim.world.player.pos.normalize_or_zero();
    let curr_fwd = parallel_transport_forward(control.forward, control.last_up, curr_up, 0.0);
    let curr_right = curr_fwd.cross(curr_up).normalize_or_zero();

    let speed = if ui.player_sprint { 32.0 } else { 15.0 };
    let move_vec = curr_right * f64::from(ui.player_move_intent.x)
        + curr_fwd * f64::from(ui.player_move_intent.z);
    if move_vec.length_squared() > 1e-4 {
        let next_pos = sim.world.player.pos + move_vec.normalize() * speed * dt;
        sim.world.player.dir = next_pos.normalize_or_zero();
    }

    // 2. Jetpack vertical hover & gravity return to ground surface (feet at ground_r, eyes +1.75m).
    let ground_pos = sim
        .world
        .worldgen
        .surface_or_sea_position(sim.world.player.dir);
    let ground_r = ground_pos.length();
    let current_r = sim.world.player.pos.length().max(ground_r);
    let mut alt_above_ground = current_r - ground_r;

    let player_up = sim.world.player.dir;
    if ui.player_jetpack && sim.world.player.jetpack_fuel > 0.0 {
        sim.world.player.vel += player_up * (26.0 * dt);
        sim.world.player.jetpack_fuel =
            (sim.world.player.jetpack_fuel - (18.0 * dt) as f32).max(0.0);
    } else {
        sim.world.player.vel -= player_up * (planet.surface_gravity * 1.6 * dt);
        if alt_above_ground < 0.4 {
            sim.world.player.jetpack_fuel =
                (sim.world.player.jetpack_fuel + (28.0 * dt) as f32).min(100.0);
        }
    }

    let radial_v = sim.world.player.vel.dot(sim.world.player.dir);
    alt_above_ground += radial_v * dt;
    if alt_above_ground <= 0.0 {
        alt_above_ground = 0.0;
        sim.world.player.vel = DVec3::ZERO;
    }
    sim.world.player.pos = sim.world.player.dir * (ground_r + alt_above_ground);

    // 3. Parallel-transport forward against `local_up = player_world_pos.normalize()` and apply yaw.
    let local_up = sim.world.player.pos.normalize_or_zero();
    let yaw_delta = control.pending_yaw_delta;
    control.pending_yaw_delta = 0.0;
    control.forward =
        parallel_transport_forward(control.forward, control.last_up, local_up, yaw_delta);
    control.last_up = local_up;

    let player_rot = orientation_from_up_forward(local_up, control.forward);
    if let Ok(mut player_wp) = q_player.single_mut() {
        player_wp.pos = sim.world.player.pos;
        player_wp.rot = player_rot;
    }

    let _ = great_circle_distance;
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
}
