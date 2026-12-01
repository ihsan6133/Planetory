//! Spherical first-person movement & jetpack physics, smooth surface-to-orbit camera zoom,
//! rocket-follow tracking, and spherical raycast cursor targeting.

use bevy::{
    ecs::system::SystemParam,
    input::mouse::{AccumulatedMouseMotion, AccumulatedMouseScroll},
    prelude::*,
    render::view::NoIndirectDrawing,
    window::{CursorGrabMode, CursorOptions, PrimaryWindow},
};
use glam::DVec3;
use planetory_sim::{BuildingKind, great_circle_distance, surface_orientation};

use super::state::{
    CameraViewMode, FloatingOriginRes, HarvestOrStrikeMsg, PlaceBeltMsg, PlaceBuildingMsg,
    PlayerControlState, SimWorldRes, SparsePersistenceMsg, ToolMode, UiOverlayState, WorldPos64,
};

/// Marker component for the active 3D player/orbital camera.
#[derive(Component)]
pub struct MainPlanetCamera;

/// Marker component for the visible 3D player avatar mesh (shown when zoomed out from FPS).
#[derive(Component)]
pub struct PlayerAvatarMesh;

/// Spawns the camera and player avatar capsule relative to initial floating origin.
pub fn setup_player_and_camera(
    mut commands: Commands,
    mut meshes: ResMut<Assets<Mesh>>,
    mut mats: ResMut<Assets<StandardMaterial>>,
    sim: Res<SimWorldRes>,
    mut origin: ResMut<FloatingOriginRes>,
) {
    origin.0.world_pos = sim.world.player.pos;
    let rot = surface_orientation(sim.world.player.dir, 0.0);

    commands.spawn((
        Mesh3d(meshes.add(Capsule3d::new(0.42, 1.1))),
        MeshMaterial3d(mats.add(StandardMaterial {
            base_color: Color::srgb(0.95, 0.52, 0.12),
            perceptual_roughness: 0.5,
            ..default()
        })),
        Transform::default(),
        WorldPos64 {
            pos: sim.world.player.pos,
            rot,
        },
        PlayerAvatarMesh,
    ));

    commands.spawn((
        Camera3d::default(),
        // Work around wgpu-core 27 DX12 multi-draw-indirect stride assertion (32 vs 20).
        NoIndirectDrawing,
        Projection::Perspective(PerspectiveProjection {
            far: 40_000.0,
            near: 0.15,
            ..default()
        }),
        Transform::from_xyz(0.0, 10.0, 18.0).looking_at(Vec3::ZERO, Vec3::Y),
        MainPlanetCamera,
    ));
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

/// Reads keyboard/mouse input, handles tool selection & cursor raycast interactions,
/// and dispatches buffered simulation messages.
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
        if ui.show_inventory {
            control.cursor_locked = false;
        }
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

    // Apply cursor lock state cleanly on Windows.
    let Ok((window, mut cursor_opts)) = q_window.single_mut() else {
        return;
    };
    if control.cursor_locked {
        cursor_opts.grab_mode = CursorGrabMode::Locked;
        cursor_opts.visible = false;
    } else {
        cursor_opts.grab_mode = CursorGrabMode::None;
        cursor_opts.visible = true;
    }

    // Mouse look when cursor is locked OR right-dragging outside egui windows.
    let rmb_drag = mouse_buttons.pressed(MouseButton::Right) && !ui.egui_wants_pointer;
    if control.cursor_locked || rmb_drag {
        let delta = mouse_motion.delta;
        control.yaw -= delta.x * 0.0045;
        control.pitch = (control.pitch - delta.y * 0.0045).clamp(-1.42, 1.35);
    }

    // Smooth exponential scroll-zoom from First-Person (0m) all the way to Orbital Altitude (4500m).
    if mouse_scroll.delta.y.abs() > 1e-4 && !ui.egui_wants_pointer {
        let zoom_scale = (control.zoom_distance.max(4.0)) * 0.16;
        control.zoom_distance =
            (control.zoom_distance - mouse_scroll.delta.y * zoom_scale).clamp(0.0, 4800.0);
        if control.zoom_distance < 2.2 {
            control.zoom_distance = 0.0;
        }
    }

    // Movement intent relative to camera yaw on spherical tangent plane.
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

    // Raycast from camera cursor (or center crosshair if locked) onto planet sphere.
    control.aim_dir = None;
    if let Ok((camera, cam_tf)) = q_cam.single() {
        let screen_pt = if control.cursor_locked {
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
            control.cursor_locked = false;
        } else {
            ui.inspected_building_id = None;
        }
    }

    // Primary Left-Click world action (only when UI isn't capturing pointer).
    if mouse_buttons.just_pressed(MouseButton::Left)
        && !ui.egui_wants_pointer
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

/// Integrates spherical walking/jetpack movement along the planet surface normal
/// and updates the camera transform for First-Person, Orbital Zoom, or Rocket-Follow view.
pub fn update_player_and_camera_system(
    time: Res<Time>,
    mut sim: ResMut<SimWorldRes>,
    control: Res<PlayerControlState>,
    ui: Res<UiOverlayState>,
    origin: Res<FloatingOriginRes>,
    mut q_avatar: Query<(&mut WorldPos64, &mut Visibility), With<PlayerAvatarMesh>>,
    mut q_cam: Query<&mut Transform, (With<MainPlanetCamera>, Without<PlayerAvatarMesh>)>,
) {
    let dt = f64::from(time.delta_secs().clamp(0.0, 0.05));
    let planet = sim.world.config;

    // Move player along local tangent frame aligned to gravity normal.
    let rot = surface_orientation(sim.world.player.dir, f64::from(control.yaw));
    let local_right = rot * DVec3::X;
    let local_fwd = rot * -DVec3::Z;

    let speed = if ui.player_sprint { 32.0 } else { 15.0 };
    let move_vec = local_right * f64::from(ui.player_move_intent.x)
        + local_fwd * f64::from(ui.player_move_intent.z);
    if move_vec.length_squared() > 1e-4 {
        let next_pos = sim.world.player.pos + move_vec.normalize() * speed * dt;
        sim.world.player.dir = next_pos.normalize_or_zero();
    }

    // Jetpack vertical hover & gravity return to surface.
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
        if alt_above_ground < 2.2 {
            sim.world.player.jetpack_fuel =
                (sim.world.player.jetpack_fuel + (28.0 * dt) as f32).min(100.0);
        }
    }

    let radial_v = sim.world.player.vel.dot(sim.world.player.dir);
    alt_above_ground += radial_v * dt;
    if alt_above_ground <= 1.8 {
        alt_above_ground = 1.8;
        sim.world.player.vel = DVec3::ZERO;
    }
    sim.world.player.pos = sim.world.player.dir * (ground_r + alt_above_ground);

    if let Ok((mut avatar_wp, mut avatar_vis)) = q_avatar.single_mut() {
        avatar_wp.pos = sim.world.player.pos;
        avatar_wp.rot = rot;
        *avatar_vis = if control.zoom_distance < 2.0
            && control.view_mode == CameraViewMode::SurfaceOrOrbitZoom
        {
            Visibility::Hidden
        } else {
            Visibility::Visible
        };
    }

    if let Ok(mut cam_tf) = q_cam.single_mut() {
        match control.view_mode {
            CameraViewMode::FollowRocket(rid) => {
                if let Some(rk) = sim.world.orbital.rockets.iter().find(|r| r.id == rid) {
                    let up = rk.pos.normalize_or_zero();
                    let view_rot = surface_orientation(up, f64::from(control.yaw));
                    let back = (view_rot * DVec3::Z) * 42.0 + up * 16.0;
                    let cam_pos = origin.0.world_to_local(rk.pos + back);
                    let target = origin.0.world_to_local(rk.pos);
                    *cam_tf = Transform::from_translation(cam_pos).looking_at(target, up.as_vec3());
                    return;
                }
            }
            CameraViewMode::SurfaceOrOrbitZoom => {}
        }

        let up = sim.world.player.dir;
        let eye_world = sim.world.player.pos + up * 0.7;
        let pitch_rot = glam::DQuat::from_axis_angle(local_right, f64::from(control.pitch));
        let look_dir = (pitch_rot * local_fwd).normalize();

        if control.zoom_distance < 1.5 {
            let eye_local = origin.0.world_to_local(eye_world);
            *cam_tf = Transform::from_translation(eye_local)
                .looking_at(eye_local + look_dir.as_vec3() * 10.0, up.as_vec3());
        } else {
            let offset_world = -look_dir * f64::from(control.zoom_distance)
                + up * f64::from(control.zoom_distance * 0.25);
            let mut cam_world = eye_world + offset_world;
            // Prevent camera from clipping inside planet terrain.
            let min_cam_r = ground_r + 3.0;
            if cam_world.length() < min_cam_r {
                cam_world = cam_world.normalize_or_zero() * min_cam_r;
            }
            let cam_local = origin.0.world_to_local(cam_world);
            let target_local = origin.0.world_to_local(sim.world.player.pos);
            *cam_tf = Transform::from_translation(cam_local).looking_at(target_local, up.as_vec3());
        }
    }

    let _ = great_circle_distance;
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
