//! Core ECS resources, messages, camera/placement modes, and headless simulation stepping.

use std::path::PathBuf;

use avian3d::prelude::{Position, Rotation};
use bevy::prelude::*;
use glam::DVec3;
use planetory_sim::{
    BuildingKind, ChunkId, FloatingOrigin, ItemKind, PlanetConfig, PlanetoryWorld, RecipeId,
    SnapConfig, WorldStepReport,
};

/// Active camera / view mode.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum CameraViewMode {
    #[default]
    SurfaceOrOrbitZoom,
    FollowRocket(u32),
}

/// Active primary interaction tool selected on the HUD or hotbar.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum ToolMode {
    #[default]
    BuildSelected,
    HarvestOrCombat,
    BeltSpline,
    InserterLink,
    RailRoute,
    ShippingRoute,
    Dismantle,
}

/// Shared simulation world resource wrapped for Bevy ECS.
#[derive(Resource)]
pub struct SimWorldRes {
    pub world: PlanetoryWorld,
    pub last_report: WorldStepReport,
    pub chunk_mesh_dirty: Vec<ChunkId>,
    pub save_dir: PathBuf,
    pub last_status_msg: String,
}

impl Default for SimWorldRes {
    fn default() -> Self {
        Self {
            world: PlanetoryWorld::new(PlanetConfig::default()),
            last_report: WorldStepReport::default(),
            chunk_mesh_dirty: Vec::new(),
            save_dir: PathBuf::from("saves/default_planet"),
            last_status_msg:
                "Welcome to Planetory! Walk with WASD, Right-drag to look, Scroll to zoom to orbit."
                    .into(),
        }
    }
}

/// Floating origin resource translating double-precision world coordinates to local `Vec3`.
#[derive(Resource)]
pub struct FloatingOriginRes(pub FloatingOrigin);

impl Default for FloatingOriginRes {
    fn default() -> Self {
        Self(FloatingOrigin::new(DVec3::ZERO, 128.0))
    }
}

/// Player camera orientation, spherical forward transport state, and look settings.
#[derive(Resource)]
pub struct PlayerControlState {
    /// World-space tangent forward vector parallel-transported along the spherical surface.
    pub forward: DVec3,
    /// Previous frame's planetary up vector used for parallel transport across curved terrain & poles.
    pub last_up: DVec3,
    /// Accumulated horizontal mouse yaw delta (radians) to apply around `local_up`.
    pub pending_yaw_delta: f64,
    /// Vertical look pitch in radians, strictly clamped to `[-85°, +85°]`.
    pub pitch: f32,
    /// Smoothed pullback zoom distance (`0.0` = true first-person eye position).
    pub zoom_distance: f32,
    /// Target pullback zoom distance driven by mouse scroll and exponentially damped.
    pub target_zoom_distance: f32,
    /// Whether cursor capture/lock is active when no egui menu is open.
    pub cursor_locked: bool,
    pub view_mode: CameraViewMode,
    pub build_yaw: f32,
    pub snap: SnapConfig,
    pub tool_mode: ToolMode,
    /// First endpoint selected when placing multi-point splines/links (`Belt`, `Inserter`, `Rail`, `Ship`).
    pub pending_start_dir: Option<DVec3>,
    pub pending_start_building: Option<u32>,
    /// Current terrain hit direction under cursor/crosshair.
    pub aim_dir: Option<DVec3>,
}

impl Default for PlayerControlState {
    fn default() -> Self {
        Self {
            forward: DVec3::NEG_Z,
            last_up: DVec3::Y,
            pending_yaw_delta: 0.0,
            pitch: 0.0,
            zoom_distance: 0.0,
            target_zoom_distance: 0.0,
            cursor_locked: true,
            view_mode: CameraViewMode::SurfaceOrOrbitZoom,
            build_yaw: 0.0,
            snap: SnapConfig::default(),
            tool_mode: ToolMode::BuildSelected,
            pending_start_dir: None,
            pending_start_building: None,
            aim_dir: None,
        }
    }
}

/// Tracks open `bevy_egui` windows and dragged/selected inventory slot state.
#[derive(Resource, Default)]
pub struct UiOverlayState {
    pub show_inventory: bool,
    pub show_logistics_dashboard: bool,
    pub inspected_building_id: Option<u32>,
    pub selected_player_slot: Option<usize>,
    pub selected_craft_category: usize,
    pub craft_ready_only: bool,
    pub selected_recipe: Option<RecipeId>,
    pub show_controls_help: bool,
    pub egui_wants_pointer: bool,
    pub egui_wants_keyboard: bool,
    pub player_move_intent: Vec3,
    pub player_sprint: bool,
    pub jump_requested: bool,
}

/// Buffered ECS message requesting resource harvest or combat strike at `target_dir`.
#[derive(Message, Clone, Copy, Debug)]
pub struct HarvestOrStrikeMsg {
    pub target_dir: DVec3,
}

/// Buffered ECS message requesting placement of `kind` at `target_dir`.
#[derive(Message, Clone, Copy, Debug)]
pub struct PlaceBuildingMsg {
    pub kind: BuildingKind,
    pub target_dir: DVec3,
    pub yaw: f32,
}

/// Buffered ECS message requesting spline conveyor belt placement.
#[derive(Message, Clone, Copy, Debug)]
pub struct PlaceBeltMsg {
    pub start_dir: DVec3,
    pub end_dir: DVec3,
}

/// Buffered ECS message requesting rocket launch from `silo_id`.
#[derive(Message, Clone, Copy, Debug)]
pub struct LaunchRocketMsg {
    pub silo_id: u32,
}

/// Buffered ECS message requesting sparse save or load.
#[derive(Message, Clone, Copy, Debug)]
pub struct SparsePersistenceMsg {
    pub is_save: bool,
}

/// Marker component storing a simulation entity's global `f64` world position for floating-origin sync.
#[derive(Component, Clone, Copy, Debug)]
pub struct WorldPos64 {
    pub pos: DVec3,
    pub rot: glam::DQuat,
}

/// Headless simulation tick system advancing factories, natives, and orbital mechanics.
pub fn step_simulation_system(time: Res<Time>, mut sim: ResMut<SimWorldRes>) {
    let dt = time.delta_secs().clamp(0.0, 0.08);
    if dt <= 0.0 {
        return;
    }

    let report = sim.world.step(dt);
    if !report.satellites_deployed_this_tick.is_empty() {
        sim.last_status_msg = format!(
            "Orbital milestone: Satellite #{} entered stable orbit!",
            report.satellites_deployed_this_tick[0]
        );
    } else if !report.natives.destroyed_buildings.is_empty() {
        sim.last_status_msg = format!(
            "Alert: Native raiders destroyed {} structure(s)!",
            report.natives.destroyed_buildings.len()
        );
    }
    sim.last_report = report;
}

/// Recenters `FloatingOriginRes` in `PostUpdate` around the active focus (`player` or tracked rocket)
/// before any transform or camera sync runs.
pub fn recenter_floating_origin_system(
    sim: Res<SimWorldRes>,
    control: Res<PlayerControlState>,
    mut origin: ResMut<FloatingOriginRes>,
) {
    let focus = match control.view_mode {
        CameraViewMode::FollowRocket(rid) => sim
            .world
            .orbital
            .rockets
            .iter()
            .find(|r| r.id == rid)
            .map_or(sim.world.player.pos, |r| r.pos),
        CameraViewMode::SurfaceOrOrbitZoom => sim.world.player.pos,
    };
    let _ = origin.0.maybe_recenter(focus);
}

/// Processes buffered gameplay messages (`PlaceBuildingMsg`, `HarvestOrStrikeMsg`, `PlaceBeltMsg`,
/// `LaunchRocketMsg`, `SparsePersistenceMsg`) deterministically inside `SimWorldRes`.
pub fn process_game_messages_system(
    mut sim: ResMut<SimWorldRes>,
    control: Res<PlayerControlState>,
    mut harvest_msgs: MessageReader<HarvestOrStrikeMsg>,
    mut place_msgs: MessageReader<PlaceBuildingMsg>,
    mut belt_msgs: MessageReader<PlaceBeltMsg>,
    mut launch_msgs: MessageReader<LaunchRocketMsg>,
    mut save_msgs: MessageReader<SparsePersistenceMsg>,
) {
    for msg in harvest_msgs.read() {
        let hit_pos = sim.world.worldgen.surface_or_sea_position(msg.target_dir);
        if sim.world.natives.damage_nearest_raider(hit_pos, 18.0, 22.0) {
            sim.last_status_msg = "Struck attacking native raider!".into();
            continue;
        }
        match sim.world.harvest_near(msg.target_dir, 14.0) {
            Ok((item, amt)) => {
                let cid = ChunkId::from_dir(msg.target_dir, sim.world.config.chunks_per_face);
                sim.chunk_mesh_dirty.push(cid);
                sim.last_status_msg = format!("Harvested {}x {}", amt, item.meta().name);
            }
            Err(e) => {
                sim.last_status_msg = format!("Harvest: {e}");
            }
        }
    }

    for msg in place_msgs.read() {
        match sim
            .world
            .place_from_inventory(msg.kind, msg.target_dir, msg.yaw, control.snap)
        {
            Ok(id) => {
                let cid = ChunkId::from_dir(msg.target_dir, sim.world.config.chunks_per_face);
                sim.chunk_mesh_dirty.push(cid);
                sim.last_status_msg = format!("Placed {:?} (#{id})", msg.kind);
            }
            Err(e) => {
                sim.last_status_msg = format!("Cannot place: {e}");
            }
        }
    }

    for msg in belt_msgs.read() {
        let w = &mut sim.world;
        if w.player.inventory.count_of(ItemKind::BeltConveyor) == 0 {
            sim.last_status_msg = "Need Conveyor Spline items in inventory".into();
            continue;
        }
        match w
            .factory
            .place_belt(msg.start_dir, msg.end_dir, &w.worldgen)
        {
            Ok(id) => {
                let _ = w.player.inventory.remove(ItemKind::BeltConveyor, 1);
                sim.last_status_msg = format!("Built Conveyor Spline #{id}");
            }
            Err(e) => {
                sim.last_status_msg = format!("Belt error: {e}");
            }
        }
    }

    for msg in launch_msgs.read() {
        match sim.world.launch_rocket_from_silo(msg.silo_id) {
            Ok(rid) => {
                sim.last_status_msg =
                    format!("LIFTOFF! Rocket #{rid} ascending toward orbital trajectory!");
            }
            Err(e) => {
                sim.last_status_msg = format!("Launch blocked: {e}");
            }
        }
    }

    for msg in save_msgs.read() {
        if msg.is_save {
            match sim.world.save_sparse(&sim.save_dir) {
                Ok(stats) => {
                    sim.last_status_msg = format!(
                        "Sparse Save OK: {} modified chunk(s), {} bytes (zstd+rkyv)",
                        stats.modified_chunks_written, stats.total_compressed_bytes
                    );
                }
                Err(e) => {
                    sim.last_status_msg = format!("Save failed: {e}");
                }
            }
        } else {
            match PlanetoryWorld::load_sparse(&sim.save_dir) {
                Ok(loaded) => {
                    sim.world = loaded;
                    sim.last_status_msg = "Loaded sparse world save cleanly!".into();
                }
                Err(e) => {
                    sim.last_status_msg = format!("Load failed: {e}");
                }
            }
        }
    }
}

/// Synchronizes all ECS entities carrying `WorldPos64` into floating-origin-relative `Transform`s
/// and updates `avian3d` `Position`/`Rotation` components atomically in the same frame.
pub fn sync_floating_origin_transforms_system(
    origin: Res<FloatingOriginRes>,
    mut query: Query<(
        &WorldPos64,
        &mut Transform,
        Option<&mut Position>,
        Option<&mut Rotation>,
    )>,
) {
    for (wp, mut tf, pos_opt, rot_opt) in &mut query {
        let local_p = origin.0.world_to_local(wp.pos);
        let local_r = wp.rot.as_quat();
        tf.translation = local_p;
        tf.rotation = local_r;
        if let Some(mut p) = pos_opt {
            p.0 = local_p;
        }
        if let Some(mut r) = rot_opt {
            r.0 = local_r;
        }
    }
}
