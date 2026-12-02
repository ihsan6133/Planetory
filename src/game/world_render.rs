//! Spherical cube-sphere terrain mesh generation with analytical seamless normals,
//! 3-tier LOD streaming, triplanar PBR material integration, instanced ground clutter,
//! ocean sphere, atmospheric scattering shell, and deep-space starfield.

use std::collections::{HashMap, HashSet, VecDeque};

use avian3d::prelude::{Collider, Position, RigidBody, Rotation};
use bevy::{
    asset::RenderAssetUsages,
    camera::visibility::VisibilityRange,
    ecs::system::SystemParam,
    light::{CascadeShadowConfigBuilder, NotShadowCaster},
    mesh::{Indices, PrimitiveTopology},
    pbr::{DistanceFog, ExtendedMaterial, FogFalloff},
    prelude::*,
};
use glam::{DQuat, DVec3};
use planetory_sim::{
    Biome, ChunkDelta, ChunkId, PlanetConfig, PlanetoryWorld, WorldGenerator,
    compute_terrain_surface_weights, great_circle_distance, surface_basis, surface_orientation,
};

use super::materials::{
    AtmosphereMaterial, AtmosphereUniform, OceanUniform, OceanWaterMaterial, PlanetTerrainMaterial,
    StylizedPropMaterial, TerrainExtension, TerrainUniform, build_terrain_noise_normal_image,
    with_normalized_height_uv,
};
use super::state::{FloatingOriginRes, PlayerControlState, SimWorldRes, WorldPos64};

/// Downward skirt depth (meters toward planet center) along all 4 outer edges of every terrain chunk.
pub const CHUNK_SKIRT_DEPTH_M: f64 = 4.0;

/// Maximum synchronous terrain chunk mesh and collider rebuilds executed per frame.
pub const MAX_CHUNK_REBUILDS_PER_FRAME: usize = 2;

/// Minimum `dot(chunk_dir, player_dir)` kept visible on level-0 coarse chunks; far-side chunks are hidden.
pub const FAR_HEMISPHERE_DOT_THRESHOLD: f64 = -0.2;

/// Computes a dynamic spherical horizon cull threshold from `planet_radius` and `cam_alt_m`
/// so ground-level cameras skip hidden below-horizon chunks beyond fog (`dot < +0.62`, ~1,353m)
/// while expanding smoothly to `FAR_HEMISPHERE_DOT_THRESHOLD` (`-0.2`) toward orbit.
#[must_use]
pub fn horizon_cull_dot_threshold(planet_radius: f64, cam_alt_m: f64) -> f64 {
    let r = planet_radius.max(1.0);
    let h = cam_alt_m.max(0.0);
    ((r / (r + h + 120.0)) - 0.30).clamp(FAR_HEMISPHERE_DOT_THRESHOLD, 0.62)
}

/// Time-of-day synchronized lighting, sky backdrop, stars, hemisphere bounce, and horizon fog state.
#[derive(Clone, Copy, Debug)]
pub struct LightingAtmosphereState {
    pub sun_illuminance: f32,
    pub sun_color: Color,
    pub ambient_color: Color,
    pub ambient_brightness: f32,
    pub ground_bounce_lux: Vec4,
    pub zenith_color: Color,
    pub horizon_color: Color,
    pub star_alpha: f32,
    pub clear_color: Color,
    pub fog_color: Color,
    pub fog_scatter_color: Color,
    pub fog_start: f32,
    pub fog_end: f32,
}

fn smoothstep_f32(edge0: f32, edge1: f32, x: f32) -> f32 {
    let t = ((x - edge0) / (edge1 - edge0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

fn lerp_linear_color(a: Color, b: Color, t: f32) -> Color {
    let la = a.to_linear();
    let lb = b.to_linear();
    let u = t.clamp(0.0, 1.0);
    Color::LinearRgba(LinearRgba::new(
        la.red + (lb.red - la.red) * u,
        la.green + (lb.green - la.green) * u,
        la.blue + (lb.blue - la.blue) * u,
        la.alpha + (lb.alpha - la.alpha) * u,
    ))
}

/// Computes cohesive directional sun light, cool ambient fill, sky zenith `ClearColor`,
/// and horizon-tinted `DistanceFog` from local solar elevation (`dot(sun_dir, player_local_up)`)
/// and camera altitude.
#[must_use]
pub fn compute_time_of_day_lighting(
    sun_elevation_cos: f64,
    camera_altitude_m: f64,
) -> LightingAtmosphereState {
    let sun_elev = (sun_elevation_cos as f32).clamp(-1.0, 1.0);
    let cam_alt = camera_altitude_m.max(0.0) as f32;

    // Daytime plateau holds full 12,000 lux by elevation >= 0.25 and stays >= 8,000 lux above 0.12.
    let day_t = smoothstep_f32(-0.12, 0.25, sun_elev);
    let sun_vis = smoothstep_f32(-0.16, 0.02, sun_elev);
    let sun_ramp = smoothstep_f32(-0.08, 0.25, sun_elev);
    let twilight_t = (-((sun_elev - 0.0) / 0.12).powi(2)).exp();
    let orbit_t = smoothstep_f32(260.0, 760.0, cam_alt);

    let sun_illuminance = (3_600.0 + (12_000.0 - 3_600.0) * sun_ramp) * sun_vis;
    let sun_color = lerp_linear_color(
        Color::srgb(1.0, 0.96, 0.90),
        Color::srgb(1.0, 0.54, 0.24),
        twilight_t * 0.90,
    );

    // Soft sky-blue hemisphere upper ambient (550.0 daytime) paired with warm earthy ground bounce.
    let night_amb = Color::srgb(0.18, 0.26, 0.46);
    let twilight_amb = Color::srgb(0.46, 0.52, 0.74);
    let day_amb = Color::srgb(0.55, 0.76, 0.98);
    let base_amb_col = lerp_linear_color(night_amb, day_amb, day_t);
    let ambient_color = lerp_linear_color(base_amb_col, twilight_amb, twilight_t * 0.65);
    let ambient_brightness = 95.0 + (550.0 - 95.0) * day_t;

    let night_bounce = Color::srgb(0.06, 0.08, 0.12);
    let twilight_bounce = Color::srgb(0.28, 0.17, 0.10);
    let day_bounce = Color::srgb(0.32, 0.27, 0.17);
    let base_bounce = lerp_linear_color(night_bounce, day_bounce, day_t);
    let bounce_color = lerp_linear_color(base_bounce, twilight_bounce, twilight_t * 0.65);
    let bounce_lin = bounce_color.to_linear();
    let ground_bounce_lux = Vec4::new(
        bounce_lin.red * ambient_brightness,
        bounce_lin.green * ambient_brightness,
        bounce_lin.blue * ambient_brightness,
        1.0,
    );

    // Sky zenith & horizon colors shared directly between AtmosphereMaterial, ClearColor, and DistanceFog.
    let space_clear = Color::srgb(0.008, 0.012, 0.025);
    let night_zenith = Color::srgb(0.015, 0.025, 0.075);
    let twilight_zenith = Color::srgb(0.09, 0.14, 0.34);
    let day_zenith = Color::srgb(0.16, 0.52, 0.94);
    let zenith_color = lerp_linear_color(
        lerp_linear_color(night_zenith, day_zenith, day_t),
        twilight_zenith,
        twilight_t * 0.65,
    );

    let night_horizon = Color::srgb(0.04, 0.07, 0.16);
    let twilight_horizon = Color::srgb(0.95, 0.48, 0.22);
    let day_horizon = Color::srgb(0.68, 0.88, 0.98);
    let horizon_color = lerp_linear_color(
        lerp_linear_color(night_horizon, day_horizon, day_t),
        twilight_horizon,
        twilight_t * 0.85,
    );

    // Daytime stars fade cleanly to zero above sun_elev > 0.10 on the surface; revealed in orbit & at night.
    let surface_star_fade = 1.0 - smoothstep_f32(-0.14, 0.10, sun_elev);
    let star_alpha = (surface_star_fade + orbit_t * (1.0 - surface_star_fade)).clamp(0.0, 1.0);

    // Distance fog shares the exact sky horizon color at alpha=1.0 on the surface, fading smoothly to 0 in orbit.
    let horizon_lin = horizon_color.to_linear();
    let fog_alpha = (1.0 - orbit_t).clamp(0.0, 1.0);
    let fog_color = Color::LinearRgba(LinearRgba::new(
        horizon_lin.red,
        horizon_lin.green,
        horizon_lin.blue,
        fog_alpha,
    ));
    let sun_lin = sun_color.to_linear();
    let fog_scatter_color = Color::LinearRgba(LinearRgba::new(
        sun_lin.red,
        sun_lin.green,
        sun_lin.blue,
        ((0.06 + 0.28 * twilight_t) * (1.0 - orbit_t)).clamp(0.0, 0.38),
    ));

    let clear_color = lerp_linear_color(zenith_color, space_clear, orbit_t);

    LightingAtmosphereState {
        sun_illuminance,
        sun_color,
        ambient_color,
        ambient_brightness,
        ground_bounce_lux,
        zenith_color,
        horizon_color,
        star_alpha,
        clear_color,
        fog_color,
        fog_scatter_color,
        fog_start: 135.0 + orbit_t * 2800.0,
        fog_end: 1080.0 + orbit_t * 11_000.0,
    }
}

/// Single active LOD tier assigned to a quadtree terrain leaf node.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ChunkLodTier {
    Coarse = 8,
    Mid = 20,
    Near = 32,
}

impl ChunkLodTier {
    /// Grid subdivisions per edge for this LOD tier.
    #[must_use]
    pub const fn subdivisions(self) -> usize {
        self as usize
    }
}

/// Quadtree terrain patch identifier within a base `ChunkId` cube-sphere tile.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct TerrainPatchId {
    pub chunk_id: ChunkId,
    /// Quadtree depth (`0` = root chunk, `1` = 2x2 sub-chunk, `2` = 4x4 high-detail leaf).
    pub level: u8,
    /// Sub-patch X index in `0..(1 << level)`.
    pub sub_x: u8,
    /// Sub-patch Y index in `0..(1 << level)`.
    pub sub_y: u8,
}

impl TerrainPatchId {
    /// Returns the base level-0 quadtree patch covering the full `ChunkId`.
    #[must_use]
    pub const fn root(chunk_id: ChunkId) -> Self {
        Self {
            chunk_id,
            level: 0,
            sub_x: 0,
            sub_y: 0,
        }
    }

    /// Returns normalized UV bounds `((u0, u1), (v0, v1))` within the parent `ChunkId`.
    #[must_use]
    pub fn uv_bounds(self) -> ((f64, f64), (f64, f64)) {
        let scale = 1.0 / f64::from(1u16 << self.level);
        let u0 = f64::from(self.sub_x) * scale;
        let v0 = f64::from(self.sub_y) * scale;
        ((u0, u0 + scale), (v0, v0 + scale))
    }

    /// Returns the spherical center unit direction of this quadtree patch.
    #[must_use]
    pub fn center_dir(self, chunks_per_face: u16) -> DVec3 {
        let ((u0, u1), (v0, v1)) = self.uv_bounds();
        self.chunk_id
            .uv_to_dir((u0 + u1) * 0.5, (v0 + v1) * 0.5, chunks_per_face)
    }

    /// Returns the 4 direct children when splitting this quadtree patch one level deeper.
    #[must_use]
    pub const fn children(self) -> [Self; 4] {
        let nl = self.level + 1;
        let bx = self.sub_x * 2;
        let by = self.sub_y * 2;
        [
            Self {
                chunk_id: self.chunk_id,
                level: nl,
                sub_x: bx,
                sub_y: by,
            },
            Self {
                chunk_id: self.chunk_id,
                level: nl,
                sub_x: bx + 1,
                sub_y: by,
            },
            Self {
                chunk_id: self.chunk_id,
                level: nl,
                sub_x: bx,
                sub_y: by + 1,
            },
            Self {
                chunk_id: self.chunk_id,
                level: nl,
                sub_x: bx + 1,
                sub_y: by + 1,
            },
        ]
    }
}

/// Selected quadtree leaf assignment computed per frame.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SelectedTerrainPatch {
    pub patch: TerrainPatchId,
    pub subdivisions: usize,
    pub has_collider: bool,
    pub cast_shadows: bool,
}

/// Returns `true` when a coarse terrain chunk lies on the far side of the planet
/// beyond `dot(chunk_dir, player_dir) < FAR_HEMISPHERE_DOT_THRESHOLD`.
#[must_use]
pub fn is_far_hemisphere_chunk(chunk_dir: DVec3, player_dir: DVec3) -> bool {
    let cd = chunk_dir.normalize_or_zero();
    let pd = player_dir.normalize_or_zero();
    if cd.length_squared() < 1e-8 || pd.length_squared() < 1e-8 {
        return false;
    }
    cd.dot(pd) < FAR_HEMISPHERE_DOT_THRESHOLD
}

/// Per-frame synchronous chunk mesh + collider build budget tracker.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ChunkRebuildBudget {
    pub limit: usize,
    pub remaining: usize,
}

impl ChunkRebuildBudget {
    /// Initializes a rebuild budget allowing up to `limit` rebuilds in the current frame.
    #[must_use]
    pub const fn new(limit: usize) -> Self {
        Self {
            limit,
            remaining: limit,
        }
    }

    /// Consumes one rebuild slot if budget remains, returning `true` when permitted.
    pub fn try_consume(&mut self) -> bool {
        if self.remaining == 0 {
            return false;
        }
        self.remaining -= 1;
        true
    }

    /// Number of rebuild slots consumed so far this frame.
    #[must_use]
    pub const fn used(self) -> usize {
        self.limit - self.remaining
    }
}

/// Individual queued terrain mesh/collider unit rebuilt under `ChunkRebuildBudget`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum DirtyMeshTarget {
    CoarseSlot(ChunkId),
    MidSlot(ChunkId),
    SplitLeaf(TerrainPatchId),
}

/// Evaluates the adaptive depth-2 spherical terrain quadtree around `player_dir` and `camera_altitude_m`.
/// Uses smooth split distance thresholds (`2.65x` parent width >= `2.5x`) so near-player vertices
/// within `> 140m` have `~1.15m` (`<= 1.25m`) spacing without overlapping parent/child patches.
#[must_use]
pub fn select_quadtree_leaves(
    player_dir: DVec3,
    camera_altitude_m: f64,
    planet: &PlanetConfig,
) -> HashMap<TerrainPatchId, SelectedTerrainPatch> {
    let base_w = std::f64::consts::FRAC_PI_2 * planet.radius / f64::from(planet.chunks_per_face);
    let split_l0_dist = base_w * 2.52;
    let l1_w = base_w * 0.5;
    let split_l1_dist = l1_w * 2.50;
    let l0_mid_dist = base_w * 3.4;

    let mut out = HashMap::new();
    for cid in ChunkId::all_chunks(planet.chunks_per_face) {
        let d0 = great_circle_distance(
            player_dir,
            cid.center_dir(planet.chunks_per_face),
            planet.radius,
        );
        if camera_altitude_m < 480.0 && d0 < split_l0_dist {
            for p1 in TerrainPatchId::root(cid).children() {
                let d1 = great_circle_distance(
                    player_dir,
                    p1.center_dir(planet.chunks_per_face),
                    planet.radius,
                );
                if camera_altitude_m < 240.0 && d1 < split_l1_dist {
                    for p2 in p1.children() {
                        let d2 = great_circle_distance(
                            player_dir,
                            p2.center_dir(planet.chunks_per_face),
                            planet.radius,
                        );
                        out.insert(
                            p2,
                            SelectedTerrainPatch {
                                patch: p2,
                                subdivisions: ChunkLodTier::Near.subdivisions(),
                                has_collider: d2 <= 95.0,
                                cast_shadows: d2 <= 65.0,
                            },
                        );
                    }
                } else {
                    out.insert(
                        p1,
                        SelectedTerrainPatch {
                            patch: p1,
                            subdivisions: ChunkLodTier::Mid.subdivisions(),
                            has_collider: false,
                            cast_shadows: false,
                        },
                    );
                }
            }
        } else {
            let subdiv = if camera_altitude_m < 780.0 && d0 < l0_mid_dist {
                ChunkLodTier::Mid.subdivisions()
            } else {
                ChunkLodTier::Coarse.subdivisions()
            };
            let p0 = TerrainPatchId::root(cid);
            out.insert(
                p0,
                SelectedTerrainPatch {
                    patch: p0,
                    subdivisions: subdiv,
                    has_collider: false,
                    cast_shadows: false,
                },
            );
        }
    }
    out
}

/// Active slot for one level-0 base chunk entity (`Coarse` or `Mid`, hidden when split or back-culled).
pub struct ActiveChunkSlot {
    pub entity: Entity,
    pub tier: ChunkLodTier,
    pub visible: bool,
    pub coarse_mesh: Handle<Mesh>,
}

/// Active spawned quadtree child leaf entity (`level >= 1`).
pub struct SplitLeafSlot {
    pub entity: Entity,
    pub mesh_handle: Handle<Mesh>,
    pub subdivisions: usize,
    pub has_collider: bool,
    pub cast_shadows: bool,
    pub visible: bool,
}

/// Tracks active single-LOD chunk slots, quadtree split leaves, clutter roots, rebuild queues,
/// and planetary material handles.
#[derive(Resource)]
pub struct PlanetRenderHandles {
    pub surface_mat: Handle<PlanetTerrainMaterial>,
    pub atmo_mat: Handle<AtmosphereMaterial>,
    pub ocean_mat: Handle<OceanWaterMaterial>,
    pub star_mat: Handle<StandardMaterial>,
    pub star_entity: Entity,
    pub grass_tuft_mesh: Handle<Mesh>,
    pub grass_tuft_mat: Handle<StylizedPropMaterial>,
    pub pebble_mesh: Handle<Mesh>,
    pub pebble_mat: Handle<StylizedPropMaterial>,
    pub chunks: HashMap<ChunkId, ActiveChunkSlot>,
    pub split_leaves: HashMap<TerrainPatchId, SplitLeafSlot>,
    /// Tracks `(foundation_count, anchor_entity)` per active near-player clutter chunk.
    pub clutter_chunks: HashMap<ChunkId, (usize, Entity)>,
    pub dirty_rebuild_queue: VecDeque<DirtyMeshTarget>,
    pub dirty_queued: HashSet<DirtyMeshTarget>,
    pub last_lod_sample: Option<(DVec3, f64)>,
    pub last_prop_uniform_sync: Option<(Vec3, Vec3, Vec4)>,
    pub lod_settled: bool,
}

impl PlanetRenderHandles {
    fn enqueue_dirty(&mut self, target: DirtyMeshTarget) {
        if self.dirty_queued.insert(target) {
            self.dirty_rebuild_queue.push_back(target);
        }
    }

    fn pop_dirty(&mut self) -> Option<DirtyMeshTarget> {
        let item = self.dirty_rebuild_queue.pop_front()?;
        self.dirty_queued.remove(&item);
        Some(item)
    }
}

/// Marker for planetary surface chunk & quadtree leaf meshes.
#[derive(Component)]
pub struct TerrainChunkMesh {
    pub chunk_id: ChunkId,
    pub subdivisions: usize,
}

/// Asset collections used during planetary environment startup setup.
#[derive(SystemParam)]
pub struct PlanetEnvironmentAssets<'w> {
    pub meshes: ResMut<'w, Assets<Mesh>>,
    pub images: ResMut<'w, Assets<Image>>,
    pub std_materials: ResMut<'w, Assets<StandardMaterial>>,
    pub prop_materials: ResMut<'w, Assets<StylizedPropMaterial>>,
    pub terrain_mats: ResMut<'w, Assets<PlanetTerrainMaterial>>,
    pub atmo_mats: ResMut<'w, Assets<AtmosphereMaterial>>,
    pub ocean_mats: ResMut<'w, Assets<OceanWaterMaterial>>,
}

/// Spawns the global coarse planetary sphere, ocean sphere, atmospheric shell, sun light, and starfield.
pub fn setup_planet_environment(
    mut commands: Commands,
    mut env_assets: PlanetEnvironmentAssets,
    sim: Res<SimWorldRes>,
) {
    let planet = &sim.world.config;
    let sun_dir = sim.world.sun_dir().as_vec3();
    let player_local_up = sim.world.player.pos.normalize_or_zero();
    let cam_alt = (sim.world.player.pos.length() - planet.radius).max(0.0);
    let sun_elev = player_local_up.dot(sim.world.sun_dir());
    let initial_lighting = compute_time_of_day_lighting(sun_elev, cam_alt);
    let zenith_lin = initial_lighting.zenith_color.to_linear();
    let horizon_lin = initial_lighting.horizon_color.to_linear();
    let noise_normal_tex = env_assets.images.add(build_terrain_noise_normal_image());
    let meshes = &mut env_assets.meshes;
    let std_materials = &mut env_assets.std_materials;
    let prop_materials = &mut env_assets.prop_materials;

    let surface_mat = env_assets.terrain_mats.add(ExtendedMaterial {
        base: StandardMaterial {
            base_color: Color::WHITE,
            perceptual_roughness: 0.96,
            reflectance: 0.0,
            metallic: 0.0,
            ..default()
        },
        extension: TerrainExtension {
            params: TerrainUniform {
                sun_dir_ambient: Vec4::new(sun_dir.x, sun_dir.y, sun_dir.z, 0.35),
                planet_center_radius: Vec4::new(0.0, 0.0, 0.0, planet.radius as f32),
                fx_params: Vec4::new(0.0, 1.35, 0.58, planet.sea_level as f32),
                ground_bounce_lux: initial_lighting.ground_bounce_lux,
            },
            noise_normal_tex,
        },
    });

    let atmo_mat = env_assets.atmo_mats.add(AtmosphereMaterial {
        params: AtmosphereUniform {
            sun_dir_thickness: Vec4::new(
                sun_dir.x,
                sun_dir.y,
                sun_dir.z,
                planet.atmosphere_top as f32,
            ),
            planet_center_radius: Vec4::new(0.0, 0.0, 0.0, planet.radius as f32),
            zenith_color: Vec4::new(
                zenith_lin.red,
                zenith_lin.green,
                zenith_lin.blue,
                sun_elev as f32,
            ),
            horizon_color: Vec4::new(
                horizon_lin.red,
                horizon_lin.green,
                horizon_lin.blue,
                initial_lighting.star_alpha,
            ),
        },
    });

    let ocean_mat = env_assets.ocean_mats.add(OceanWaterMaterial {
        params: OceanUniform {
            sun_dir_pollution: Vec4::new(sun_dir.x, sun_dir.y, sun_dir.z, 0.0),
            planet_center_radius: Vec4::new(0.0, 0.0, 0.0, planet.radius as f32),
        },
    });

    // Shared stylized low-poly clutter meshes & materials for GPU instancing on near chunks.
    let grass_tuft_mesh = meshes.add(build_grass_tuft_mesh());
    let mut grass_prop =
        StylizedPropMaterial::new(Color::WHITE, 0.95, 0.0, LinearRgba::BLACK, true, 0.38, true);
    grass_prop.params.sun_dir_mode.x = sun_dir.x;
    grass_prop.params.sun_dir_mode.y = sun_dir.y;
    grass_prop.params.sun_dir_mode.z = sun_dir.z;
    // Keep grass tuft rim weight 0.0 so ground-aligned blades never sparkle white at grazing angles.
    grass_prop.params.ground_bounce_lux = Vec4::new(
        initial_lighting.ground_bounce_lux.x,
        initial_lighting.ground_bounce_lux.y,
        initial_lighting.ground_bounce_lux.z,
        0.0,
    );
    let grass_tuft_mat = prop_materials.add(grass_prop);

    let pebble_mesh = meshes.add(with_normalized_height_uv(
        Sphere::new(0.24).mesh().uv(10, 6),
    ));
    let mut pebble_prop = StylizedPropMaterial::new(
        Color::srgb(0.34, 0.34, 0.32),
        0.92,
        0.0,
        LinearRgba::BLACK,
        false,
        0.48,
        false,
    );
    pebble_prop.params.sun_dir_mode.x = sun_dir.x;
    pebble_prop.params.sun_dir_mode.y = sun_dir.y;
    pebble_prop.params.sun_dir_mode.z = sun_dir.z;
    pebble_prop.params.ground_bounce_lux = initial_lighting.ground_bounce_lux;
    let pebble_mat = prop_materials.add(pebble_prop);

    // Spawn all 1,536 base coarse chunks (level-0 quadtree roots). Coarse/mid base tiles never
    // cast directional shadows (`NotShadowCaster`), and far-hemisphere chunks start hidden.
    let mut chunks = HashMap::new();
    let initial_player_dir = sim.world.player.dir;
    for cid in ChunkId::all_chunks(planet.chunks_per_face) {
        let coarse_sub = ChunkLodTier::Coarse.subdivisions();
        let (mesh, center_world) = build_chunk_mesh(
            cid,
            coarse_sub,
            &sim.world.worldgen,
            sim.world.deltas.get(&cid),
            0,
        );
        let coarse_handle = meshes.add(mesh);
        let visible =
            !is_far_hemisphere_chunk(cid.center_dir(planet.chunks_per_face), initial_player_dir);
        let entity = commands
            .spawn((
                Mesh3d(coarse_handle.clone()),
                MeshMaterial3d(surface_mat.clone()),
                Transform::default(),
                if visible {
                    Visibility::Visible
                } else {
                    Visibility::Hidden
                },
                NotShadowCaster,
                WorldPos64 {
                    pos: center_world,
                    rot: DQuat::IDENTITY,
                },
                TerrainChunkMesh {
                    chunk_id: cid,
                    subdivisions: coarse_sub,
                },
            ))
            .id();
        chunks.insert(
            cid,
            ActiveChunkSlot {
                entity,
                tier: ChunkLodTier::Coarse,
                visible,
                coarse_mesh: coarse_handle,
            },
        );
    }

    // Ocean sphere centered at planet origin (0,0,0) in f64 world space.
    let ocean_mesh = meshes.add(
        Sphere::new(planet.radius as f32)
            .mesh()
            .ico(5)
            .unwrap_or_else(|_| Sphere::new(planet.radius as f32).mesh().uv(64, 32)),
    );
    commands.spawn((
        Mesh3d(ocean_mesh),
        MeshMaterial3d(ocean_mat.clone()),
        Transform::default(),
        WorldPos64 {
            pos: DVec3::ZERO,
            rot: DQuat::IDENTITY,
        },
        NotShadowCaster,
    ));

    // Atmospheric scattering shell (never casts opaque planetary shadow!).
    let atmo_radius = (planet.radius + planet.atmosphere_top * 0.85) as f32;
    let atmo_mesh = meshes.add(
        Sphere::new(atmo_radius)
            .mesh()
            .ico(5)
            .unwrap_or_else(|_| Sphere::new(atmo_radius).mesh().uv(64, 32)),
    );
    commands.spawn((
        Mesh3d(atmo_mesh),
        MeshMaterial3d(atmo_mat.clone()),
        Transform::default(),
        WorldPos64 {
            pos: DVec3::ZERO,
            rot: DQuat::IDENTITY,
        },
        NotShadowCaster,
    ));

    // Distant procedural starfield shell batched into 1 single mesh entity (fades cleanly to 0 in daylight).
    let star_alpha = initial_lighting.star_alpha;
    let star_mat = std_materials.add(StandardMaterial {
        base_color: Color::srgba(1.0, 1.0, 1.0, star_alpha),
        emissive: LinearRgba::new(2.2 * star_alpha, 2.3 * star_alpha, 2.6 * star_alpha, 1.0),
        alpha_mode: AlphaMode::Blend,
        unlit: true,
        ..default()
    });
    let golden_angle = std::f64::consts::PI * (3.0 - 5.0_f64.sqrt());
    let star_shell_r = planet.radius + 9500.0;
    let mut star_pos: Vec<[f32; 3]> = Vec::with_capacity(220 * 6);
    let mut star_nrm: Vec<[f32; 3]> = Vec::with_capacity(220 * 6);
    let mut star_idx: Vec<u32> = Vec::with_capacity(220 * 12);
    for i in 0..220 {
        let y = 1.0 - (i as f64 / 219.0) * 2.0;
        let r = (1.0 - y * y).sqrt();
        let theta = golden_angle * i as f64;
        let dir = DVec3::new(theta.cos() * r, y, theta.sin() * r);
        let center = (dir * star_shell_r).as_vec3();
        let (east, north, _) = surface_basis(dir);
        let e = east.as_vec3() * 14.0;
        let n = north.as_vec3() * 14.0;
        let inw = (-dir).as_vec3() * 14.0;
        let base = star_pos.len() as u32;
        for off in [inw, -inw, e, -e, n, -n] {
            star_pos.push((center + off).to_array());
            star_nrm.push((-dir).as_vec3().to_array());
        }
        star_idx.extend_from_slice(&[
            base,
            base + 2,
            base + 4,
            base,
            base + 4,
            base + 3,
            base,
            base + 3,
            base + 5,
            base,
            base + 5,
            base + 2,
            base + 1,
            base + 4,
            base + 2,
            base + 1,
            base + 3,
            base + 4,
            base + 1,
            base + 5,
            base + 3,
            base + 1,
            base + 2,
            base + 5,
        ]);
    }
    let mut batched_stars = Mesh::new(
        PrimitiveTopology::TriangleList,
        RenderAssetUsages::default(),
    );
    batched_stars.insert_attribute(Mesh::ATTRIBUTE_POSITION, star_pos);
    batched_stars.insert_attribute(Mesh::ATTRIBUTE_NORMAL, star_nrm);
    batched_stars.insert_indices(Indices::U32(star_idx));
    let star_entity = commands
        .spawn((
            Mesh3d(meshes.add(batched_stars)),
            MeshMaterial3d(star_mat.clone()),
            Transform::default(),
            if star_alpha > 0.01 {
                Visibility::Visible
            } else {
                Visibility::Hidden
            },
            WorldPos64 {
                pos: DVec3::ZERO,
                rot: DQuat::IDENTITY,
            },
            NotShadowCaster,
        ))
        .id();

    // Directional Sun light driving Bevy PBR terrain, clutter, shadows, and industrial silhouettes.
    let sun_up_ref = if sun_dir.y.abs() > 0.98 {
        Vec3::Z
    } else {
        Vec3::Y
    };
    commands.spawn((
        DirectionalLight {
            illuminance: initial_lighting.sun_illuminance,
            shadows_enabled: true,
            shadow_depth_bias: 0.05,
            shadow_normal_bias: 2.8,
            color: initial_lighting.sun_color,
            ..default()
        },
        CascadeShadowConfigBuilder {
            num_cascades: 2,
            minimum_distance: 0.15,
            first_cascade_far_bound: 18.0,
            maximum_distance: 110.0,
            overlap_proportion: 0.2,
        }
        .build(),
        Transform::from_translation(sun_dir * 500.0).looking_at(Vec3::ZERO, sun_up_ref),
    ));

    commands.insert_resource(PlanetRenderHandles {
        surface_mat,
        atmo_mat,
        ocean_mat,
        star_mat,
        star_entity,
        grass_tuft_mesh,
        grass_tuft_mat,
        pebble_mesh,
        pebble_mat,
        chunks,
        split_leaves: HashMap::new(),
        clutter_chunks: HashMap::new(),
        dirty_rebuild_queue: VecDeque::new(),
        dirty_queued: HashSet::new(),
        last_lod_sample: None,
        last_prop_uniform_sync: None,
        lod_settled: false,
    });
}

/// Bundled planetary shader material asset handles, ambient light, clear color, and camera fog.
#[derive(SystemParam)]
pub struct PlanetShaderMaterials<'w, 's> {
    pub meshes: ResMut<'w, Assets<Mesh>>,
    pub std_materials: ResMut<'w, Assets<StandardMaterial>>,
    pub prop_mats: ResMut<'w, Assets<StylizedPropMaterial>>,
    pub terrain: ResMut<'w, Assets<PlanetTerrainMaterial>>,
    pub atmo: ResMut<'w, Assets<AtmosphereMaterial>>,
    pub ocean: ResMut<'w, Assets<OceanWaterMaterial>>,
    pub control: Res<'w, PlayerControlState>,
    pub ambient: Option<ResMut<'w, GlobalAmbientLight>>,
    pub clear_color: Option<ResMut<'w, ClearColor>>,
    pub q_fog: Query<'w, 's, &'static mut DistanceFog>,
    pub q_sun: Query<'w, 's, (&'static mut DirectionalLight, &'static mut Transform)>,
    pub q_star_vis: Query<'w, 's, &'static mut Visibility, Without<TerrainChunkMesh>>,
}

/// Bundled read-only planet simulation metadata + mutable mesh storage used across streaming helpers.
struct ChunkStreamingWorld<'a> {
    world: &'a PlanetoryWorld,
    building_counts: &'a HashMap<ChunkId, u32>,
    origin: &'a FloatingOriginRes,
    meshes: &'a mut Assets<Mesh>,
    player_dir: DVec3,
    cam_alt: f64,
}

fn enqueue_dirty_chunks(
    dirty_chunks: &mut Vec<ChunkId>,
    player_dir: DVec3,
    planet: &PlanetConfig,
    handles: &mut PlanetRenderHandles,
) {
    if dirty_chunks.is_empty() {
        return;
    }
    let mut unique: Vec<ChunkId> = dirty_chunks
        .drain(..)
        .collect::<HashSet<_>>()
        .into_iter()
        .collect();
    unique.sort_by(|a, b| {
        let da = great_circle_distance(
            player_dir,
            a.center_dir(planet.chunks_per_face),
            planet.radius,
        );
        let db = great_circle_distance(
            player_dir,
            b.center_dir(planet.chunks_per_face),
            planet.radius,
        );
        da.total_cmp(&db)
    });

    for cid in unique {
        let mut leaves: Vec<(f64, TerrainPatchId)> = handles
            .split_leaves
            .keys()
            .copied()
            .filter(|p| p.chunk_id == cid)
            .map(|p| {
                (
                    great_circle_distance(
                        player_dir,
                        p.center_dir(planet.chunks_per_face),
                        planet.radius,
                    ),
                    p,
                )
            })
            .collect();
        leaves.sort_by(|a, b| a.0.total_cmp(&b.0));
        for (_, patch) in leaves {
            handles.enqueue_dirty(DirtyMeshTarget::SplitLeaf(patch));
        }
        if handles
            .chunks
            .get(&cid)
            .is_some_and(|s| s.visible && s.tier == ChunkLodTier::Mid)
        {
            handles.enqueue_dirty(DirtyMeshTarget::MidSlot(cid));
        }
        handles.enqueue_dirty(DirtyMeshTarget::CoarseSlot(cid));
    }
}

fn process_dirty_mesh_budget(
    commands: &mut Commands,
    handles: &mut PlanetRenderHandles,
    ctx: &mut ChunkStreamingWorld<'_>,
    q_chunk_mesh: &mut Query<(&mut Mesh3d, &mut Visibility, &mut TerrainChunkMesh)>,
    budget: &mut ChunkRebuildBudget,
) {
    while budget.remaining > 0 {
        let Some(target) = handles.pop_dirty() else {
            break;
        };
        match target {
            DirtyMeshTarget::CoarseSlot(cid) => {
                let Some(slot) = handles.chunks.get(&cid) else {
                    continue;
                };
                if !budget.try_consume() {
                    handles.enqueue_dirty(target);
                    break;
                }
                let b_count = ctx.building_counts.get(&cid).copied().unwrap_or(0);
                let (coarse_mesh, _) = build_chunk_mesh(
                    cid,
                    ChunkLodTier::Coarse.subdivisions(),
                    &ctx.world.worldgen,
                    ctx.world.deltas.get(&cid),
                    b_count,
                );
                let _ = ctx.meshes.insert(slot.coarse_mesh.id(), coarse_mesh);
            }
            DirtyMeshTarget::MidSlot(cid) => {
                let Some(slot) = handles.chunks.get(&cid) else {
                    continue;
                };
                if !slot.visible || slot.tier != ChunkLodTier::Mid {
                    continue;
                }
                let Ok((mesh_comp, _, _)) = q_chunk_mesh.get(slot.entity) else {
                    continue;
                };
                if !budget.try_consume() {
                    handles.enqueue_dirty(target);
                    break;
                }
                let b_count = ctx.building_counts.get(&cid).copied().unwrap_or(0);
                let (active_mesh, _) = build_chunk_mesh(
                    cid,
                    ChunkLodTier::Mid.subdivisions(),
                    &ctx.world.worldgen,
                    ctx.world.deltas.get(&cid),
                    b_count,
                );
                let _ = ctx.meshes.insert(mesh_comp.0.id(), active_mesh);
            }
            DirtyMeshTarget::SplitLeaf(patch) => {
                let Some(leaf) = handles.split_leaves.get(&patch) else {
                    continue;
                };
                if !budget.try_consume() {
                    handles.enqueue_dirty(target);
                    break;
                }
                let b_count = ctx
                    .building_counts
                    .get(&patch.chunk_id)
                    .copied()
                    .unwrap_or(0);
                let (u_rng, v_rng) = patch.uv_bounds();
                let (active_mesh, _) = build_chunk_mesh_region(
                    patch.chunk_id,
                    u_rng,
                    v_rng,
                    leaf.subdivisions,
                    &ctx.world.worldgen,
                    ctx.world.deltas.get(&patch.chunk_id),
                    b_count,
                );
                if leaf.has_collider
                    && let Some(collider) = Collider::trimesh_from_mesh(&active_mesh)
                {
                    commands
                        .entity(leaf.entity)
                        .insert((RigidBody::Static, collider));
                }
                let _ = ctx.meshes.insert(leaf.mesh_handle.id(), active_mesh);
            }
        }
    }
}

fn spawn_and_sync_split_leaves(
    commands: &mut Commands,
    handles: &mut PlanetRenderHandles,
    desired_leaves: &HashMap<TerrainPatchId, SelectedTerrainPatch>,
    player_dir: DVec3,
    ctx: &mut ChunkStreamingWorld<'_>,
    budget: &mut ChunkRebuildBudget,
) {
    let planet = &ctx.world.config;

    // 1. Free/cheap state updates on existing split leaves + collect collider additions.
    let mut pending_collider_adds: Vec<(f64, TerrainPatchId)> = Vec::new();
    for (patch, sel) in desired_leaves {
        if patch.level == 0 {
            continue;
        }
        let Some(existing) = handles.split_leaves.get_mut(patch) else {
            continue;
        };
        if existing.cast_shadows != sel.cast_shadows {
            if sel.cast_shadows {
                commands.entity(existing.entity).remove::<NotShadowCaster>();
            } else {
                commands.entity(existing.entity).insert(NotShadowCaster);
            }
            existing.cast_shadows = sel.cast_shadows;
        }
        if existing.has_collider && !sel.has_collider {
            commands
                .entity(existing.entity)
                .remove::<(RigidBody, Collider)>();
            existing.has_collider = false;
        } else if !existing.has_collider && sel.has_collider {
            let d = great_circle_distance(
                player_dir,
                patch.center_dir(planet.chunks_per_face),
                planet.radius,
            );
            pending_collider_adds.push((d, *patch));
        }
    }

    pending_collider_adds.sort_by(|a, b| a.0.total_cmp(&b.0));
    for (_, patch) in pending_collider_adds {
        let Some(existing) = handles.split_leaves.get_mut(&patch) else {
            continue;
        };
        if !budget.try_consume() {
            break;
        }
        if let Some(mesh_asset) = ctx.meshes.get(&existing.mesh_handle)
            && let Some(collider) = Collider::trimesh_from_mesh(mesh_asset)
        {
            commands
                .entity(existing.entity)
                .insert((RigidBody::Static, collider));
            existing.has_collider = true;
        }
    }

    // 2. Spawn missing level >= 1 split leaves nearest-first under the remaining frame budget.
    let mut missing: Vec<(f64, SelectedTerrainPatch)> = desired_leaves
        .iter()
        .filter(|(patch, _)| patch.level >= 1 && !handles.split_leaves.contains_key(*patch))
        .map(|(patch, sel)| {
            let d = great_circle_distance(
                player_dir,
                patch.center_dir(planet.chunks_per_face),
                planet.radius,
            );
            (d, *sel)
        })
        .collect();
    missing.sort_by(|a, b| a.0.total_cmp(&b.0));

    for (_, sel) in missing {
        if !budget.try_consume() {
            break;
        }
        let patch = sel.patch;
        let b_count = ctx
            .building_counts
            .get(&patch.chunk_id)
            .copied()
            .unwrap_or(0);
        let (u_rng, v_rng) = patch.uv_bounds();
        let (leaf_mesh, center_world) = build_chunk_mesh_region(
            patch.chunk_id,
            u_rng,
            v_rng,
            sel.subdivisions,
            &ctx.world.worldgen,
            ctx.world.deltas.get(&patch.chunk_id),
            b_count,
        );
        let trimesh_opt = sel
            .has_collider
            .then(|| Collider::trimesh_from_mesh(&leaf_mesh))
            .flatten();
        let mesh_handle = ctx.meshes.add(leaf_mesh);
        let local_pos = ctx.origin.0.world_to_local(center_world);
        let mut ent_cmds = commands.spawn((
            Mesh3d(mesh_handle.clone()),
            MeshMaterial3d(handles.surface_mat.clone()),
            Transform::from_translation(local_pos),
            // Stay hidden until all desired split siblings in this ChunkId finish streaming.
            Visibility::Hidden,
            WorldPos64 {
                pos: center_world,
                rot: DQuat::IDENTITY,
            },
            TerrainChunkMesh {
                chunk_id: patch.chunk_id,
                subdivisions: sel.subdivisions,
            },
        ));
        if !sel.cast_shadows {
            ent_cmds.insert(NotShadowCaster);
        }
        if let Some(collider) = trimesh_opt {
            ent_cmds.insert((
                RigidBody::Static,
                collider,
                Position(local_pos),
                Rotation(Quat::IDENTITY),
            ));
        }
        let ent = ent_cmds.id();
        handles.split_leaves.insert(
            patch,
            SplitLeafSlot {
                entity: ent,
                mesh_handle,
                subdivisions: sel.subdivisions,
                has_collider: sel.has_collider,
                cast_shadows: sel.cast_shadows,
                visible: false,
            },
        );
    }
}

fn sync_quadtree_visibility_and_mid_lod(
    commands: &mut Commands,
    handles: &mut PlanetRenderHandles,
    desired_leaves: &HashMap<TerrainPatchId, SelectedTerrainPatch>,
    ctx: &mut ChunkStreamingWorld<'_>,
    q_chunk_mesh: &mut Query<(&mut Mesh3d, &mut Visibility, &mut TerrainChunkMesh)>,
    budget: &mut ChunkRebuildBudget,
) {
    let planet = &ctx.world.config;
    let player_dir = ctx.player_dir;
    let cull_dot = horizon_cull_dot_threshold(planet.radius, ctx.cam_alt);
    let player_norm = player_dir.normalize_or_zero();
    let is_culled_chunk = |dir: DVec3| {
        let cd = dir.normalize_or_zero();
        cd.length_squared() >= 1e-8
            && player_norm.length_squared() >= 1e-8
            && cd.dot(player_norm) < cull_dot
    };

    // Track per-ChunkId split completion so parent coarse chunks stay visible until all child
    // leaves finish streaming (eliminates single-frame terrain holes cleanly).
    let mut desired_split_counts: HashMap<ChunkId, usize> = HashMap::new();
    let mut present_split_counts: HashMap<ChunkId, usize> = HashMap::new();
    for (patch, sel) in desired_leaves {
        if patch.level >= 1 {
            *desired_split_counts.entry(patch.chunk_id).or_default() += 1;
            if handles
                .split_leaves
                .get(patch)
                .is_some_and(|leaf| leaf.subdivisions == sel.subdivisions)
            {
                *present_split_counts.entry(patch.chunk_id).or_default() += 1;
            }
        }
    }
    let ready_split_cids: HashSet<ChunkId> = desired_split_counts
        .iter()
        .filter_map(|(&cid, &want)| (present_split_counts.get(&cid) == Some(&want)).then_some(cid))
        .collect();

    // Despawn stale leaves only once their replacement (split subtree or root chunk) is ready,
    // or immediately if the stale leaf was pre-built hidden and never made visible.
    let stale_split_keys: Vec<TerrainPatchId> = handles
        .split_leaves
        .iter()
        .filter_map(|(&patch, leaf)| {
            let is_stale = desired_leaves
                .get(&patch)
                .is_none_or(|sel| sel.subdivisions != leaf.subdivisions);
            if !is_stale {
                return None;
            }
            let can_retire = !leaf.visible
                || desired_leaves.contains_key(&TerrainPatchId::root(patch.chunk_id))
                || ready_split_cids.contains(&patch.chunk_id);
            can_retire.then_some(patch)
        })
        .collect();
    for patch in stale_split_keys {
        if let Some(leaf) = handles.split_leaves.remove(&patch) {
            commands.entity(leaf.entity).despawn();
        }
    }

    // Sync level-0 chunks: back-hemisphere culling + free Mid->Coarse reverts + budgeted Coarse->Mid.
    let mut pending_mid_upgrades: Vec<(f64, ChunkId)> = Vec::new();
    for (&cid, slot) in &mut handles.chunks {
        let p0 = TerrainPatchId::root(cid);
        let chunk_dir = cid.center_dir(planet.chunks_per_face);
        let far_side = is_culled_chunk(chunk_dir);

        if let Some(sel) = desired_leaves.get(&p0) {
            let desired_vis = !far_side;
            let desired_tier = if sel.subdivisions == ChunkLodTier::Mid.subdivisions() {
                ChunkLodTier::Mid
            } else {
                ChunkLodTier::Coarse
            };
            if let Ok((mut mesh_comp, mut vis, mut chunk_comp)) = q_chunk_mesh.get_mut(slot.entity)
            {
                if slot.visible != desired_vis {
                    *vis = if desired_vis {
                        Visibility::Visible
                    } else {
                        Visibility::Hidden
                    };
                    slot.visible = desired_vis;
                }
                if desired_vis && desired_tier != slot.tier {
                    match desired_tier {
                        ChunkLodTier::Coarse => {
                            *mesh_comp = Mesh3d(slot.coarse_mesh.clone());
                            chunk_comp.subdivisions = ChunkLodTier::Coarse.subdivisions();
                            slot.tier = ChunkLodTier::Coarse;
                        }
                        ChunkLodTier::Mid | ChunkLodTier::Near => {
                            let d = great_circle_distance(player_dir, chunk_dir, planet.radius);
                            pending_mid_upgrades.push((d, cid));
                        }
                    }
                }
            }
        } else if ready_split_cids.contains(&cid)
            && slot.visible
            && let Ok((_, mut vis, _)) = q_chunk_mesh.get_mut(slot.entity)
        {
            *vis = Visibility::Hidden;
            slot.visible = false;
            commands
                .entity(slot.entity)
                .remove::<(RigidBody, Collider)>();
        }
    }

    for (&patch, leaf) in &mut handles.split_leaves {
        if patch.level >= 1 && ready_split_cids.contains(&patch.chunk_id) {
            let far_side = is_culled_chunk(patch.center_dir(planet.chunks_per_face));
            let desired_vis = desired_leaves.contains_key(&patch) && !far_side;
            if leaf.visible != desired_vis
                && let Ok((_, mut vis, _)) = q_chunk_mesh.get_mut(leaf.entity)
            {
                *vis = if desired_vis {
                    Visibility::Visible
                } else {
                    Visibility::Hidden
                };
                leaf.visible = desired_vis;
            }
        }
    }

    pending_mid_upgrades.sort_by(|a, b| a.0.total_cmp(&b.0));
    for (_, cid) in pending_mid_upgrades {
        if !budget.try_consume() {
            break;
        }
        let Some(slot) = handles.chunks.get_mut(&cid) else {
            continue;
        };
        if let Ok((mut mesh_comp, _, mut chunk_comp)) = q_chunk_mesh.get_mut(slot.entity) {
            let b_count = ctx.building_counts.get(&cid).copied().unwrap_or(0);
            let mid_sub = ChunkLodTier::Mid.subdivisions();
            let (new_mesh, _) = build_chunk_mesh(
                cid,
                mid_sub,
                &ctx.world.worldgen,
                ctx.world.deltas.get(&cid),
                b_count,
            );
            *mesh_comp = Mesh3d(ctx.meshes.add(new_mesh));
            chunk_comp.subdivisions = mid_sub;
            slot.tier = ChunkLodTier::Mid;
        }
    }
}

/// Synchronizes terrain LOD quadtree leaves, far-hemisphere culling, budgeted chunk/collider
/// rebuilds (`<= MAX_CHUNK_REBUILDS_PER_FRAME`), instanced ground clutter, and shader/light uniforms.
pub fn update_planet_chunks_and_shaders(
    mut commands: Commands,
    mut sim: ResMut<SimWorldRes>,
    origin: Res<FloatingOriginRes>,
    mut handles: ResMut<PlanetRenderHandles>,
    mut assets: PlanetShaderMaterials,
    mut q_chunk_mesh: Query<(&mut Mesh3d, &mut Visibility, &mut TerrainChunkMesh)>,
) {
    let planet = sim.world.config;
    let sun_dir_d = sim.world.sun_dir();
    let sun_dir = sun_dir_d.as_vec3();
    let planet_center_local = origin.0.world_to_local(DVec3::ZERO);

    let cam_alt = (sim.world.player.pos.length() - planet.radius).max(0.0)
        + f64::from(assets.control.zoom_distance);
    let player_local_up = sim.world.player.pos.normalize_or_zero();
    let sun_elev = player_local_up.dot(sun_dir_d);
    let lighting = compute_time_of_day_lighting(sun_elev, cam_alt);
    let zenith_lin = lighting.zenith_color.to_linear();
    let horizon_lin = lighting.horizon_color.to_linear();

    if let Some(mat) = assets.terrain.get_mut(&handles.surface_mat) {
        mat.extension.params.sun_dir_ambient = Vec4::new(sun_dir.x, sun_dir.y, sun_dir.z, 0.35);
        mat.extension.params.planet_center_radius = Vec4::new(
            planet_center_local.x,
            planet_center_local.y,
            planet_center_local.z,
            planet.radius as f32,
        );
        mat.extension.params.fx_params.w = planet.sea_level as f32;
        mat.extension.params.ground_bounce_lux = lighting.ground_bounce_lux;
    }
    if let Some(mat) = assets.atmo.get_mut(&handles.atmo_mat) {
        mat.params.sun_dir_thickness = Vec4::new(
            sun_dir.x,
            sun_dir.y,
            sun_dir.z,
            planet.atmosphere_top as f32,
        );
        mat.params.planet_center_radius = Vec4::new(
            planet_center_local.x,
            planet_center_local.y,
            planet_center_local.z,
            planet.radius as f32,
        );
        mat.params.zenith_color = Vec4::new(
            zenith_lin.red,
            zenith_lin.green,
            zenith_lin.blue,
            sun_elev as f32,
        );
        mat.params.horizon_color = Vec4::new(
            horizon_lin.red,
            horizon_lin.green,
            horizon_lin.blue,
            lighting.star_alpha,
        );
    }
    if let Some(mat) = assets.ocean.get_mut(&handles.ocean_mat) {
        let local_chunk = ChunkId::from_dir(sim.world.player.dir, planet.chunks_per_face);
        let runoff = sim
            .world
            .deltas
            .get(&local_chunk)
            .map_or(0.0, |d| d.water_discoloration);
        mat.params.sun_dir_pollution = Vec4::new(sun_dir.x, sun_dir.y, sun_dir.z, runoff);
        mat.params.planet_center_radius = Vec4::new(
            planet_center_local.x,
            planet_center_local.y,
            planet_center_local.z,
            planet.radius as f32,
        );
    }

    let prop_dirty =
        handles
            .last_prop_uniform_sync
            .is_none_or(|(prev_sun, prev_center, prev_bounce)| {
                prev_sun.distance_squared(sun_dir) > 1e-6
                    || prev_center.distance_squared(planet_center_local) > 1e-4
                    || prev_bounce.distance_squared(lighting.ground_bounce_lux) > 1e-2
            });
    if prop_dirty {
        for (_, mat) in assets.prop_mats.iter_mut() {
            mat.params.sun_dir_mode.x = sun_dir.x;
            mat.params.sun_dir_mode.y = sun_dir.y;
            mat.params.sun_dir_mode.z = sun_dir.z;
            mat.params.planet_center_grad.x = planet_center_local.x;
            mat.params.planet_center_grad.y = planet_center_local.y;
            mat.params.planet_center_grad.z = planet_center_local.z;
            mat.params.ground_bounce_lux.x = lighting.ground_bounce_lux.x;
            mat.params.ground_bounce_lux.y = lighting.ground_bounce_lux.y;
            mat.params.ground_bounce_lux.z = lighting.ground_bounce_lux.z;
        }
        handles.last_prop_uniform_sync =
            Some((sun_dir, planet_center_local, lighting.ground_bounce_lux));
    }

    let star_vis_want = if lighting.star_alpha > 0.01 {
        Visibility::Visible
    } else {
        Visibility::Hidden
    };
    if let Ok(mut star_vis) = assets.q_star_vis.get_mut(handles.star_entity)
        && *star_vis != star_vis_want
    {
        *star_vis = star_vis_want;
    }
    if star_vis_want == Visibility::Visible
        && let Some(star_mat) = assets.std_materials.get_mut(&handles.star_mat)
    {
        let a = lighting.star_alpha;
        star_mat.base_color = Color::srgba(1.0, 1.0, 1.0, a);
        star_mat.emissive = LinearRgba::new(2.2 * a, 2.3 * a, 2.6 * a, 1.0);
    }

    let sun_up_ref = if sun_dir.y.abs() > 0.98 {
        Vec3::Z
    } else {
        Vec3::Y
    };
    for (mut dir_light, mut tf) in &mut assets.q_sun {
        dir_light.illuminance = lighting.sun_illuminance;
        dir_light.color = lighting.sun_color;
        *tf = Transform::from_translation(sun_dir * 500.0).looking_at(Vec3::ZERO, sun_up_ref);
    }
    if let Some(ref mut amb) = assets.ambient {
        amb.color = lighting.ambient_color;
        amb.brightness = lighting.ambient_brightness;
    }
    if let Some(ref mut clear) = assets.clear_color {
        clear.0 = lighting.clear_color;
    }
    for mut fog in &mut assets.q_fog {
        fog.color = lighting.fog_color;
        fog.directional_light_color = lighting.fog_scatter_color;
        fog.falloff = FogFalloff::Linear {
            start: lighting.fog_start,
            end: lighting.fog_end,
        };
    }

    let player_dir = sim.world.player.dir;
    enqueue_dirty_chunks(&mut sim.chunk_mesh_dirty, player_dir, &planet, &mut handles);

    // Skip full 1,536-chunk quadtree evaluation & clutter scan on settled frames while the player
    // stays within 2m / 1.5m altitude and no rebuilds remain queued.
    let lod_moved = handles.last_lod_sample.is_none_or(|(prev_dir, prev_alt)| {
        prev_dir.distance(player_dir) * planet.radius >= 2.0 || (cam_alt - prev_alt).abs() >= 1.5
    });
    if handles.lod_settled && handles.dirty_rebuild_queue.is_empty() && !lod_moved {
        return;
    }

    // Count buildings per chunk for orbital night-side amber illumination intensity.
    let mut building_counts: HashMap<ChunkId, u32> = HashMap::new();
    for b in &sim.world.factory.buildings {
        *building_counts.entry(b.chunk_id).or_default() += 1;
    }

    let desired_leaves = select_quadtree_leaves(player_dir, cam_alt, &planet);
    let mut budget = ChunkRebuildBudget::new(MAX_CHUNK_REBUILDS_PER_FRAME);

    {
        let mut ctx = ChunkStreamingWorld {
            world: &sim.world,
            building_counts: &building_counts,
            origin: &origin,
            meshes: &mut assets.meshes,
            player_dir,
            cam_alt,
        };
        process_dirty_mesh_budget(
            &mut commands,
            &mut handles,
            &mut ctx,
            &mut q_chunk_mesh,
            &mut budget,
        );
        spawn_and_sync_split_leaves(
            &mut commands,
            &mut handles,
            &desired_leaves,
            player_dir,
            &mut ctx,
            &mut budget,
        );
        sync_quadtree_visibility_and_mid_lod(
            &mut commands,
            &mut handles,
            &desired_leaves,
            &mut ctx,
            &mut q_chunk_mesh,
            &mut budget,
        );
    }

    // Sync instanced grass tufts & surface pebbles/rocks on active near-player chunks (<= 185m),
    // deferring clutter spawns whenever terrain chunk builds already used frame budget.
    let active_clutter_ids: HashSet<ChunkId> = if cam_alt < 190.0 {
        ChunkId::chunks_within_radius(player_dir, 185.0, &planet)
            .into_iter()
            .collect()
    } else {
        HashSet::new()
    };
    let stale_clutter: Vec<ChunkId> = handles
        .clutter_chunks
        .keys()
        .copied()
        .filter(|id| !active_clutter_ids.contains(id))
        .collect();
    for cid in stale_clutter {
        if let Some((_, ent)) = handles.clutter_chunks.remove(&cid) {
            commands.entity(ent).despawn();
        }
    }
    let mut pending_clutter: Vec<(f64, ChunkId, usize)> = active_clutter_ids
        .iter()
        .filter_map(|&cid| {
            let fnd_count = sim
                .world
                .deltas
                .get(&cid)
                .map_or(0, |d| d.foundations.len());
            let needs_spawn = handles
                .clutter_chunks
                .get(&cid)
                .is_none_or(|&(prev_fnd, _)| prev_fnd != fnd_count);
            needs_spawn.then(|| {
                let d = great_circle_distance(
                    player_dir,
                    cid.center_dir(planet.chunks_per_face),
                    planet.radius,
                );
                (d, cid, fnd_count)
            })
        })
        .collect();
    pending_clutter.sort_by(|a, b| a.0.total_cmp(&b.0));
    let clutter_limit = budget.remaining;
    let clutter_backlog = pending_clutter.len() > clutter_limit;
    for (_, cid, fnd_count) in pending_clutter.into_iter().take(clutter_limit) {
        if let Some((_, old_ent)) = handles.clutter_chunks.remove(&cid) {
            commands.entity(old_ent).despawn();
        }
        let ent = spawn_chunk_clutter(
            &mut commands,
            cid,
            &sim.world,
            &handles,
            &mut assets.meshes,
            &origin,
        );
        handles.clutter_chunks.insert(cid, (fnd_count, ent));
    }

    handles.last_lod_sample = Some((player_dir, cam_alt));
    handles.lod_settled =
        handles.dirty_rebuild_queue.is_empty() && budget.used() == 0 && !clutter_backlog;
}

/// Builds a local-origin cube-sphere terrain patch mesh covering full UV `[0, 1] x [0, 1]`.
#[must_use]
pub fn build_chunk_mesh(
    chunk_id: ChunkId,
    subdivisions: usize,
    worldgen: &WorldGenerator,
    delta: Option<&ChunkDelta>,
    building_count: u32,
) -> (Mesh, DVec3) {
    build_chunk_mesh_region(
        chunk_id,
        (0.0, 1.0),
        (0.0, 1.0),
        subdivisions,
        worldgen,
        delta,
        building_count,
    )
}

/// Builds a local-origin cube-sphere terrain patch mesh over a normalized sub-UV range
/// with smooth central-difference normals, packed surface data in `ATTRIBUTE_COLOR`,
/// environmental scar / night-light weights in `ATTRIBUTE_UV_0`, and 4.0m boundary skirts.
#[must_use]
pub fn build_chunk_mesh_region(
    chunk_id: ChunkId,
    u_range: (f64, f64),
    v_range: (f64, f64),
    subdivisions: usize,
    worldgen: &WorldGenerator,
    delta: Option<&ChunkDelta>,
    building_count: u32,
) -> (Mesh, DVec3) {
    let planet = worldgen.config();
    let (u0, u1) = u_range;
    let (v0, v1) = v_range;
    let center_dir = chunk_id.uv_to_dir((u0 + u1) * 0.5, (v0 + v1) * 0.5, planet.chunks_per_face);
    let center_world = worldgen.ground_position(center_dir);

    let grid = subdivisions + 1;
    let total_verts = grid * grid + 4 * grid;
    let mut positions = Vec::with_capacity(total_verts);
    let mut normals = Vec::with_capacity(total_verts);
    let mut uvs = Vec::with_capacity(total_verts);
    let mut colors = Vec::with_capacity(total_verts);
    let mut vertex_dirs = Vec::with_capacity(grid * grid);

    let base_scar = delta.map_or(0.0_f32, |d| {
        let tree_scar = (d.cleared_trees.len() as f32 / 14.0).min(0.65);
        (d.pollution_scar + tree_scar).min(1.0)
    });
    let night_glow = (building_count as f32 * 0.18).min(1.0);

    for iy in 0..grid {
        let v = v0 + (v1 - v0) * (iy as f64 / subdivisions as f64);
        for ix in 0..grid {
            let u = u0 + (u1 - u0) * (ix as f64 / subdivisions as f64);
            let dir = chunk_id.uv_to_dir(u, v, planet.chunks_per_face);
            let sample = worldgen.sample_terrain(dir);
            let world_p = dir * (planet.radius + sample.elevation);
            let mut smooth_n = worldgen.sample_terrain_normal(dir);
            if smooth_n.dot(dir) < 0.0 {
                smooth_n = -smooth_n;
            }
            if smooth_n.length_squared() < 1e-8 {
                smooth_n = dir;
            }

            vertex_dirs.push(dir);
            positions.push((world_p - center_world).as_vec3().to_array());
            normals.push(smooth_n.as_vec3().to_array());

            let mut concrete_mask = 0.0_f32;
            let mut local_scar = base_scar;
            let forest_tint = if sample.biome == Biome::DenseForest {
                0.85_f32
            } else {
                0.15_f32
            };

            if let Some(d) = delta {
                for fnd in &d.foundations {
                    let f_dir = DVec3::from_array(fnd.dir);
                    if great_circle_distance(dir, f_dir, planet.radius)
                        <= f64::from(fnd.radius) + 3.0
                    {
                        concrete_mask = 1.0;
                        local_scar = local_scar.max(0.5);
                    }
                }
                if !d.cleared_trees.is_empty() && sample.biome == Biome::DenseForest {
                    let t = (d.cleared_trees.len() as f32 / 12.0).min(0.8);
                    local_scar = local_scar.max(t * 0.65);
                }
            }

            colors.push([concrete_mask, sample.moisture as f32, forest_tint, 1.0]);
            uvs.push([local_scar, night_glow]);
        }
    }

    let mut indices = Vec::with_capacity(subdivisions * subdivisions * 6 + 4 * subdivisions * 6);
    for iy in 0..subdivisions {
        for ix in 0..subdivisions {
            let i0 = (iy * grid + ix) as u32;
            let i1 = i0 + 1;
            let i2 = i0 + grid as u32;
            let i3 = i2 + 1;
            indices.extend_from_slice(&[i0, i1, i2, i1, i3, i2]);
        }
    }

    // Add 4.0m downward mesh skirts along all 4 outer chunk edges to seal LOD T-junctions.
    let bottom_edge: Vec<usize> = (0..grid).collect();
    let top_edge: Vec<usize> = (0..grid).map(|ix| subdivisions * grid + ix).collect();
    let left_edge: Vec<usize> = (0..grid).map(|iy| iy * grid).collect();
    let right_edge: Vec<usize> = (0..grid).map(|iy| iy * grid + subdivisions).collect();

    for (edge, flip_winding) in [
        (bottom_edge, true),
        (top_edge, false),
        (left_edge, false),
        (right_edge, true),
    ] {
        let skirt_base = positions.len() as u32;
        for &surf_idx in &edge {
            let drop = (vertex_dirs[surf_idx] * CHUNK_SKIRT_DEPTH_M).as_vec3();
            let p = Vec3::from_array(positions[surf_idx]) - drop;
            positions.push(p.to_array());
            normals.push(normals[surf_idx]);
            uvs.push(uvs[surf_idx]);
            colors.push(colors[surf_idx]);
        }
        for i in 0..subdivisions {
            let v0 = edge[i] as u32;
            let v1 = edge[i + 1] as u32;
            let k0 = skirt_base + i as u32;
            let k1 = k0 + 1;
            if flip_winding {
                indices.extend_from_slice(&[v0, k0, v1, v1, k0, k1]);
            } else {
                indices.extend_from_slice(&[v0, v1, k0, v1, k1, k0]);
            }
        }
    }

    let mut mesh = Mesh::new(
        PrimitiveTopology::TriangleList,
        RenderAssetUsages::default(),
    );
    mesh.insert_attribute(Mesh::ATTRIBUTE_POSITION, positions);
    mesh.insert_attribute(Mesh::ATTRIBUTE_NORMAL, normals);
    mesh.insert_attribute(Mesh::ATTRIBUTE_UV_0, uvs);
    mesh.insert_attribute(Mesh::ATTRIBUTE_COLOR, colors);
    mesh.insert_indices(Indices::U32(indices));
    (mesh, center_world)
}

fn next_chunk_f32(state: &mut u64) -> f32 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    let v = (z ^ (z >> 31)) >> 40;
    (v as f32) / ((1u32 << 24) as f32)
}

fn hash21_f32(p: Vec2) -> f32 {
    let h = p.dot(Vec2::new(127.1, 311.7));
    (h.sin() * 43_758.547_f32).fract().abs()
}

fn value_noise2_f32(p: Vec2) -> f32 {
    let i = p.floor();
    let f = p - i;
    let u = f * f * (Vec2::splat(3.0) - 2.0 * f);
    let a = hash21_f32(i);
    let b = hash21_f32(i + Vec2::X);
    let c = hash21_f32(i + Vec2::Y);
    let d = hash21_f32(i + Vec2::ONE);
    let ab = a + (b - a) * u.x;
    let cd = c + (d - c) * u.x;
    ab + (cd - ab) * u.y
}

fn fbm2_f32(p: Vec2) -> f32 {
    let mut acc = 0.0_f32;
    let mut amp = 0.52_f32;
    let mut q = p;
    for offset in [Vec2::new(17.3, 9.2), Vec2::new(5.9, 23.1), Vec2::ZERO] {
        acc += value_noise2_f32(q) * amp;
        let rot = Vec2::new(0.80 * q.x - 0.60 * q.y, 0.60 * q.x + 0.80 * q.y);
        q = rot * 2.13 + offset;
        amp *= 0.5;
    }
    acc
}

/// Evaluates linear-space terrain grass albedo matching `planet_surface.wgsl` at `sphere_pos`
/// so grass tuft roots blend seamlessly with underlying hillside color.
#[must_use]
pub fn sample_terrain_grass_linear_albedo(
    sphere_pos: Vec3,
    normal: Vec3,
    moisture: f32,
    forest_tint: f32,
) -> [f32; 4] {
    let n_abs = normal.abs();
    let w_pow = Vec3::new(n_abs.x.powi(4), n_abs.y.powi(4), n_abs.z.powi(4));
    let tri_w = w_pow / (w_pow.x + w_pow.y + w_pow.z).max(1e-5);

    let uv_x = Vec2::new(sphere_pos.y, sphere_pos.z);
    let uv_y = Vec2::new(sphere_pos.x, sphere_pos.z);
    let uv_z = Vec2::new(sphere_pos.x, sphere_pos.y);

    let mid_val = fbm2_f32(uv_x * 0.43) * tri_w.x
        + fbm2_f32(uv_y * 0.43) * tri_w.y
        + fbm2_f32(uv_z * 0.43) * tri_w.z;
    let micro_val = value_noise2_f32(uv_x * 3.17) * tri_w.x
        + value_noise2_f32(uv_y * 3.17) * tri_w.y
        + value_noise2_f32(uv_z * 3.17) * tri_w.z;

    let grass_lush = Vec3::new(0.09, 0.24, 0.06);
    let grass_warm = Vec3::new(0.15, 0.26, 0.07);
    let grass_moss = Vec3::new(0.07, 0.17, 0.05);

    let moist_t = smoothstep_f32(0.25, 0.78, moisture);
    let mut col = grass_warm.lerp(grass_lush, moist_t);
    let moss_t = (forest_tint * 0.45 + (1.0 - mid_val) * 0.22).clamp(0.0, 0.70);
    col = col.lerp(grass_moss, moss_t);
    col *= 0.88 + 0.22 * mid_val + 0.10 * (micro_val - 0.5);

    [col.x, col.y, col.z, 1.0]
}

#[expect(clippy::too_many_arguments)]
fn append_grass_tuft_cluster(
    positions: &mut Vec<[f32; 3]>,
    normals: &mut Vec<[f32; 3]>,
    colors: &mut Vec<[f32; 4]>,
    uvs: &mut Vec<[f32; 2]>,
    indices: &mut Vec<u32>,
    local_root: Vec3,
    up_dir: DVec3,
    yaw: f64,
    height_scale: f32,
    root_color: [f32; 4],
) {
    let up = up_dir.normalize_or_zero().as_vec3();
    let rot = surface_orientation(up_dir.normalize_or_zero(), yaw).as_quat();
    let n_up = up.to_array();
    let mid_color = [
        root_color[0] * 1.12,
        root_color[1] * 1.14,
        root_color[2] * 1.06,
        1.0,
    ];
    let tip_color = [
        root_color[0] * 1.26,
        root_color[1] * 1.30,
        root_color[2] * 1.14,
        1.0,
    ];

    // 6 compact arched blades (`0.26m..0.42m` scaled inside `[0.25m, 0.45m]`) with normals transferred to `up`.
    let blades = [
        (0.0_f32, 0.34_f32, 0.052_f32, 0.08_f32, 0.04_f32),
        (1.05_f32, 0.40_f32, 0.055_f32, 0.10_f32, 0.03_f32),
        (2.12_f32, 0.29_f32, 0.048_f32, 0.07_f32, 0.05_f32),
        (3.18_f32, 0.38_f32, 0.054_f32, 0.09_f32, 0.04_f32),
        (4.24_f32, 0.31_f32, 0.048_f32, 0.08_f32, 0.05_f32),
        (5.28_f32, 0.36_f32, 0.050_f32, 0.09_f32, 0.03_f32),
    ];

    for &(angle, base_h, half_w, lean, radial_off) in &blades {
        let (s, c) = angle.sin_cos();
        let right = rot * (Vec3::new(c, 0.0, s) * half_w);
        let fwd = rot * Vec3::new(-s, 0.0, c);
        let h = (base_h * height_scale).clamp(0.25, 0.44);
        let base_c = local_root + fwd * radial_off;
        let mid_c = base_c + up * (h * 0.54) + fwd * (lean * 0.36);
        let tip = base_c + up * h + fwd * lean;

        let vi = positions.len() as u32;
        positions.push((base_c - right).to_array());
        positions.push((base_c + right).to_array());
        positions.push((mid_c - right * 0.58).to_array());
        positions.push((mid_c + right * 0.58).to_array());
        positions.push(tip.to_array());

        for _ in 0..5 {
            normals.push(n_up);
        }
        colors.push(root_color);
        colors.push(root_color);
        colors.push(mid_color);
        colors.push(mid_color);
        colors.push(tip_color);
        uvs.push([0.5, 0.0]);
        uvs.push([0.5, 0.0]);
        uvs.push([0.5, 0.54]);
        uvs.push([0.5, 0.54]);
        uvs.push([0.5, 1.0]);

        indices.extend_from_slice(&[
            vi,
            vi + 1,
            vi + 2,
            vi + 2,
            vi + 1,
            vi + 3,
            vi + 2,
            vi + 3,
            vi + 4,
        ]);
    }
}

/// Builds a compact 6-blade crossed grass tuft cluster (`0.28m..0.40m`) with `+Y` normal transfer.
#[must_use]
fn build_grass_tuft_mesh() -> Mesh {
    let mut positions = Vec::with_capacity(30);
    let mut normals = Vec::with_capacity(30);
    let mut colors = Vec::with_capacity(30);
    let mut uvs = Vec::with_capacity(30);
    let mut indices = Vec::with_capacity(54);
    let fallback_col = sample_terrain_grass_linear_albedo(Vec3::ZERO, Vec3::Y, 0.55, 0.15);
    append_grass_tuft_cluster(
        &mut positions,
        &mut normals,
        &mut colors,
        &mut uvs,
        &mut indices,
        Vec3::ZERO,
        DVec3::Y,
        0.0,
        1.0,
        fallback_col,
    );

    let mut mesh = Mesh::new(
        PrimitiveTopology::TriangleList,
        RenderAssetUsages::default(),
    );
    mesh.insert_attribute(Mesh::ATTRIBUTE_POSITION, positions);
    mesh.insert_attribute(Mesh::ATTRIBUTE_NORMAL, normals);
    mesh.insert_attribute(Mesh::ATTRIBUTE_COLOR, colors);
    mesh.insert_attribute(Mesh::ATTRIBUTE_UV_0, uvs);
    mesh.insert_indices(Indices::U32(indices));
    mesh
}

/// Builds a chunk-local batched grass patch mesh (`3..=6` tufts per clump on flat/gentle grass biomes
/// only), individually grounded at `sample_terrain_radius`, color-matched to root grass albedo, and
/// normal-transferred toward `local_up`.
#[must_use]
pub fn build_chunk_grass_patch_mesh(
    chunk_id: ChunkId,
    world: &PlanetoryWorld,
    center_world: DVec3,
) -> Option<Mesh> {
    let worldgen = &world.worldgen;
    let planet = worldgen.config();
    let delta = world.deltas.get(&chunk_id);

    let mut state = planet.seed
        ^ (u64::from(chunk_id.face).wrapping_mul(0x9E37_79B9_7F4A_7C15))
        ^ (u64::from(chunk_id.ix).wrapping_mul(0xBF58_476D_1CE4_E5B9))
        ^ (u64::from(chunk_id.iy).wrapping_mul(0x94D0_49BB_1331_11EB))
        ^ 0xA11E_BA55_6EA5_57F7;

    let mut positions: Vec<[f32; 3]> = Vec::new();
    let mut normals: Vec<[f32; 3]> = Vec::new();
    let mut colors: Vec<[f32; 4]> = Vec::new();
    let mut uvs: Vec<[f32; 2]> = Vec::new();
    let mut indices: Vec<u32> = Vec::new();

    let patch_candidates = 28usize;
    for _ in 0..patch_candidates {
        let u = f64::from(next_chunk_f32(&mut state));
        let v = f64::from(next_chunk_f32(&mut state));
        let patch_dir = chunk_id.uv_to_dir(u, v, planet.chunks_per_face);
        let patch_sample = worldgen.sample_terrain(patch_dir);
        let clump_roll = next_chunk_f32(&mut state);
        let tuft_count = 3 + ((clump_roll * 4.0) as usize).min(3); // Strictly 3..=6 tufts per clump.

        if !matches!(
            patch_sample.biome,
            Biome::TemperateGrassland | Biome::DenseForest
        ) || patch_sample.elevation <= planet.sea_level + 3.0
            || patch_sample.river_factor >= 0.22
        {
            continue;
        }
        let patch_normal = worldgen.sample_terrain_normal(patch_dir);
        let patch_slope_deg = patch_normal
            .dot(patch_dir)
            .clamp(-1.0, 1.0)
            .acos()
            .to_degrees();
        if patch_slope_deg > 22.0 {
            continue;
        }
        if let Some(d) = delta
            && d.foundations.iter().any(|fnd| {
                great_circle_distance(patch_dir, DVec3::from_array(fnd.dir), planet.radius)
                    <= f64::from(fnd.radius) + 2.5
            })
        {
            continue;
        }
        if world.factory.veins.values().any(|vein| {
            great_circle_distance(patch_dir, vein.dir, planet.radius)
                <= f64::from(vein.radius) + 1.8
        }) {
            continue;
        }

        let (east, north, _) = surface_basis(patch_dir);
        for _ in 0..tuft_count {
            let ang = f64::from(next_chunk_f32(&mut state)) * std::f64::consts::TAU;
            let dist = 0.25 + f64::from(next_chunk_f32(&mut state)) * 1.15;
            let yaw = f64::from(next_chunk_f32(&mut state)) * std::f64::consts::TAU;
            let height_scale = 0.88 + next_chunk_f32(&mut state) * 0.16;

            let offset_tan = east * (ang.cos() * dist) + north * (ang.sin() * dist);
            let tuft_dir = (patch_dir + offset_tan / planet.radius).normalize();
            let t_sample = worldgen.sample_terrain(tuft_dir);
            if !matches!(
                t_sample.biome,
                Biome::TemperateGrassland | Biome::DenseForest
            ) || t_sample.elevation <= planet.sea_level + 2.8
            {
                continue;
            }
            let t_normal = worldgen.sample_terrain_normal(tuft_dir);
            let t_slope_cos = t_normal.dot(tuft_dir).clamp(0.0, 1.0);
            if t_slope_cos.acos().to_degrees() > 24.0 {
                continue;
            }
            let weights = compute_terrain_surface_weights(
                t_sample.elevation,
                t_slope_cos,
                t_sample.moisture,
                0.35,
                planet.sea_level,
            );
            if weights.grass < 0.55 {
                continue;
            }

            let world_p = tuft_dir * (worldgen.sample_terrain_radius(tuft_dir) - 0.03);
            let local_root = (world_p - center_world).as_vec3();
            let forest_tint = if t_sample.biome == Biome::DenseForest {
                0.85
            } else {
                0.15
            };
            let root_col = sample_terrain_grass_linear_albedo(
                world_p.as_vec3(),
                t_normal.as_vec3(),
                t_sample.moisture as f32,
                forest_tint,
            );

            append_grass_tuft_cluster(
                &mut positions,
                &mut normals,
                &mut colors,
                &mut uvs,
                &mut indices,
                local_root,
                t_normal,
                yaw,
                height_scale,
                root_col,
            );
        }
    }

    if positions.is_empty() {
        return None;
    }

    let mut mesh = Mesh::new(
        PrimitiveTopology::TriangleList,
        RenderAssetUsages::default(),
    );
    mesh.insert_attribute(Mesh::ATTRIBUTE_POSITION, positions);
    mesh.insert_attribute(Mesh::ATTRIBUTE_NORMAL, normals);
    mesh.insert_attribute(Mesh::ATTRIBUTE_COLOR, colors);
    mesh.insert_attribute(Mesh::ATTRIBUTE_UV_0, uvs);
    mesh.insert_indices(Indices::U32(indices));
    Some(mesh)
}

/// Spawns normal-transferred grass patch clusters, pebbles, and solid surface boulders on a near chunk.
fn spawn_chunk_clutter(
    commands: &mut Commands,
    chunk_id: ChunkId,
    world: &PlanetoryWorld,
    handles: &PlanetRenderHandles,
    meshes: &mut Assets<Mesh>,
    origin: &FloatingOriginRes,
) -> Entity {
    let worldgen = &world.worldgen;
    let delta = world.deltas.get(&chunk_id);
    let planet = worldgen.config();
    let center_dir = chunk_id.center_dir(planet.chunks_per_face);
    let center_world = worldgen.ground_position(center_dir);
    let center_local = origin.0.world_to_local(center_world);

    let mut state = planet.seed
        ^ (u64::from(chunk_id.face).wrapping_mul(0x9E37_79B9_7F4A_7C15))
        ^ (u64::from(chunk_id.ix).wrapping_mul(0xBF58_476D_1CE4_E5B9))
        ^ (u64::from(chunk_id.iy).wrapping_mul(0x94D0_49BB_1331_11EB))
        ^ 0xC001_5EED_CAFE_1234;

    let vis_range = VisibilityRange {
        start_margin: 0.0..0.0,
        end_margin: 145.0..185.0,
        use_aabb: false,
    };

    let grass_mesh_opt = build_chunk_grass_patch_mesh(chunk_id, world, center_world);
    let mut boulder_shapes: Vec<(Vec3, Quat, Collider)> = Vec::new();
    let mut entity_cmds = commands.spawn((
        Transform::from_translation(center_local),
        Visibility::default(),
        WorldPos64 {
            pos: center_world,
            rot: DQuat::IDENTITY,
        },
    ));
    entity_cmds.with_children(|parent| {
        if let Some(grass_mesh) = grass_mesh_opt {
            parent.spawn((
                Mesh3d(meshes.add(grass_mesh)),
                MeshMaterial3d(handles.grass_tuft_mat.clone()),
                Transform::IDENTITY,
                NotShadowCaster,
                vis_range.clone(),
            ));
        }

        let rock_candidates = 26usize;
        for idx in 0..rock_candidates {
            let u = f64::from(next_chunk_f32(&mut state));
            let v = f64::from(next_chunk_f32(&mut state));
            let yaw = f64::from(next_chunk_f32(&mut state)) * std::f64::consts::TAU;
            let scale_r = 0.75 + next_chunk_f32(&mut state) * 0.65;
            let is_boulder_candidate = idx % 5 == 0;

            let dir = chunk_id.uv_to_dir(u, v, planet.chunks_per_face);
            let sample = worldgen.sample_terrain(dir);
            if sample.elevation <= planet.sea_level + 2.4 || sample.river_factor > 0.28 {
                continue;
            }
            if let Some(d) = delta
                && d.foundations.iter().any(|fnd| {
                    great_circle_distance(dir, DVec3::from_array(fnd.dir), planet.radius)
                        <= f64::from(fnd.radius) + 2.5
                })
            {
                continue;
            }
            if world.factory.veins.values().any(|vein| {
                great_circle_distance(dir, vein.dir, planet.radius) <= f64::from(vein.radius) + 1.5
            }) {
                continue;
            }

            let normal = worldgen.sample_terrain_normal(dir);
            let slope_cos = normal.dot(dir).clamp(0.0, 1.0);
            let weights = compute_terrain_surface_weights(
                sample.elevation,
                slope_cos,
                sample.moisture,
                0.35,
                planet.sea_level,
            );
            if weights.grass < 0.35 && weights.rock < 0.35 {
                continue;
            }

            let world_p = worldgen.ground_position(dir);
            let local_pos = (world_p - center_world).as_vec3();
            let local_rot = surface_orientation(normal, yaw).as_quat();

            if is_boulder_candidate {
                let b_radius = 0.68 * scale_r;
                let b_height = 1.05 * scale_r;
                let boulder_center = local_pos + normal.as_vec3() * (b_height * 0.35);
                parent.spawn((
                    Mesh3d(handles.pebble_mesh.clone()),
                    MeshMaterial3d(handles.pebble_mat.clone()),
                    Transform::from_translation(boulder_center)
                        .with_rotation(local_rot)
                        .with_scale(Vec3::new(
                            b_radius / 0.24,
                            (b_height * 0.5) / 0.24,
                            b_radius / 0.24,
                        )),
                    vis_range.clone(),
                ));
                boulder_shapes.push((
                    boulder_center,
                    local_rot,
                    Collider::cylinder(b_radius, b_height),
                ));
            } else {
                parent.spawn((
                    Mesh3d(handles.pebble_mesh.clone()),
                    MeshMaterial3d(handles.pebble_mat.clone()),
                    Transform::from_translation(local_pos - normal.as_vec3() * 0.04)
                        .with_rotation(local_rot)
                        .with_scale(Vec3::new(scale_r * 1.25, scale_r * 0.55, scale_r * 0.95)),
                    NotShadowCaster,
                    vis_range.clone(),
                ));
            }
        }
    });
    if !boulder_shapes.is_empty() {
        entity_cmds.insert((
            RigidBody::Static,
            Collider::compound(boulder_shapes),
            Position(center_local),
            Rotation(Quat::IDENTITY),
        ));
    }
    entity_cmds.id()
}

#[cfg(test)]
mod tests {
    use super::*;
    use bevy::mesh::VertexAttributeValues;

    fn extract_positions_and_normals(mesh: &Mesh, center_world: DVec3) -> Vec<(DVec3, Vec3)> {
        let VertexAttributeValues::Float32x3(pos) =
            mesh.attribute(Mesh::ATTRIBUTE_POSITION).expect("positions")
        else {
            panic!("expected Float32x3 positions");
        };
        let VertexAttributeValues::Float32x3(nrm) =
            mesh.attribute(Mesh::ATTRIBUTE_NORMAL).expect("normals")
        else {
            panic!("expected Float32x3 normals");
        };
        pos.iter()
            .zip(nrm.iter())
            .map(|(p, n)| {
                (
                    center_world + Vec3::from_array(*p).as_dvec3(),
                    Vec3::from_array(*n),
                )
            })
            .collect()
    }

    #[test]
    fn adjacent_chunk_boundaries_match_positions_and_smooth_normals() {
        let cfg = PlanetConfig::default();
        let worldgen = WorldGenerator::new(cfg);
        let subdiv = 16usize;
        let grid = subdiv + 1;

        // 1. Same-face horizontal neighbors: face 0 (ix=5, iy=7) right edge vs (ix=6, iy=7) left edge.
        let c_left = ChunkId {
            face: 0,
            ix: 5,
            iy: 7,
        };
        let c_right = ChunkId {
            face: 0,
            ix: 6,
            iy: 7,
        };
        let (m_l, cl) = build_chunk_mesh(c_left, subdiv, &worldgen, None, 0);
        let (m_r, cr) = build_chunk_mesh(c_right, subdiv, &worldgen, None, 0);
        let vl = extract_positions_and_normals(&m_l, cl);
        let vr = extract_positions_and_normals(&m_r, cr);

        for iy in 0..grid {
            let (p_a, n_a) = vl[iy * grid + subdiv];
            let (p_b, n_b) = vr[iy * grid];
            assert!(
                p_a.distance(p_b) < 1e-2,
                "same-face position mismatch at iy={iy}: {} vs {}",
                p_a,
                p_b
            );
            let dot = n_a.normalize().dot(n_b.normalize());
            assert!(dot > 0.999, "same-face normal crease at iy={iy}: dot={dot}");
        }

        // 2. Cross-face neighbors: face 0 left edge (ix=0) vs face 4 right edge (ix=15).
        let c_f0 = ChunkId {
            face: 0,
            ix: 0,
            iy: 8,
        };
        let c_f4 = ChunkId {
            face: 4,
            ix: 15,
            iy: 8,
        };
        let (m_0, c0) = build_chunk_mesh(c_f0, subdiv, &worldgen, None, 0);
        let (m_4, c4) = build_chunk_mesh(c_f4, subdiv, &worldgen, None, 0);
        let v0 = extract_positions_and_normals(&m_0, c0);
        let v4 = extract_positions_and_normals(&m_4, c4);

        for iy in 0..grid {
            let (p_a, n_a) = v0[iy * grid];
            let (p_b, n_b) = v4[iy * grid + subdiv];
            assert!(
                p_a.distance(p_b) < 1e-2,
                "cross-face position mismatch at iy={iy}: {} vs {}",
                p_a,
                p_b
            );
            let dot = n_a.normalize().dot(n_b.normalize());
            assert!(
                dot > 0.999,
                "cross-face normal crease at iy={iy}: dot={dot}"
            );
        }
    }

    #[test]
    fn chunk_mesh_generation_produces_4m_downward_boundary_skirts() {
        let cfg = PlanetConfig::default();
        let worldgen = WorldGenerator::new(cfg);
        let cid = ChunkId {
            face: 2,
            ix: 7,
            iy: 7,
        };
        let subdiv = 14usize;
        let grid = subdiv + 1;
        let (mesh, center_world) = build_chunk_mesh(cid, subdiv, &worldgen, None, 0);
        let verts = extract_positions_and_normals(&mesh, center_world);

        assert_eq!(verts.len(), grid * grid + 4 * grid);

        // Verify the first skirt strip (bottom edge iy = 0) extends 4.0m toward planet center.
        let skirt_offset = grid * grid;
        for ix in 0..grid {
            let (surf_p, _) = verts[ix];
            let (skirt_p, _) = verts[skirt_offset + ix];
            let inward_dir = -surf_p.normalize();
            let drop = (skirt_p - surf_p).dot(inward_dir);
            assert!(
                (drop - CHUNK_SKIRT_DEPTH_M).abs() < 1e-2,
                "expected 4.0m inward skirt at ix={ix}, got drop={drop}"
            );
        }
    }

    #[test]
    fn time_of_day_lighting_scales_sun_ambient_and_fog_across_noon_twilight_night() {
        let noon = compute_time_of_day_lighting(0.85, 2.0);
        let day_low = compute_time_of_day_lighting(0.25, 2.0);
        let twilight = compute_time_of_day_lighting(0.0, 2.0);
        let night = compute_time_of_day_lighting(-0.6, 2.0);
        let orbit = compute_time_of_day_lighting(0.85, 1200.0);

        // Daytime illuminance during DAY (elevation >= 0.25) is bright (>= 8,000, peak 12,000).
        assert!((noon.sun_illuminance - 12_000.0).abs() < 1e-2);
        assert!(day_low.sun_illuminance >= 8_000.0);
        assert!(
            twilight.sun_illuminance > 200.0
                && twilight.sun_illuminance < noon.sun_illuminance * 0.45
        );
        assert!(night.sun_illuminance < 1.0);

        // Soft sky-blue daytime ambient fill (550.0) keeps shadowed terrain readable and darkens at night.
        assert!((noon.ambient_brightness - 550.0).abs() < 1e-2);
        assert!(twilight.ambient_brightness < noon.ambient_brightness);
        assert!(night.ambient_brightness < twilight.ambient_brightness);

        // Twilight shifts sun hue warmer (higher red/blue ratio than midday sun).
        let noon_lin = noon.sun_color.to_linear();
        let twi_lin = twilight.sun_color.to_linear();
        assert!((twi_lin.red / twi_lin.blue.max(1e-4)) > (noon_lin.red / noon_lin.blue.max(1e-4)));

        // Surface distance fog fades away cleanly at orbital altitudes and matches the sky horizon RGB.
        assert!((noon.fog_color.alpha() - 1.0).abs() < 1e-3);
        assert!(orbit.fog_color.alpha() < 0.05);
        let fog_lin = noon.fog_color.to_linear();
        let hor_lin = noon.horizon_color.to_linear();
        assert!((fog_lin.red - hor_lin.red).abs() < 1e-4);
        assert!((fog_lin.green - hor_lin.green).abs() < 1e-4);
        assert!((fog_lin.blue - hor_lin.blue).abs() < 1e-4);

        // Daytime fades stars out completely above sun_elev > 0.10; twilight/night & orbit reveal stars.
        assert_eq!(noon.star_alpha, 0.0);
        assert_eq!(day_low.star_alpha, 0.0);
        assert!(twilight.star_alpha > 0.05 && twilight.star_alpha < 0.95);
        assert!((night.star_alpha - 1.0).abs() < 1e-4);
        assert!(orbit.star_alpha > 0.9);
        assert!(noon.ground_bounce_lux.x > 0.0 && noon.ground_bounce_lux.y > 0.0);

        // Fresh world spawns in clear DAY with sun well above player's local horizon.
        let spawn_world = PlanetoryWorld::new(PlanetConfig::default());
        let spawn_elev = spawn_world
            .player
            .pos
            .normalize()
            .dot(spawn_world.sun_dir());
        assert!(
            spawn_elev > 0.25,
            "spawn must start with sun above horizon, got elev={spawn_elev}"
        );
        let spawn_light = compute_time_of_day_lighting(spawn_elev, 0.0);
        assert!(spawn_light.sun_illuminance >= 8_000.0);
    }

    #[test]
    fn terrain_chunk_normals_point_outward_from_planet_center() {
        let cfg = PlanetConfig::default();
        let worldgen = WorldGenerator::new(cfg);

        for face in 0..6u8 {
            let cid = ChunkId { face, ix: 7, iy: 9 };
            let (mesh, center_world) = build_chunk_mesh(cid, 16, &worldgen, None, 0);
            for (world_pos, n) in extract_positions_and_normals(&mesh, center_world) {
                let outward_dir = world_pos.normalize();
                let dot = n.normalize().dot(outward_dir.as_vec3());
                assert!(
                    dot > 0.0,
                    "chunk face {face} vertex normal pointed inward! dot={dot}"
                );
            }
        }
    }

    #[test]
    fn chunk_grass_patches_have_compact_height_upward_normals_and_ground_root_colors() {
        let cfg = PlanetConfig::default();
        let world = PlanetoryWorld::new(cfg);

        // Locate a grassy chunk near starter spawn that actually emits foliage patches.
        let nearby = ChunkId::chunks_within_radius(world.player.dir, 260.0, &cfg);
        let mut tested_chunk = false;
        for cid in nearby {
            let center_dir = cid.center_dir(cfg.chunks_per_face);
            let center_world = world.worldgen.ground_position(center_dir);
            let Some(mesh) = build_chunk_grass_patch_mesh(cid, &world, center_world) else {
                continue;
            };
            let VertexAttributeValues::Float32x3(pos) =
                mesh.attribute(Mesh::ATTRIBUTE_POSITION).expect("positions")
            else {
                panic!("expected Float32x3 positions");
            };
            let VertexAttributeValues::Float32x3(nrm) =
                mesh.attribute(Mesh::ATTRIBUTE_NORMAL).expect("normals")
            else {
                panic!("expected Float32x3 normals");
            };
            let VertexAttributeValues::Float32x4(col) =
                mesh.attribute(Mesh::ATTRIBUTE_COLOR).expect("colors")
            else {
                panic!("expected Float32x4 colors");
            };

            // Every blade has 5 vertices (root0, root1, mid0, mid1, tip).
            assert_eq!(pos.len() % 5, 0);
            for i in (0..pos.len()).step_by(5) {
                let root0 = center_world + Vec3::from_array(pos[i]).as_dvec3();
                let root1 = center_world + Vec3::from_array(pos[i + 1]).as_dvec3();
                let tip = center_world + Vec3::from_array(pos[i + 4]).as_dvec3();
                let root_mid = (root0 + root1) * 0.5;
                let blade_dir = root_mid.normalize();
                let blade_up = world.worldgen.sample_terrain_normal(blade_dir);

                let height = (tip - root_mid).dot(blade_up);
                assert!(
                    (0.24..=0.45).contains(&height),
                    "blade height out of [0.25, 0.45]m band: height={height}"
                );

                // Verify normal transfer aligns vertices cleanly along local terrain normal (`local_up`).
                let transferred_n = Vec3::from_array(nrm[i]);
                assert!(
                    transferred_n.normalize().dot(blade_up.as_vec3()) > 0.99,
                    "expected vertex normal transferred to local_up"
                );

                // Root color must be valid saturated linear green (never bright chartreuse/white).
                assert!(col[i][1] > col[i][0] && col[i][1] < 0.35);
            }
            tested_chunk = true;
            break;
        }
        assert!(
            tested_chunk,
            "expected at least one nearby grassy chunk to generate foliage patches"
        );
    }

    #[test]
    fn highest_lod_chunk_vertex_spacing_near_player_is_within_1_5m() {
        let cfg = PlanetConfig::default();
        let world = PlanetoryWorld::new(cfg);
        let leaves = select_quadtree_leaves(world.player.dir, 1.0, &cfg);

        // Verify every patch within 120m of the player is refined to max quadtree depth (level 2).
        let mut checked_patches = 0usize;
        for sel in leaves.values() {
            let d = great_circle_distance(
                world.player.dir,
                sel.patch.center_dir(cfg.chunks_per_face),
                cfg.radius,
            );
            if d <= 120.0 {
                assert_eq!(
                    sel.patch.level, 2,
                    "expected level-2 quadtree leaf at dist={d}, got {:?}",
                    sel.patch
                );
                assert_eq!(sel.subdivisions, 32);

                let (u_rng, v_rng) = sel.patch.uv_bounds();
                let (mesh, center_world) = build_chunk_mesh_region(
                    sel.patch.chunk_id,
                    u_rng,
                    v_rng,
                    sel.subdivisions,
                    &world.worldgen,
                    None,
                    0,
                );
                let verts = extract_positions_and_normals(&mesh, center_world);
                let grid = sel.subdivisions + 1;
                let mut max_horiz_step = 0.0_f64;
                for iy in 0..sel.subdivisions {
                    for ix in 0..sel.subdivisions {
                        let p0 = verts[iy * grid + ix].0;
                        let px = verts[iy * grid + ix + 1].0;
                        let py = verts[(iy + 1) * grid + ix].0;
                        let dir0 = p0.normalize();
                        // Compare tangent/horizontal spacing on the sphere (independent of cliff elevation delta).
                        let dx = (px - p0) - dir0 * (px - p0).dot(dir0);
                        let dy = (py - p0) - dir0 * (py - p0).dot(dir0);
                        max_horiz_step = max_horiz_step.max(dx.length()).max(dy.length());
                    }
                }
                assert!(
                    max_horiz_step <= 1.25,
                    "expected <= 1.25m near-player horizontal spacing, got {max_horiz_step}"
                );
                assert!(
                    max_horiz_step <= 1.5,
                    "expected <= 1.5m near-player vertex spacing, got {max_horiz_step}"
                );
                checked_patches += 1;
            }
        }
        assert!(
            checked_patches >= 8,
            "expected >= 8 near-player quadtree leaves within 120m, got {checked_patches}"
        );
    }

    #[test]
    fn adjacent_quadtree_leaf_and_chunk_boundary_normals_match() {
        let cfg = PlanetConfig::default();
        let worldgen = WorldGenerator::new(cfg);

        // Compare shared boundary between sibling depth-2 leaves inside one base ChunkId
        // and ensure quadtree partition emits zero overlapping parent+child regions.
        let cid = ChunkId {
            face: 0,
            ix: 8,
            iy: 8,
        };
        let left_leaf = TerrainPatchId {
            chunk_id: cid,
            level: 2,
            sub_x: 1,
            sub_y: 2,
        };
        let right_leaf = TerrainPatchId {
            chunk_id: cid,
            level: 2,
            sub_x: 2,
            sub_y: 2,
        };
        let subdiv = 32usize;
        let grid = subdiv + 1;
        let (ul, vl) = left_leaf.uv_bounds();
        let (ur, vr) = right_leaf.uv_bounds();
        let (ml, cl) = build_chunk_mesh_region(cid, ul, vl, subdiv, &worldgen, None, 0);
        let (mr, cr) = build_chunk_mesh_region(cid, ur, vr, subdiv, &worldgen, None, 0);
        let al = extract_positions_and_normals(&ml, cl);
        let ar = extract_positions_and_normals(&mr, cr);

        for iy in 0..grid {
            let (p_a, n_a) = al[iy * grid + subdiv];
            let (p_b, n_b) = ar[iy * grid];
            assert!(
                p_a.distance(p_b) < 1e-2,
                "quadtree leaf seam position mismatch at iy={iy}: {p_a} vs {p_b}"
            );
            let dot = n_a.normalize().dot(n_b.normalize());
            assert!(
                dot > 0.999,
                "quadtree leaf seam normal crease at iy={iy}: dot={dot}"
            );
        }

        // Verify partition exclusivity: every ChunkId covers total UV area = 1.0 exactly.
        let leaves = select_quadtree_leaves(cid.center_dir(cfg.chunks_per_face), 1.0, &cfg);
        let mut area_by_chunk: HashMap<ChunkId, f64> = HashMap::new();
        for patch in leaves.keys() {
            let area = 1.0 / f64::from(1u32 << (u32::from(patch.level) * 2));
            *area_by_chunk.entry(patch.chunk_id).or_default() += area;
        }
        assert_eq!(
            area_by_chunk.len(),
            6 * usize::from(cfg.chunks_per_face * cfg.chunks_per_face)
        );
        for (k, area) in area_by_chunk {
            assert!(
                (area - 1.0).abs() < 1e-9,
                "chunk {k:?} quadtree partition overlapped/gapped: area={area}"
            );
        }
    }

    #[test]
    fn terrain_noise_normal_image_is_256x256_tileable_with_valid_mips() {
        use bevy::{
            image::{ImageAddressMode, ImageSampler},
            render::render_resource::TextureFormat,
        };

        let img = build_terrain_noise_normal_image();
        assert_eq!(img.width(), 256);
        assert_eq!(img.height(), 256);
        assert_eq!(img.texture_descriptor.format, TextureFormat::Rgba8Unorm);
        assert_eq!(img.texture_descriptor.mip_level_count, 9);

        let expected_bytes: usize = (0..9)
            .map(|lvl| {
                let side = 256usize >> lvl;
                side * side * 4
            })
            .sum();
        let data = img.data.as_ref().expect("mipmapped image data");
        assert_eq!(data.len(), expected_bytes);

        let ImageSampler::Descriptor(desc) = &img.sampler else {
            panic!("expected explicit sampler descriptor");
        };
        assert_eq!(desc.address_mode_u, ImageAddressMode::Repeat);
        assert_eq!(desc.address_mode_v, ImageAddressMode::Repeat);

        // Verify periodic wrap continuity between x=0 and x=255 / y=0 and y=255 across mip0.
        let stride = 256 * 4;
        let max_edge_step = (0..256)
            .map(|y| {
                let left = data[y * stride] as i32;
                let right = data[y * stride + 255 * 4] as i32;
                (left - right).abs()
            })
            .max()
            .unwrap_or(0);
        assert!(
            max_edge_step <= 18,
            "expected smooth wrap seam on 256x256 FBM texture, got max step={max_edge_step}"
        );
    }

    #[test]
    fn far_hemisphere_chunk_culling_and_per_frame_rebuild_budget_work_cleanly() {
        let player_dir = DVec3::Y;
        assert!(!is_far_hemisphere_chunk(DVec3::Y, player_dir));
        assert!(!is_far_hemisphere_chunk(
            DVec3::new(0.98, -0.15, 0.0).normalize(),
            player_dir
        ));
        assert!(is_far_hemisphere_chunk(
            DVec3::new(0.9, -0.35, 0.0).normalize(),
            player_dir
        ));
        assert!(is_far_hemisphere_chunk(DVec3::NEG_Y, player_dir));

        let mut budget = ChunkRebuildBudget::new(MAX_CHUNK_REBUILDS_PER_FRAME);
        assert_eq!(budget.limit, 2);
        assert!(budget.try_consume());
        assert!(budget.try_consume());
        assert!(!budget.try_consume());
        assert_eq!(budget.used(), 2);

        // Headless ECS integration: verify startup hides far chunks & updates cap split builds to <= 2/frame.
        let mut app = App::new();
        app.add_plugins((
            MinimalPlugins,
            AssetPlugin::default(),
            TransformPlugin,
            super::super::PlanetoryHeadlessPlugin,
        ));
        app.init_asset::<Image>()
            .init_asset::<StandardMaterial>()
            .init_asset::<StylizedPropMaterial>()
            .init_asset::<PlanetTerrainMaterial>()
            .init_asset::<AtmosphereMaterial>()
            .init_asset::<OceanWaterMaterial>();
        app.add_systems(Startup, setup_planet_environment)
            .add_systems(Update, update_planet_chunks_and_shaders);
        app.finish();
        app.cleanup();

        app.update();
        let handles = app.world().resource::<PlanetRenderHandles>();
        assert_eq!(
            handles.chunks.len(),
            6 * 16 * 16,
            "all base coarse chunks should be registered"
        );
        let hidden_coarse = handles.chunks.values().filter(|s| !s.visible).count();
        assert!(
            hidden_coarse > 450,
            "expected far-hemisphere coarse chunks hidden, got hidden={hidden_coarse}"
        );
        assert!(
            handles.split_leaves.len() <= MAX_CHUNK_REBUILDS_PER_FRAME,
            "tick 1 exceeded 2-chunk build budget: built={}",
            handles.split_leaves.len()
        );
        let first_tick_leaves = handles.split_leaves.len();

        // Confirm all level-0 base chunks carry NotShadowCaster.
        let mut no_shadow_count = 0usize;
        for slot in handles.chunks.values() {
            if app
                .world()
                .entity(slot.entity)
                .contains::<NotShadowCaster>()
            {
                no_shadow_count += 1;
            }
        }
        assert_eq!(no_shadow_count, handles.chunks.len());

        // Tick 2 builds at most 2 more leaves cleanly.
        app.update();
        let handles_after = app.world().resource::<PlanetRenderHandles>();
        assert!(
            handles_after.split_leaves.len() <= first_tick_leaves + MAX_CHUNK_REBUILDS_PER_FRAME,
            "tick 2 exceeded 2-chunk build budget: {} -> {}",
            first_tick_leaves,
            handles_after.split_leaves.len()
        );
    }

    #[test]
    fn horizon_cull_threshold_tightens_on_surface_and_expands_toward_orbit() {
        let r = 1500.0;
        let surface_dot = horizon_cull_dot_threshold(r, 2.0);
        let mid_dot = horizon_cull_dot_threshold(r, 800.0);
        let orbit_dot = horizon_cull_dot_threshold(r, 20_000.0);

        assert!(
            (0.58..=0.62).contains(&surface_dot),
            "surface horizon cull dot should tighten cleanly beyond fog, got {surface_dot}"
        );
        assert!(
            mid_dot < surface_dot,
            "higher camera altitude must reveal more of planet horizon: surface={surface_dot}, mid={mid_dot}"
        );
        assert!(
            (orbit_dot - FAR_HEMISPHERE_DOT_THRESHOLD).abs() < 1e-6,
            "orbital view should open smoothly to FAR_HEMISPHERE_DOT_THRESHOLD, got {orbit_dot}"
        );
    }
}
