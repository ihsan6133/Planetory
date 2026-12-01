//! Deterministic headless simulation core for **Planetory**.
//!
//! Owns spherical & floating-origin math, procedural seed-based worldgen, sparse `rkyv` + `zstd`
//! delta-chunk storage, free-form normal-aligned placement, contiguous factory/belt/power/train/ship
//! simulation, native settlement sensory aggro & raids, and `f64` Newtonian orbital mechanics.

pub mod error;
pub mod factory;
pub mod items;
pub mod math;
pub mod natives;
pub mod orbital;
pub mod placement;
pub mod storage;
pub mod world;
pub mod worldgen;

pub use error::SimError;
pub use factory::{
    BeltItemSlot, BeltSegment, BuildingState, CargoShipUnit, FactoryTickReport, FactoryWorld,
    InserterLink, MachineStatus, NoiseEmitter, PowerNetworkStats, SimulationTier, TrainUnit,
};
pub use items::{
    CraftOrder, CraftingQueue, Inventory, InventorySlot, ItemCategory, ItemKind, ItemMeta,
    ItemStack, MachineClass, RECIPES, Recipe, RecipeId,
};
pub use math::{
    ChunkId, FloatingOrigin, PlanetConfig, geodesic_slerp, great_circle_distance, surface_basis,
    surface_orientation,
};
pub use natives::{
    AlertLevel, ArrowProjectile, NativeTickReport, NativeWeapon, NativeWorld, RaiderAgent,
    SettlementState,
};
pub use orbital::{
    OrbitalElements, OrbitalSatellite, OrbitalWorld, RocketPhase, RocketVehicle,
    atmospheric_density, compute_orbital_elements, gravity_accel,
};
pub use placement::{
    BuildingKind, PlacementAnchor, SnapConfig, SnapGuide, ValidatedPlacement,
    build_geodesic_spline, validate_freeform_placement,
};
pub use storage::{
    ChunkDelta, FoundationRecord, SaveStats, WorldSaveHeader, decode_chunk_delta,
    encode_chunk_delta, load_world_sparse, save_world_sparse,
};
pub use world::{PlanetoryWorld, PlayerSimState, WorldStepReport};
pub use worldgen::{
    Biome, GeneratedChunk, ResourceKind, ResourceVein, SettlementBlueprint, TerrainSample,
    TerrainSurfaceWeights, TreeInstance, WorldGenerator, compute_terrain_surface_weights,
};
