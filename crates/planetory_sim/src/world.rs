//! Top-level deterministic `PlanetoryWorld` orchestrating terrain, player, factory, natives,
//! orbital mechanics, and sparse persistence.

use std::collections::HashMap;
use std::path::Path;

use glam::DVec3;

use crate::error::SimError;
use crate::factory::{FactoryTickReport, FactoryWorld};
use crate::items::{CraftingQueue, Inventory, ItemKind};
use crate::math::{ChunkId, PlanetConfig, great_circle_distance};
use crate::natives::{NativeTickReport, NativeWorld};
use crate::orbital::OrbitalWorld;
use crate::placement::{BuildingKind, SnapConfig};
use crate::storage::{
    ChunkDelta, SaveStats, WorldSaveHeader, load_world_sparse, save_world_sparse,
};
use crate::worldgen::{GeneratedChunk, ResourceKind, WorldGenerator};

/// Player avatar simulation state on the spherical globe.
#[derive(Clone, Debug)]
pub struct PlayerSimState {
    pub dir: DVec3,
    pub pos: DVec3,
    pub vel: DVec3,
    pub is_grounded: bool,
    pub coyote_timer_s: f32,
    pub hp: f32,
    pub max_hp: f32,
    pub inventory: Inventory,
    pub crafting_queue: CraftingQueue,
    pub hotbar: [Option<ItemKind>; 9],
    pub selected_hotbar: usize,
    pub jetpack_fuel: f32,
}

/// Complete telemetry returned by `PlanetoryWorld::step`.
#[derive(Clone, Debug, Default)]
pub struct WorldStepReport {
    pub factory: FactoryTickReport,
    pub natives: NativeTickReport,
    pub satellites_deployed_this_tick: Vec<u32>,
    pub crafted_items: Vec<(ItemKind, u32)>,
}

/// Unified deterministic simulation container for Planetory.
pub struct PlanetoryWorld {
    pub config: PlanetConfig,
    pub worldgen: WorldGenerator,
    pub factory: FactoryWorld,
    pub natives: NativeWorld,
    pub orbital: OrbitalWorld,
    pub deltas: HashMap<ChunkId, ChunkDelta>,
    pub chunk_cache: HashMap<ChunkId, GeneratedChunk>,
    pub player: PlayerSimState,
    pub sim_tick: u64,
    pub sim_time_s: f64,
    pub sun_angle_rad: f64,
}

impl PlanetoryWorld {
    /// Initializes a brand-new Planetory world with starter gear and nearby starter mineral veins.
    #[must_use]
    pub fn new(config: PlanetConfig) -> Self {
        let worldgen = WorldGenerator::new(config);
        let spawn_dir = worldgen.find_safe_spawn_dir();
        let spawn_pos = spawn_dir * worldgen.sample_terrain_radius(spawn_dir);

        let mut factory = FactoryWorld::new();
        let starter_veins = worldgen.guarantee_starter_veins(spawn_dir);
        factory.register_veins(&starter_veins);

        let settlements = worldgen.collect_all_settlements(spawn_dir);
        let natives = NativeWorld::from_blueprints(settlements);

        let mut inv = Inventory::new(36);
        // Starter expedition kit so players can explore, place initial automation, and expand immediately.
        inv.insert(ItemKind::Miner, 2);
        inv.insert(ItemKind::Smelter, 2);
        inv.insert(ItemKind::CoalGenerator, 1);
        inv.insert(ItemKind::SolarPanel, 2);
        inv.insert(ItemKind::PowerPole, 8);
        inv.insert(ItemKind::BeltConveyor, 24);
        inv.insert(ItemKind::Inserter, 6);
        inv.insert(ItemKind::StorageContainer, 2);
        inv.insert(ItemKind::Foundation, 16);
        inv.insert(ItemKind::GunTurret, 2);
        inv.insert(ItemKind::AmmoMag, 40);
        inv.insert(ItemKind::Coal, 25);
        inv.insert(ItemKind::IronPlate, 30);
        inv.insert(ItemKind::CopperPlate, 20);
        inv.insert(ItemKind::Wood, 20);
        inv.insert(ItemKind::Stone, 20);

        let hotbar = [
            Some(ItemKind::Miner),
            Some(ItemKind::Smelter),
            Some(ItemKind::Assembler),
            Some(ItemKind::CoalGenerator),
            Some(ItemKind::PowerPole),
            Some(ItemKind::BeltConveyor),
            Some(ItemKind::Foundation),
            Some(ItemKind::GunTurret),
            Some(ItemKind::RocketSilo),
        ];

        // Orient initial solar angle so the player lands in bright morning daylight.
        let initial_sun_angle = spawn_dir.z.atan2(spawn_dir.x) - 0.35;

        let mut world = Self {
            config,
            worldgen,
            factory,
            natives,
            orbital: OrbitalWorld::new(),
            deltas: HashMap::new(),
            chunk_cache: HashMap::new(),
            player: PlayerSimState {
                dir: spawn_dir,
                pos: spawn_pos,
                vel: DVec3::ZERO,
                is_grounded: true,
                coyote_timer_s: 0.1,
                hp: 100.0,
                max_hp: 100.0,
                inventory: inv,
                crafting_queue: CraftingQueue::default(),
                hotbar,
                selected_hotbar: 0,
                jetpack_fuel: 100.0,
            },
            sim_tick: 0,
            sim_time_s: 0.0,
            sun_angle_rad: initial_sun_angle,
        };

        // Pre-populate chunks around starter base so veins & forests are ready.
        let nearby = ChunkId::chunks_within_radius(spawn_dir, 300.0, &config);
        for cid in nearby {
            world.ensure_chunk_loaded(cid);
        }

        world
    }

    /// Returns the rotating unit sun direction for day/night cycles and solar power scaling.
    #[must_use]
    pub fn sun_dir(&self) -> DVec3 {
        DVec3::new(self.sun_angle_rad.cos(), 0.28, self.sun_angle_rad.sin()).normalize()
    }

    /// Lazily generates and caches `chunk_id` and registers its veins with the factory simulation.
    pub fn ensure_chunk_loaded(&mut self, chunk_id: ChunkId) -> &GeneratedChunk {
        if !self.chunk_cache.contains_key(&chunk_id) {
            let chunk = self.worldgen.generate_chunk(chunk_id);
            self.factory.register_veins(&chunk.veins);
            self.chunk_cache.insert(chunk_id, chunk);
        }
        &self.chunk_cache[&chunk_id]
    }

    /// Manually harvests a tree or mineral vein near `target_dir` and inserts resources into player inventory.
    pub fn harvest_near(
        &mut self,
        target_dir: DVec3,
        reach_m: f64,
    ) -> Result<(ItemKind, u32), SimError> {
        let cid = ChunkId::from_dir(target_dir, self.config.chunks_per_face);
        self.ensure_chunk_loaded(cid);

        // 1. Check nearby mineral vein first.
        let nearest_vein = self
            .factory
            .veins
            .values()
            .filter_map(|v| {
                let d = great_circle_distance(target_dir, v.dir, self.config.radius);
                (d <= reach_m + f64::from(v.radius)).then_some((*v, d))
            })
            .min_by(|a, b| a.1.total_cmp(&b.1))
            .map(|(v, _)| v);

        if let Some(vein) = nearest_vein {
            let vein_chunk = ChunkId::from_dir(vein.dir, self.config.chunks_per_face);
            let depleted = self
                .deltas
                .get(&vein_chunk)
                .map_or(0, |d| d.depleted_amount(vein.id));
            if depleted < vein.max_amount {
                let item = match vein.kind {
                    ResourceKind::IronOre => ItemKind::IronOre,
                    ResourceKind::CopperOre => ItemKind::CopperOre,
                    ResourceKind::Coal => ItemKind::Coal,
                    ResourceKind::Stone => ItemKind::Stone,
                    ResourceKind::CrudeOil => ItemKind::CrudeOil,
                };
                self.player.inventory.try_insert_all(item, 2)?;
                self.deltas
                    .entry(vein_chunk)
                    .or_insert_with(|| ChunkDelta::empty(vein_chunk))
                    .record_extraction(vein.id, 2);
                return Ok((item, 2));
            }
        }

        // 2. Check nearby unfelled trees (leaving visible forest clearing scar in ChunkDelta!).
        let cleared = self
            .deltas
            .get(&cid)
            .map(|d| d.cleared_trees.as_slice())
            .unwrap_or(&[]);
        let active_trees = WorldGenerator::active_trees(&self.chunk_cache[&cid], cleared);
        if let Some(tree) = active_trees
            .into_iter()
            .filter(|t| great_circle_distance(target_dir, t.dir, self.config.radius) <= reach_m)
            .min_by(|a, b| {
                great_circle_distance(target_dir, a.dir, self.config.radius).total_cmp(
                    &great_circle_distance(target_dir, b.dir, self.config.radius),
                )
            })
        {
            self.player.inventory.try_insert_all(ItemKind::Wood, 4)?;
            self.deltas
                .entry(cid)
                .or_insert_with(|| ChunkDelta::empty(cid))
                .clear_tree(tree.index);
            return Ok((ItemKind::Wood, 4));
        }

        Err(SimError::InvalidPlacement(
            "No harvestable ore vein or tree within reach".into(),
        ))
    }

    /// Places the specified building from player's inventory onto `target_dir`.
    pub fn place_from_inventory(
        &mut self,
        kind: BuildingKind,
        target_dir: DVec3,
        yaw: f32,
        snap: SnapConfig,
    ) -> Result<u32, SimError> {
        let item = kind.as_item();
        if self.player.inventory.count_of(item) == 0 {
            return Err(SimError::InsufficientItems {
                item: item.meta().name,
                required: 1,
            });
        }
        let id = self.factory.place_building(
            kind,
            target_dir,
            yaw,
            snap,
            &self.worldgen,
            &mut self.deltas,
        )?;
        let _ = self.player.inventory.remove(item, 1);
        Ok(id)
    }

    /// Launches a rocket from an existing `RocketSilo` when fueled & assembled (or returns typed error).
    pub fn launch_rocket_from_silo(&mut self, silo_id: u32) -> Result<u32, SimError> {
        let silo = self
            .factory
            .get_building_mut(silo_id)
            .filter(|b| b.kind == BuildingKind::RocketSilo)
            .ok_or(SimError::UnknownEntity(silo_id))?;

        if silo.rocket_parts_loaded < 10 {
            return Err(SimError::InsufficientItems {
                item: "Rocket Part",
                required: 10 - silo.rocket_parts_loaded,
            });
        }
        if silo.rocket_fuel_loaded < 20 {
            return Err(SimError::InsufficientItems {
                item: "Rocket Fuel",
                required: 20 - silo.rocket_fuel_loaded,
            });
        }

        let has_sat = silo.satellite_loaded;
        let launch_pos = silo.pos;
        let launch_dir = silo.dir;
        silo.rocket_parts_loaded = 0;
        silo.rocket_fuel_loaded = 0;
        silo.satellite_loaded = false;

        let rocket_id =
            self.orbital
                .launch_rocket(silo_id, launch_pos, launch_dir, has_sat, &self.config);
        Ok(rocket_id)
    }

    /// Advances the entire spherical planet simulation by `dt` seconds.
    pub fn step(&mut self, dt: f32) -> WorldStepReport {
        let dt = dt.clamp(0.0, 0.25);
        self.sim_tick += 1;
        self.sim_time_s += f64::from(dt);
        // Complete one full planetary solar cycle every 180 seconds for visible night/day transitions.
        self.sun_angle_rad = (self.sun_angle_rad + f64::from(dt) * (std::f64::consts::TAU / 180.0))
            % std::f64::consts::TAU;

        let crafted_items = self
            .player
            .crafting_queue
            .tick(dt, &mut self.player.inventory);

        let sun_dir = self.sun_dir();
        let factory_report =
            self.factory
                .step(dt, self.player.dir, sun_dir, &self.config, &mut self.deltas);

        let native_report = self.natives.step(
            dt,
            &factory_report.noise_emitters,
            &mut self.factory,
            self.player.pos,
            &self.worldgen,
        );

        if native_report.player_damage_taken > 0.0 {
            self.player.hp = (self.player.hp - native_report.player_damage_taken).max(0.0);
        }

        let sats = self.orbital.step(f64::from(dt), &self.config);

        WorldStepReport {
            factory: factory_report,
            natives: native_report,
            satellites_deployed_this_tick: sats,
            crafted_items,
        }
    }

    /// Saves sparse chunk deltas and world header to `save_dir`.
    pub fn save_sparse(&self, save_dir: &Path) -> Result<SaveStats, SimError> {
        let header = WorldSaveHeader {
            format_version: 1,
            planet: self.config,
            sim_tick: self.sim_tick,
            player_dir: self.player.dir.to_array(),
            player_hp: self.player.hp,
            player_slots: self.player.inventory.slots.clone(),
            satellites_launched: self.orbital.satellites.len() as u32,
        };
        save_world_sparse(save_dir, &header, &self.deltas)
    }

    /// Restores world deltas and player metadata from a sparse save directory.
    pub fn load_sparse(save_dir: &Path) -> Result<Self, SimError> {
        let (header, deltas) = load_world_sparse(save_dir)?;
        let mut world = Self::new(header.planet);
        world.sim_tick = header.sim_tick;
        world.player.dir = DVec3::from_array(header.player_dir).normalize_or_zero();
        world.player.pos =
            world.player.dir * world.worldgen.sample_terrain_radius(world.player.dir);
        world.player.is_grounded = true;
        world.player.hp = header.player_hp;
        world.player.inventory.slots = header.player_slots;
        world.deltas = deltas;
        Ok(world)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::TempDir;

    #[test]
    fn full_world_gameplay_harvest_craft_save_and_reload() {
        let mut world = PlanetoryWorld::new(PlanetConfig::default());
        let spawn = world.player.dir;

        // Harvest nearby tree or vein and verify sparse delta is created.
        let nearby_vein_dir = world.factory.veins.values().next().unwrap().dir;
        let (kind, amt) = world.harvest_near(nearby_vein_dir, 12.0).unwrap();
        assert_eq!(amt, 2);
        assert!(world.player.inventory.count_of(kind) >= 2);

        // Place a Solar Panel from starter inventory.
        let panel_id = world
            .place_from_inventory(BuildingKind::SolarPanel, spawn, 0.3, SnapConfig::default())
            .unwrap();
        assert!(world.factory.get_building(panel_id).is_some());

        // Step world simulation.
        for _ in 0..20 {
            let _ = world.step(0.1);
        }

        // Sparse save + reload round-trip.
        let dir = TempDir::new().unwrap();
        let stats = world.save_sparse(dir.path()).unwrap();
        assert!(stats.modified_chunks_written >= 1);
        let reloaded = PlanetoryWorld::load_sparse(dir.path()).unwrap();
        assert_eq!(reloaded.sim_tick, world.sim_tick);
        assert_eq!(reloaded.deltas, world.deltas);
    }

    #[test]
    fn fueled_silo_launches_rocket_into_orbit_and_deploys_satellite() {
        let mut world = PlanetoryWorld::new(PlanetConfig::default());
        world.player.inventory.insert(ItemKind::RocketSilo, 1);

        let silo_dir = world.player.dir;
        let silo_id = world
            .place_from_inventory(
                BuildingKind::RocketSilo,
                silo_dir,
                0.0,
                SnapConfig::default(),
            )
            .unwrap();
        {
            let silo = world.factory.get_building_mut(silo_id).unwrap();
            silo.rocket_parts_loaded = 10;
            silo.rocket_fuel_loaded = 20;
            silo.satellite_loaded = true;
        }

        let rocket_id = world.launch_rocket_from_silo(silo_id).unwrap();
        assert_eq!(rocket_id, 1);

        for _ in 0..1000 {
            let rep = world.step(0.1);
            if !rep.satellites_deployed_this_tick.is_empty() {
                break;
            }
        }
        assert_eq!(world.orbital.satellites.len(), 1);
    }
}
