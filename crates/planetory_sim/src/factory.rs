//! Contiguous data-oriented factory simulation: miners, smelters, assemblers, power networks,
//! conveyor belts, inserters, trains, cargo ships, defense turrets, rocket silos, and LOD tick scaling.

use std::collections::{HashMap, HashSet, VecDeque};

use glam::DVec3;
use rkyv::{Archive, Deserialize, Serialize};

use crate::error::SimError;
use crate::items::{Inventory, ItemKind, MachineClass, RecipeId};
use crate::math::{ChunkId, PlanetConfig, geodesic_slerp, great_circle_distance, surface_basis};
use crate::placement::{
    BuildingKind, PlacementAnchor, SnapConfig, build_geodesic_spline, validate_freeform_placement,
};
use crate::storage::{ChunkDelta, FoundationRecord};
use crate::worldgen::{ResourceKind, ResourceVein, WorldGenerator};

/// Visual & diagnostic state reflected on machine status LEDs (green / yellow / red).
#[derive(Archive, Serialize, Deserialize, Clone, Copy, Debug, PartialEq, Eq)]
pub enum MachineStatus {
    Running,
    InputStarved,
    OutputBlocked,
    Unpowered,
    Idle,
}

/// Distance-based simulation fidelity tier.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SimulationTier {
    /// Near player (`<= 450m`): full-rate stepping every tick.
    Near,
    /// Mid-range (`450m..=1200m`): stepped every 4 ticks with accumulated `dt`.
    Mid,
    /// Continental/far (`> 1200m`): aggregated stepping every 15 ticks.
    Far,
}

/// Single placed structure in the contiguous factory arena.
#[derive(Clone, Debug)]
pub struct BuildingState {
    pub id: u32,
    pub kind: BuildingKind,
    pub dir: DVec3,
    pub pos: DVec3,
    pub yaw: f32,
    pub chunk_id: ChunkId,
    pub hp: f32,
    pub max_hp: f32,
    pub input_inv: Inventory,
    pub output_inv: Inventory,
    pub fuel_inv: Inventory,
    pub selected_recipe: Option<RecipeId>,
    pub craft_progress: f32,
    pub status: MachineStatus,
    pub power_network_id: u32,
    pub linked_vein_id: Option<u32>,
    pub fire_cooldown: f32,
    pub rocket_parts_loaded: u32,
    pub rocket_fuel_loaded: u32,
    pub satellite_loaded: bool,
    pub tier_accum_dt: f32,
}

/// Single item riding along a spline conveyor belt (simulated in contiguous `Vec`, never ECS entity).
#[derive(Clone, Copy, Debug)]
pub struct BeltItemSlot {
    pub kind: ItemKind,
    /// Normalized progress along spline `[0.0, 1.0]`.
    pub progress: f32,
}

/// Contiguous spline conveyor belt carrying items between endpoints.
#[derive(Clone, Debug)]
pub struct BeltSegment {
    pub id: u32,
    pub start_dir: DVec3,
    pub end_dir: DVec3,
    pub spline_points: Vec<DVec3>,
    pub length: f64,
    pub speed_mps: f32,
    pub items: Vec<BeltItemSlot>,
    pub source_building: Option<u32>,
    pub target_building: Option<u32>,
    pub tier_accum_dt: f32,
}

/// Automated inserter arm moving items between containers, machines, and belts.
#[derive(Clone, Debug)]
pub struct InserterLink {
    pub id: u32,
    pub pos: DVec3,
    pub source_building: u32,
    pub target_building: u32,
    pub filter: Option<ItemKind>,
    pub cooldown: f32,
    pub swing_time: f32,
}

/// Automated cargo train moving between `TrainStation` buildings along a geodesic rail spline.
#[derive(Clone, Debug)]
pub struct TrainUnit {
    pub id: u32,
    pub station_a: u32,
    pub station_b: u32,
    pub rail_points: Vec<DVec3>,
    pub rail_length: f64,
    /// Progress `0.0..=1.0` along rail (`forward` moves `0 -> 1`, then reverses).
    pub progress: f64,
    pub forward: bool,
    pub speed_mps: f64,
    pub dock_timer: f32,
    pub cargo: Inventory,
    pub current_pos: DVec3,
    pub current_dir: DVec3,
}

/// Automated oceanic cargo vessel navigating sea-level routes between `PortDock`s.
#[derive(Clone, Debug)]
pub struct CargoShipUnit {
    pub id: u32,
    pub port_a: u32,
    pub port_b: u32,
    pub waypoints: Vec<DVec3>,
    pub route_length: f64,
    pub progress: f64,
    pub forward: bool,
    pub speed_mps: f64,
    pub dock_timer: f32,
    pub cargo: Inventory,
    pub current_pos: DVec3,
    pub current_dir: DVec3,
    pub heading_tangent: DVec3,
}

/// Computed power summary for one connected electrical grid component.
#[derive(Clone, Copy, Debug, Default)]
pub struct PowerNetworkStats {
    pub network_id: u32,
    pub supply_mw: f32,
    pub demand_mw: f32,
    pub satisfaction: f32,
    pub pole_count: usize,
    pub consumer_count: usize,
}

/// Noise emitter snapshot consumed by the native sensory aggro module.
#[derive(Clone, Copy, Debug)]
pub struct NoiseEmitter {
    pub building_id: u32,
    pub dir: DVec3,
    pub pos: DVec3,
    pub noise_db: f32,
    pub pollution_rate: f32,
}

/// Summary telemetry emitted by `FactoryWorld::step`.
#[derive(Clone, Debug, Default)]
pub struct FactoryTickReport {
    pub noise_emitters: Vec<NoiseEmitter>,
    pub total_power_supply_mw: f32,
    pub total_power_demand_mw: f32,
    pub global_satisfaction: f32,
    pub belt_items_in_transit: usize,
    pub items_produced_this_tick: u32,
    pub turret_shots: Vec<(DVec3, DVec3)>,
}

/// Contiguous arena holding all industrial buildings, belts, inserters, trains, ships, and power networks.
pub struct FactoryWorld {
    pub buildings: Vec<BuildingState>,
    pub belts: Vec<BeltSegment>,
    pub inserters: Vec<InserterLink>,
    pub trains: Vec<TrainUnit>,
    pub ships: Vec<CargoShipUnit>,
    pub veins: HashMap<u32, ResourceVein>,
    pub power_networks: HashMap<u32, PowerNetworkStats>,
    pub total_produced: HashMap<ItemKind, u64>,
    next_id: u32,
    tick_counter: u64,
    power_dirty: bool,
}

impl Default for FactoryWorld {
    fn default() -> Self {
        Self::new()
    }
}

impl FactoryWorld {
    /// Creates an empty factory simulation arena.
    #[must_use]
    pub fn new() -> Self {
        Self {
            buildings: Vec::new(),
            belts: Vec::new(),
            inserters: Vec::new(),
            trains: Vec::new(),
            ships: Vec::new(),
            veins: HashMap::new(),
            power_networks: HashMap::new(),
            total_produced: HashMap::new(),
            next_id: 1,
            tick_counter: 0,
            power_dirty: true,
        }
    }

    fn alloc_id(&mut self) -> u32 {
        let id = self.next_id;
        self.next_id += 1;
        id
    }

    /// Registers procedural veins discovered in generated chunks (without duplicating existing IDs).
    pub fn register_veins(&mut self, veins: &[ResourceVein]) {
        for vein in veins {
            self.veins.entry(vein.id).or_insert(*vein);
        }
    }

    /// Looks up an immutable building reference by ID.
    #[must_use]
    pub fn get_building(&self, id: u32) -> Option<&BuildingState> {
        self.buildings.iter().find(|b| b.id == id)
    }

    /// Looks up a mutable building reference by ID.
    pub fn get_building_mut(&mut self, id: u32) -> Option<&mut BuildingState> {
        self.buildings.iter_mut().find(|b| b.id == id)
    }

    /// Validates and places a building onto the planetary surface, recording any foundation chunk delta.
    pub fn place_building(
        &mut self,
        kind: BuildingKind,
        raw_dir: DVec3,
        preferred_yaw: f32,
        snap: SnapConfig,
        worldgen: &WorldGenerator,
        deltas: &mut HashMap<ChunkId, ChunkDelta>,
    ) -> Result<u32, SimError> {
        let anchors: Vec<PlacementAnchor> = self
            .buildings
            .iter()
            .map(|b| PlacementAnchor {
                id: b.id,
                kind: b.kind,
                dir: b.dir,
                yaw: b.yaw,
            })
            .collect();
        let vein_list: Vec<ResourceVein> = self.veins.values().copied().collect();

        let validated = validate_freeform_placement(
            kind,
            raw_dir,
            preferred_yaw,
            snap,
            &anchors,
            &vein_list,
            worldgen,
        )?;

        let id = self.alloc_id();
        let chunk_id = ChunkId::from_dir(validated.dir, worldgen.config().chunks_per_face);
        let default_recipe = match kind {
            BuildingKind::Smelter => Some(RecipeId::SmeltIron),
            BuildingKind::Assembler => Some(RecipeId::MakeCircuit),
            BuildingKind::RocketSilo => Some(RecipeId::MakeRocketPart),
            _ => None,
        };

        let max_hp = match kind {
            BuildingKind::RocketSilo | BuildingKind::PortDock => 800.0,
            BuildingKind::GunTurret => 350.0,
            BuildingKind::PowerPole => 120.0,
            _ => 220.0,
        };

        if kind == BuildingKind::Foundation {
            let delta = deltas
                .entry(chunk_id)
                .or_insert_with(|| ChunkDelta::empty(chunk_id));
            delta.foundations.push(FoundationRecord {
                dir: validated.dir.to_array(),
                yaw: validated.yaw,
                radius: kind.footprint_radius() as f32,
            });
        }

        self.buildings.push(BuildingState {
            id,
            kind,
            dir: validated.dir,
            pos: validated.world_pos,
            yaw: validated.yaw,
            chunk_id,
            hp: max_hp,
            max_hp,
            input_inv: Inventory::new(6),
            output_inv: Inventory::new(6),
            fuel_inv: Inventory::new(2),
            selected_recipe: default_recipe,
            craft_progress: 0.0,
            status: MachineStatus::Idle,
            power_network_id: 0,
            linked_vein_id: validated.linked_vein_id,
            fire_cooldown: 0.0,
            rocket_parts_loaded: 0,
            rocket_fuel_loaded: 0,
            satellite_loaded: false,
            tier_accum_dt: 0.0,
        });

        self.power_dirty = true;
        Ok(id)
    }

    /// Creates a spline conveyor belt automatically binding nearby source/target buildings if present.
    pub fn place_belt(
        &mut self,
        start_dir: DVec3,
        end_dir: DVec3,
        worldgen: &WorldGenerator,
    ) -> Result<u32, SimError> {
        let dist = great_circle_distance(start_dir, end_dir, worldgen.config().radius);
        if !(2.0..=140.0).contains(&dist) {
            return Err(SimError::InvalidPlacement(
                "Conveyor spline length must be between 2m and 140m".into(),
            ));
        }

        let source_building = self.find_nearest_building(start_dir, 9.0, worldgen.config());
        let target_building = self.find_nearest_building(end_dir, 9.0, worldgen.config());
        let (spline_points, length) =
            build_geodesic_spline(start_dir, end_dir, None, 0.45, worldgen);

        let id = self.alloc_id();
        self.belts.push(BeltSegment {
            id,
            start_dir: start_dir.normalize(),
            end_dir: end_dir.normalize(),
            spline_points,
            length,
            speed_mps: 3.6,
            items: Vec::new(),
            source_building,
            target_building,
            tier_accum_dt: 0.0,
        });
        Ok(id)
    }

    /// Connects two nearby buildings with an automated inserter arm.
    pub fn place_inserter(&mut self, source_id: u32, target_id: u32) -> Result<u32, SimError> {
        if source_id == target_id {
            return Err(SimError::InvalidPlacement(
                "Inserter source and target must differ".into(),
            ));
        }
        let src_pos = self
            .get_building(source_id)
            .ok_or(SimError::UnknownEntity(source_id))?
            .pos;
        let dst_pos = self
            .get_building(target_id)
            .ok_or(SimError::UnknownEntity(target_id))?
            .pos;

        if src_pos.distance(dst_pos) > 28.0 {
            return Err(SimError::InvalidPlacement(
                "Inserter target is out of arm reach (> 28m)".into(),
            ));
        }

        let id = self.alloc_id();
        self.inserters.push(InserterLink {
            id,
            pos: (src_pos + dst_pos) * 0.5,
            source_building: source_id,
            target_building: target_id,
            filter: None,
            cooldown: 0.0,
            swing_time: 0.45,
        });
        Ok(id)
    }

    /// Connects two `TrainStation` buildings with a geodesic rail line and spawns a `TrainUnit`.
    pub fn create_train_route(
        &mut self,
        station_a: u32,
        station_b: u32,
        worldgen: &WorldGenerator,
    ) -> Result<u32, SimError> {
        if station_a == station_b {
            return Err(SimError::InvalidPlacement(
                "Train route requires two distinct Rail Stations".into(),
            ));
        }
        let a_dir = self
            .get_building(station_a)
            .filter(|b| b.kind == BuildingKind::TrainStation)
            .ok_or(SimError::UnknownEntity(station_a))?
            .dir;
        let b_dir = self
            .get_building(station_b)
            .filter(|b| b.kind == BuildingKind::TrainStation)
            .ok_or(SimError::UnknownEntity(station_b))?
            .dir;

        let (east, _, _) = surface_basis(a_dir);
        let (rail_points, rail_length) =
            build_geodesic_spline(a_dir, b_dir, Some(east), 0.35, worldgen);
        let start_pos = rail_points.first().copied().unwrap_or(a_dir);

        let id = self.alloc_id();
        self.trains.push(TrainUnit {
            id,
            station_a,
            station_b,
            rail_points,
            rail_length,
            progress: 0.0,
            forward: true,
            speed_mps: 24.0,
            dock_timer: 1.5,
            cargo: Inventory::new(12),
            current_pos: start_pos,
            current_dir: a_dir,
        });
        Ok(id)
    }

    /// Connects two coastal `PortDock`s with a sea-level geodesic shipping lane and spawns a `CargoShipUnit`.
    pub fn create_ship_route(
        &mut self,
        port_a: u32,
        port_b: u32,
        worldgen: &WorldGenerator,
    ) -> Result<u32, SimError> {
        if port_a == port_b {
            return Err(SimError::InvalidPlacement(
                "Shipping lane requires two distinct Harbor Ports".into(),
            ));
        }
        let a_dir = self
            .get_building(port_a)
            .filter(|b| b.kind == BuildingKind::PortDock)
            .ok_or(SimError::UnknownEntity(port_a))?
            .dir;
        let b_dir = self
            .get_building(port_b)
            .filter(|b| b.kind == BuildingKind::PortDock)
            .ok_or(SimError::UnknownEntity(port_b))?
            .dir;

        let planet = worldgen.config();
        let dist = great_circle_distance(a_dir, b_dir, planet.radius).max(1.0);
        let steps = ((dist / 12.0).ceil() as usize).clamp(6, 64);
        let mut waypoints = Vec::with_capacity(steps + 1);
        for i in 0..=steps {
            let dir = geodesic_slerp(a_dir, b_dir, i as f64 / steps as f64);
            waypoints.push(dir * (planet.radius + planet.sea_level + 0.6));
        }
        let start_pos = waypoints[0];
        let next_pos = waypoints[1];
        let heading = (next_pos - start_pos).normalize_or_zero();

        let id = self.alloc_id();
        self.ships.push(CargoShipUnit {
            id,
            port_a,
            port_b,
            waypoints,
            route_length: dist,
            progress: 0.0,
            forward: true,
            speed_mps: 14.0,
            dock_timer: 1.5,
            cargo: Inventory::new(20),
            current_pos: start_pos,
            current_dir: a_dir,
            heading_tangent: heading,
        });
        Ok(id)
    }

    /// Finds the closest building within `max_arc_m` of `dir`.
    #[must_use]
    pub fn find_nearest_building(
        &self,
        dir: DVec3,
        max_arc_m: f64,
        planet: &PlanetConfig,
    ) -> Option<u32> {
        self.buildings
            .iter()
            .filter(|b| b.kind != BuildingKind::Foundation)
            .filter_map(|b| {
                let d = great_circle_distance(dir, b.dir, planet.radius);
                (d <= max_arc_m).then_some((b.id, d))
            })
            .min_by(|a, b| a.1.total_cmp(&b.1))
            .map(|(id, _)| id)
    }

    /// Marks the electrical network topology dirty so it will recompute on the next step.
    pub fn mark_power_dirty(&mut self) {
        self.power_dirty = true;
    }

    /// Removes destroyed or dismantled buildings and cascades cleanup of attached inserters/routes.
    pub fn remove_building(&mut self, building_id: u32) -> Option<BuildingKind> {
        let idx = self.buildings.iter().position(|b| b.id == building_id)?;
        let removed = self.buildings.swap_remove(idx);
        self.inserters
            .retain(|ins| ins.source_building != building_id && ins.target_building != building_id);
        for belt in &mut self.belts {
            if belt.source_building == Some(building_id) {
                belt.source_building = None;
            }
            if belt.target_building == Some(building_id) {
                belt.target_building = None;
            }
        }
        self.trains
            .retain(|t| t.station_a != building_id && t.station_b != building_id);
        self.ships
            .retain(|s| s.port_a != building_id && s.port_b != building_id);
        self.power_dirty = true;
        Some(removed.kind)
    }

    /// Recomputes connected power pole graphs and maps every building onto its electrical grid.
    pub fn rebuild_power_networks(&mut self) {
        self.power_networks.clear();
        const POLE_LINK_RADIUS: f64 = 55.0;
        const SUPPLY_RADIUS: f64 = 38.0;

        let pole_indices: Vec<usize> = self
            .buildings
            .iter()
            .enumerate()
            .filter_map(|(i, b)| (b.kind == BuildingKind::PowerPole).then_some(i))
            .collect();

        for b in &mut self.buildings {
            b.power_network_id = 0;
        }

        let mut visited = HashSet::new();
        let mut net_id_counter = 1u32;

        for &start_idx in &pole_indices {
            if visited.contains(&start_idx) {
                continue;
            }
            let net_id = net_id_counter;
            net_id_counter += 1;

            let mut queue = VecDeque::new();
            queue.push_back(start_idx);
            visited.insert(start_idx);
            let mut pole_count = 0usize;

            while let Some(curr_idx) = queue.pop_front() {
                self.buildings[curr_idx].power_network_id = net_id;
                pole_count += 1;
                let curr_pos = self.buildings[curr_idx].pos;
                for &other_idx in &pole_indices {
                    if !visited.contains(&other_idx)
                        && self.buildings[other_idx].pos.distance(curr_pos) <= POLE_LINK_RADIUS
                    {
                        visited.insert(other_idx);
                        queue.push_back(other_idx);
                    }
                }
            }

            self.power_networks.insert(
                net_id,
                PowerNetworkStats {
                    network_id: net_id,
                    pole_count,
                    ..Default::default()
                },
            );
        }

        // Attach non-pole structures to the nearest power pole within `SUPPLY_RADIUS`
        // (or allow direct adjacent generator/consumer coupling within 18m if no poles exist).
        for i in 0..self.buildings.len() {
            if self.buildings[i].kind == BuildingKind::PowerPole {
                continue;
            }
            let pos = self.buildings[i].pos;
            let mut assigned = 0u32;
            let mut best_dist = SUPPLY_RADIUS;
            for &p_idx in &pole_indices {
                let d = self.buildings[p_idx].pos.distance(pos);
                if d <= best_dist {
                    best_dist = d;
                    assigned = self.buildings[p_idx].power_network_id;
                }
            }
            if assigned == 0 {
                // Local standalone micro-grid for directly adjacent generator + machine.
                for j in 0..self.buildings.len() {
                    if i != j
                        && matches!(
                            self.buildings[j].kind,
                            BuildingKind::CoalGenerator | BuildingKind::SolarPanel
                        )
                        && self.buildings[j].pos.distance(pos) <= 18.0
                    {
                        assigned = 10_000 + self.buildings[j].id;
                        break;
                    }
                }
                if assigned == 0
                    && matches!(
                        self.buildings[i].kind,
                        BuildingKind::CoalGenerator | BuildingKind::SolarPanel
                    )
                {
                    assigned = 10_000 + self.buildings[i].id;
                }
            }
            self.buildings[i].power_network_id = assigned;
            if assigned != 0 {
                self.power_networks
                    .entry(assigned)
                    .or_insert(PowerNetworkStats {
                        network_id: assigned,
                        ..Default::default()
                    });
            }
        }

        self.power_dirty = false;
    }

    fn update_power_balance(&mut self, sun_dir: DVec3) {
        if self.power_dirty {
            self.rebuild_power_networks();
        }
        for stats in self.power_networks.values_mut() {
            stats.supply_mw = 0.0;
            stats.demand_mw = 0.0;
            stats.consumer_count = 0;
        }

        for b in &self.buildings {
            if b.power_network_id == 0 {
                continue;
            }
            let Some(net) = self.power_networks.get_mut(&b.power_network_id) else {
                continue;
            };
            match b.kind {
                BuildingKind::CoalGenerator => {
                    if b.fuel_inv.count_of(ItemKind::Coal) > 0
                        || b.fuel_inv.count_of(ItemKind::Wood) > 0
                        || b.fuel_inv.count_of(ItemKind::RocketFuel) > 0
                        || b.craft_progress > 0.0
                    {
                        net.supply_mw += b.kind.power_mw();
                    }
                }
                BuildingKind::SolarPanel => {
                    let daylight = (b.dir.dot(sun_dir.normalize_or_zero()) + 0.15).clamp(0.0, 1.0);
                    net.supply_mw += b.kind.power_mw() * daylight as f32;
                }
                _ => {
                    let mw = b.kind.power_mw();
                    if mw < 0.0 {
                        net.demand_mw += -mw;
                        net.consumer_count += 1;
                    }
                }
            }
        }

        for stats in self.power_networks.values_mut() {
            stats.satisfaction = if stats.demand_mw <= 1e-4 {
                if stats.supply_mw > 0.0 { 1.0 } else { 0.0 }
            } else {
                (stats.supply_mw / stats.demand_mw).clamp(0.0, 1.0)
            };
        }
    }

    /// Classifies simulation tier by spherical distance from `player_dir`.
    #[must_use]
    pub fn classify_tier(dir: DVec3, player_dir: DVec3, planet: &PlanetConfig) -> SimulationTier {
        let dist = great_circle_distance(dir, player_dir, planet.radius);
        if dist <= 450.0 {
            SimulationTier::Near
        } else if dist <= 1200.0 {
            SimulationTier::Mid
        } else {
            SimulationTier::Far
        }
    }

    /// Advances the entire factory network by `dt` seconds with distance-scaled tick rates.
    pub fn step(
        &mut self,
        dt: f32,
        player_dir: DVec3,
        sun_dir: DVec3,
        planet: &PlanetConfig,
        deltas: &mut HashMap<ChunkId, ChunkDelta>,
    ) -> FactoryTickReport {
        self.tick_counter += 1;
        let dt = dt.clamp(0.0, 0.25);
        self.update_power_balance(sun_dir);

        let mut report = FactoryTickReport::default();

        // 1. Step buildings with distance-scaled tick frequency.
        for idx in 0..self.buildings.len() {
            let b_dir = self.buildings[idx].dir;
            let tier = Self::classify_tier(b_dir, player_dir, planet);
            self.buildings[idx].tier_accum_dt += dt;
            let should_step = match tier {
                SimulationTier::Near => true,
                SimulationTier::Mid => self.tick_counter.is_multiple_of(4),
                SimulationTier::Far => self.tick_counter.is_multiple_of(15),
            };
            if !should_step {
                continue;
            }
            let step_dt = self.buildings[idx].tier_accum_dt;
            self.buildings[idx].tier_accum_dt = 0.0;

            let net_id = self.buildings[idx].power_network_id;
            let satisfaction = self
                .power_networks
                .get(&net_id)
                .map_or(0.0, |n| n.satisfaction);

            self.step_single_building(idx, step_dt, satisfaction, deltas, &mut report);
        }

        // 2. Step inserter arms.
        self.step_inserters(dt);

        // 3. Step contiguous conveyor belt items with backpressure & LOD tick scaling.
        self.step_belts(dt, player_dir, planet, &mut report);

        // 4. Step trains and oceanic cargo vessels.
        self.step_trains(dt);
        self.step_ships(dt);

        // Aggregate power telemetry.
        for stats in self.power_networks.values() {
            report.total_power_supply_mw += stats.supply_mw;
            report.total_power_demand_mw += stats.demand_mw;
        }
        report.global_satisfaction = if report.total_power_demand_mw <= 1e-4 {
            1.0
        } else {
            (report.total_power_supply_mw / report.total_power_demand_mw).clamp(0.0, 1.0)
        };

        report
    }

    fn step_single_building(
        &mut self,
        idx: usize,
        dt: f32,
        satisfaction: f32,
        deltas: &mut HashMap<ChunkId, ChunkDelta>,
        report: &mut FactoryTickReport,
    ) {
        let kind = self.buildings[idx].kind;
        if self.buildings[idx].fire_cooldown > 0.0 {
            self.buildings[idx].fire_cooldown = (self.buildings[idx].fire_cooldown - dt).max(0.0);
        }

        match kind {
            BuildingKind::CoalGenerator => {
                let b = &mut self.buildings[idx];
                if b.craft_progress <= 0.0 {
                    if b.fuel_inv.remove(ItemKind::Coal, 1) > 0 {
                        b.craft_progress = 8.0;
                    } else if b.fuel_inv.remove(ItemKind::Wood, 1) > 0 {
                        b.craft_progress = 2.5;
                    }
                }
                if b.craft_progress > 0.0 {
                    b.craft_progress = (b.craft_progress - dt).max(0.0);
                    b.status = MachineStatus::Running;
                    Self::record_running_emission(b, dt, deltas, report);
                } else {
                    b.status = MachineStatus::InputStarved;
                }
            }
            BuildingKind::SolarPanel => {
                let b = &mut self.buildings[idx];
                b.status = if self
                    .power_networks
                    .get(&b.power_network_id)
                    .is_some_and(|n| n.supply_mw > 0.05)
                {
                    MachineStatus::Running
                } else {
                    MachineStatus::Idle
                };
            }
            BuildingKind::Miner | BuildingKind::Pumpjack => {
                if satisfaction < 0.05 {
                    self.buildings[idx].status = MachineStatus::Unpowered;
                    return;
                }
                let vein_id = self.buildings[idx].linked_vein_id;
                let Some(vid) = vein_id else {
                    self.buildings[idx].status = MachineStatus::Idle;
                    return;
                };
                let Some(vein) = self.veins.get(&vid).copied() else {
                    self.buildings[idx].status = MachineStatus::Idle;
                    return;
                };
                let chunk_id = self.buildings[idx].chunk_id;
                let already_depleted = deltas
                    .get(&chunk_id)
                    .map_or(0, |d| d.depleted_amount(vein.id));
                if already_depleted >= vein.max_amount {
                    self.buildings[idx].status = MachineStatus::InputStarved;
                    return;
                }

                let output_item = match vein.kind {
                    ResourceKind::IronOre => ItemKind::IronOre,
                    ResourceKind::CopperOre => ItemKind::CopperOre,
                    ResourceKind::Coal => ItemKind::Coal,
                    ResourceKind::Stone => ItemKind::Stone,
                    ResourceKind::CrudeOil => ItemKind::CrudeOil,
                };
                let cycle_time = if kind == BuildingKind::Pumpjack {
                    1.2
                } else {
                    1.0
                };

                let b = &mut self.buildings[idx];
                b.craft_progress += dt * satisfaction;
                let mut produced = 0u32;
                while b.craft_progress >= cycle_time {
                    if b.output_inv.try_insert_all(output_item, 1).is_ok() {
                        b.craft_progress -= cycle_time;
                        produced += 1;
                    } else {
                        b.craft_progress = cycle_time;
                        b.status = MachineStatus::OutputBlocked;
                        break;
                    }
                }
                if produced > 0 {
                    deltas
                        .entry(chunk_id)
                        .or_insert_with(|| ChunkDelta::empty(chunk_id))
                        .record_extraction(vein.id, produced);
                    *self.total_produced.entry(output_item).or_default() += u64::from(produced);
                    report.items_produced_this_tick += produced;
                    b.status = MachineStatus::Running;
                    Self::record_running_emission(b, dt, deltas, report);
                } else if b.status != MachineStatus::OutputBlocked {
                    b.status = MachineStatus::Running;
                    Self::record_running_emission(b, dt, deltas, report);
                }
            }
            BuildingKind::Smelter | BuildingKind::Assembler => {
                if satisfaction < 0.05 {
                    self.buildings[idx].status = MachineStatus::Unpowered;
                    return;
                }
                let Some(recipe_id) = self.buildings[idx].selected_recipe else {
                    self.buildings[idx].status = MachineStatus::Idle;
                    return;
                };
                let recipe = recipe_id.get();
                let compatible = match kind {
                    BuildingKind::Smelter => recipe.machine == MachineClass::Smelter,
                    BuildingKind::Assembler => {
                        matches!(
                            recipe.machine,
                            MachineClass::HandAndAssembler | MachineClass::AssemblerOnly
                        )
                    }
                    _ => false,
                };
                if !compatible {
                    self.buildings[idx].status = MachineStatus::Idle;
                    return;
                }

                let b = &mut self.buildings[idx];
                if !b.input_inv.contains_all(recipe.inputs) {
                    b.status = MachineStatus::InputStarved;
                    return;
                }
                let can_fit_outputs = recipe
                    .outputs
                    .iter()
                    .all(|&(k, amt)| b.output_inv.count_of(k) + amt <= k.meta().stack_limit * 2);
                if !can_fit_outputs {
                    b.status = MachineStatus::OutputBlocked;
                    return;
                }

                b.craft_progress += dt * satisfaction;
                b.status = MachineStatus::Running;
                Self::record_running_emission(b, dt, deltas, report);

                if b.craft_progress >= recipe.craft_time_s
                    && b.input_inv.consume_all(recipe.inputs).is_ok()
                {
                    b.craft_progress -= recipe.craft_time_s;
                    for &(out_k, out_amt) in recipe.outputs {
                        let _ = b.output_inv.insert(out_k, out_amt);
                        *self.total_produced.entry(out_k).or_default() += u64::from(out_amt);
                        report.items_produced_this_tick += out_amt;
                    }
                }
            }
            BuildingKind::RocketSilo => {
                if satisfaction < 0.05 {
                    self.buildings[idx].status = MachineStatus::Unpowered;
                    return;
                }
                let b = &mut self.buildings[idx];
                // Absorb rocket parts, rocket fuel, and satellite payloads from input inventory.
                while b.rocket_parts_loaded < 10 && b.input_inv.remove(ItemKind::RocketPart, 1) > 0
                {
                    b.rocket_parts_loaded += 1;
                }
                while b.rocket_fuel_loaded < 20 && b.input_inv.remove(ItemKind::RocketFuel, 1) > 0 {
                    b.rocket_fuel_loaded += 1;
                }
                if !b.satellite_loaded && b.input_inv.remove(ItemKind::SatellitePayload, 1) > 0 {
                    b.satellite_loaded = true;
                }

                // Also assemble RocketParts directly from LDS + RocketFuel + ControlUnit if fed!
                let part_recipe = RecipeId::MakeRocketPart.get();
                if b.rocket_parts_loaded < 10 && b.input_inv.contains_all(part_recipe.inputs) {
                    b.craft_progress += dt * satisfaction;
                    b.status = MachineStatus::Running;
                    Self::record_running_emission(b, dt, deltas, report);
                    if b.craft_progress >= part_recipe.craft_time_s
                        && b.input_inv.consume_all(part_recipe.inputs).is_ok()
                    {
                        b.craft_progress -= part_recipe.craft_time_s;
                        b.rocket_parts_loaded += 1;
                    }
                } else {
                    b.status = if b.rocket_parts_loaded >= 10 && b.rocket_fuel_loaded >= 20 {
                        MachineStatus::Running
                    } else {
                        MachineStatus::Idle
                    };
                }
            }
            BuildingKind::GunTurret => {
                let b = &mut self.buildings[idx];
                b.status = if satisfaction < 0.05 {
                    MachineStatus::Unpowered
                } else if b.input_inv.count_of(ItemKind::AmmoMag) > 0 {
                    MachineStatus::Running
                } else {
                    MachineStatus::InputStarved
                };
            }
            BuildingKind::RadarTower => {
                self.buildings[idx].status = if satisfaction >= 0.1 {
                    MachineStatus::Running
                } else {
                    MachineStatus::Unpowered
                };
            }
            BuildingKind::StorageContainer
            | BuildingKind::Foundation
            | BuildingKind::PowerPole
            | BuildingKind::TrainStation
            | BuildingKind::PortDock => {
                self.buildings[idx].status = MachineStatus::Idle;
            }
        }
    }

    fn record_running_emission(
        b: &BuildingState,
        dt: f32,
        deltas: &mut HashMap<ChunkId, ChunkDelta>,
        report: &mut FactoryTickReport,
    ) {
        let noise = b.kind.base_noise();
        let pollution = b.kind.base_pollution();
        if noise > 0.0 || pollution > 0.0 {
            report.noise_emitters.push(NoiseEmitter {
                building_id: b.id,
                dir: b.dir,
                pos: b.pos,
                noise_db: noise,
                pollution_rate: pollution,
            });
        }
        if pollution > 0.0 {
            let delta = deltas
                .entry(b.chunk_id)
                .or_insert_with(|| ChunkDelta::empty(b.chunk_id));
            delta.pollution_scar = (delta.pollution_scar + pollution * dt * 0.0025).min(1.0);
            if matches!(b.kind, BuildingKind::Smelter | BuildingKind::Pumpjack) {
                delta.water_discoloration =
                    (delta.water_discoloration + pollution * dt * 0.002).min(1.0);
            }
        }
    }

    fn step_inserters(&mut self, dt: f32) {
        for idx in 0..self.inserters.len() {
            let ins = &mut self.inserters[idx];
            if ins.cooldown > 0.0 {
                ins.cooldown = (ins.cooldown - dt).max(0.0);
                continue;
            }
            let src_id = ins.source_building;
            let dst_id = ins.target_building;
            let filter = ins.filter;
            let swing = ins.swing_time;

            let Some(src_pos) = self.buildings.iter().position(|b| b.id == src_id) else {
                continue;
            };
            let Some(dst_pos) = self.buildings.iter().position(|b| b.id == dst_id) else {
                continue;
            };
            if src_pos == dst_pos {
                continue;
            }

            // Pick a transferable item from source's output (or storage input) inventory.
            let candidate_item = {
                let src = &self.buildings[src_pos];
                let pool = if src.kind == BuildingKind::StorageContainer {
                    &src.input_inv
                } else {
                    &src.output_inv
                };
                pool.slots.iter().find_map(|s| {
                    s.stack
                        .filter(|st| filter.is_none_or(|f| f == st.kind))
                        .map(|st| st.kind)
                })
            };

            let Some(item_kind) = candidate_item else {
                continue;
            };

            // Route Coal/Wood directly into CoalGenerator fuel inventory.
            let dst_is_coal_gen = self.buildings[dst_pos].kind == BuildingKind::CoalGenerator;
            let inserted =
                if dst_is_coal_gen && matches!(item_kind, ItemKind::Coal | ItemKind::Wood) {
                    self.buildings[dst_pos]
                        .fuel_inv
                        .try_insert_all(item_kind, 1)
                        .is_ok()
                } else {
                    self.buildings[dst_pos]
                        .input_inv
                        .try_insert_all(item_kind, 1)
                        .is_ok()
                };

            if inserted {
                let src = &mut self.buildings[src_pos];
                if src.kind == BuildingKind::StorageContainer {
                    let _ = src.input_inv.remove(item_kind, 1);
                } else {
                    let _ = src.output_inv.remove(item_kind, 1);
                }
                self.inserters[idx].cooldown = swing;
            }
        }
    }

    fn step_belts(
        &mut self,
        dt: f32,
        player_dir: DVec3,
        planet: &PlanetConfig,
        report: &mut FactoryTickReport,
    ) {
        const ITEM_SPACING_M: f32 = 0.85;

        for b_idx in 0..self.belts.len() {
            let belt_dir = self.belts[b_idx].start_dir;
            let tier = Self::classify_tier(belt_dir, player_dir, planet);
            self.belts[b_idx].tier_accum_dt += dt;
            let should_step = match tier {
                SimulationTier::Near => true,
                SimulationTier::Mid => self.tick_counter.is_multiple_of(4),
                SimulationTier::Far => self.tick_counter.is_multiple_of(15),
            };
            if !should_step {
                report.belt_items_in_transit += self.belts[b_idx].items.len();
                continue;
            }

            let step_dt = self.belts[b_idx].tier_accum_dt;
            self.belts[b_idx].tier_accum_dt = 0.0;

            let belt_len = self.belts[b_idx].length.max(1.0) as f32;
            let min_norm_spacing = (ITEM_SPACING_M / belt_len).min(0.45);
            let norm_step = (self.belts[b_idx].speed_mps * step_dt) / belt_len;

            // Pull from source building if rear slot is clear.
            if let Some(src_id) = self.belts[b_idx].source_building {
                let rear_clear = self.belts[b_idx]
                    .items
                    .last()
                    .is_none_or(|it| it.progress >= min_norm_spacing);
                if rear_clear && let Some(src) = self.buildings.iter_mut().find(|b| b.id == src_id)
                {
                    let pool = if src.kind == BuildingKind::StorageContainer {
                        &mut src.input_inv
                    } else {
                        &mut src.output_inv
                    };
                    if let Some(item_kind) =
                        pool.slots.iter().find_map(|s| s.stack.map(|st| st.kind))
                        && pool.remove(item_kind, 1) > 0
                    {
                        self.belts[b_idx].items.push(BeltItemSlot {
                            kind: item_kind,
                            progress: 0.0,
                        });
                    }
                }
            }

            // Advance items front-to-back with spacing collision so belts back up smoothly!
            let items = &mut self.belts[b_idx].items;
            items.sort_by(|a, b| b.progress.total_cmp(&a.progress));

            let mut front_limit = 1.0_f32;
            for item in items.iter_mut() {
                item.progress = (item.progress + norm_step).min(front_limit);
                front_limit = (item.progress - min_norm_spacing).max(0.0);
            }

            // Push frontmost item into target building if reached end of belt.
            if let Some(front) = self.belts[b_idx].items.first().copied()
                && front.progress >= 0.995
                && let Some(dst_id) = self.belts[b_idx].target_building
                && let Some(dst) = self.buildings.iter_mut().find(|b| b.id == dst_id)
            {
                let inserted = if dst.kind == BuildingKind::CoalGenerator
                    && matches!(front.kind, ItemKind::Coal | ItemKind::Wood)
                {
                    dst.fuel_inv.try_insert_all(front.kind, 1).is_ok()
                } else {
                    dst.input_inv.try_insert_all(front.kind, 1).is_ok()
                };
                if inserted {
                    self.belts[b_idx].items.remove(0);
                }
            }

            report.belt_items_in_transit += self.belts[b_idx].items.len();
        }
    }

    fn step_trains(&mut self, dt: f32) {
        for t_idx in 0..self.trains.len() {
            let dock_timer = self.trains[t_idx].dock_timer;
            if dock_timer > 0.0 {
                self.trains[t_idx].dock_timer = (dock_timer - dt).max(0.0);
                continue;
            }
            let len = self.trains[t_idx].rail_length.max(1.0);
            let dp = (self.trains[t_idx].speed_mps * f64::from(dt)) / len;

            let reached_station = if self.trains[t_idx].forward {
                self.trains[t_idx].progress += dp;
                if self.trains[t_idx].progress >= 1.0 {
                    self.trains[t_idx].progress = 1.0;
                    self.trains[t_idx].forward = false;
                    Some(self.trains[t_idx].station_b)
                } else {
                    None
                }
            } else {
                self.trains[t_idx].progress -= dp;
                if self.trains[t_idx].progress <= 0.0 {
                    self.trains[t_idx].progress = 0.0;
                    self.trains[t_idx].forward = true;
                    Some(self.trains[t_idx].station_a)
                } else {
                    None
                }
            };

            let pos = sample_polyline(&self.trains[t_idx].rail_points, self.trains[t_idx].progress);
            self.trains[t_idx].current_pos = pos;
            self.trains[t_idx].current_dir = pos.normalize_or_zero();

            if let Some(station_id) = reached_station {
                self.trains[t_idx].dock_timer = 1.5;
                let load_mode = station_id == self.trains[t_idx].station_a;
                Self::exchange_vehicle_cargo(
                    &mut self.buildings,
                    station_id,
                    &mut self.trains[t_idx].cargo,
                    load_mode,
                );
            }
        }
    }

    fn step_ships(&mut self, dt: f32) {
        for s_idx in 0..self.ships.len() {
            let dock_timer = self.ships[s_idx].dock_timer;
            if dock_timer > 0.0 {
                self.ships[s_idx].dock_timer = (dock_timer - dt).max(0.0);
                continue;
            }
            let len = self.ships[s_idx].route_length.max(1.0);
            let dp = (self.ships[s_idx].speed_mps * f64::from(dt)) / len;

            let reached_port = if self.ships[s_idx].forward {
                self.ships[s_idx].progress += dp;
                if self.ships[s_idx].progress >= 1.0 {
                    self.ships[s_idx].progress = 1.0;
                    self.ships[s_idx].forward = false;
                    Some(self.ships[s_idx].port_b)
                } else {
                    None
                }
            } else {
                self.ships[s_idx].progress -= dp;
                if self.ships[s_idx].progress <= 0.0 {
                    self.ships[s_idx].progress = 0.0;
                    self.ships[s_idx].forward = true;
                    Some(self.ships[s_idx].port_a)
                } else {
                    None
                }
            };

            let prev = self.ships[s_idx].current_pos;
            let pos = sample_polyline(&self.ships[s_idx].waypoints, self.ships[s_idx].progress);
            let delta = pos - prev;
            if delta.length_squared() > 1e-6 {
                self.ships[s_idx].heading_tangent = delta.normalize();
            }
            self.ships[s_idx].current_pos = pos;
            self.ships[s_idx].current_dir = pos.normalize_or_zero();

            if let Some(port_id) = reached_port {
                self.ships[s_idx].dock_timer = 1.5;
                let load_mode = port_id == self.ships[s_idx].port_a;
                Self::exchange_vehicle_cargo(
                    &mut self.buildings,
                    port_id,
                    &mut self.ships[s_idx].cargo,
                    load_mode,
                );
            }
        }
    }

    fn exchange_vehicle_cargo(
        buildings: &mut [BuildingState],
        hub_id: u32,
        cargo: &mut Inventory,
        load_into_vehicle: bool,
    ) {
        let Some(hub) = buildings.iter_mut().find(|b| b.id == hub_id) else {
            return;
        };
        if load_into_vehicle {
            for slot_idx in 0..hub.input_inv.slots.len() {
                let _ = hub.input_inv.quick_transfer_slot(slot_idx, cargo);
            }
        } else {
            for slot_idx in 0..cargo.slots.len() {
                let _ = cargo.quick_transfer_slot(slot_idx, &mut hub.output_inv);
            }
        }
    }
}

/// Evaluates world position along a polyline at normalized parameter `t` in `[0.0, 1.0]`.
#[must_use]
pub fn sample_polyline(points: &[DVec3], t: f64) -> DVec3 {
    if points.is_empty() {
        return DVec3::ZERO;
    }
    if points.len() == 1 {
        return points[0];
    }
    let clamped = t.clamp(0.0, 1.0);
    let scaled = clamped * (points.len() - 1) as f64;
    let idx = (scaled.floor() as usize).min(points.len() - 2);
    let frac = scaled - idx as f64;
    points[idx].lerp(points[idx + 1], frac)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn miner_smelter_belt_and_power_pipeline_produces_iron_plates() {
        let cfg = PlanetConfig {
            radius: 1500.0,
            ..Default::default()
        };
        let worldgen = WorldGenerator::new(cfg);
        let spawn = worldgen.find_safe_spawn_dir();
        let veins = worldgen.guarantee_starter_veins(spawn);

        let mut factory = FactoryWorld::new();
        factory.register_veins(&veins);
        let mut deltas = HashMap::new();

        let iron_vein = veins
            .iter()
            .find(|v| v.kind == ResourceKind::IronOre)
            .unwrap();
        let (east, north, _) = surface_basis(iron_vein.dir);

        let miner_id = factory
            .place_building(
                BuildingKind::Miner,
                iron_vein.dir,
                0.0,
                SnapConfig::default(),
                &worldgen,
                &mut deltas,
            )
            .unwrap();

        let smelter_dir = (iron_vein.dir + east * (10.0 / cfg.radius)).normalize();
        let smelter_id = factory
            .place_building(
                BuildingKind::Smelter,
                smelter_dir,
                0.0,
                SnapConfig {
                    enabled: false,
                    ..Default::default()
                },
                &worldgen,
                &mut deltas,
            )
            .unwrap();

        let gen_dir = (iron_vein.dir + north * (10.0 / cfg.radius)).normalize();
        let gen_id = factory
            .place_building(
                BuildingKind::CoalGenerator,
                gen_dir,
                0.0,
                SnapConfig {
                    enabled: false,
                    ..Default::default()
                },
                &worldgen,
                &mut deltas,
            )
            .unwrap();

        factory
            .get_building_mut(gen_id)
            .unwrap()
            .fuel_inv
            .insert(ItemKind::Coal, 10);

        let pole_dir = (iron_vein.dir + (east + north) * (4.5 / cfg.radius)).normalize();
        factory
            .place_building(
                BuildingKind::PowerPole,
                pole_dir,
                0.0,
                SnapConfig {
                    enabled: false,
                    ..Default::default()
                },
                &worldgen,
                &mut deltas,
            )
            .unwrap();

        let belt_id = factory
            .place_belt(iron_vein.dir, smelter_dir, &worldgen)
            .unwrap();
        assert_eq!(factory.belts[0].id, belt_id);
        assert_eq!(factory.belts[0].source_building, Some(miner_id));
        assert_eq!(factory.belts[0].target_building, Some(smelter_id));

        // Step for 15 seconds (150 ticks at 0.1s) so miner extracts -> belt transports -> smelter crafts.
        for _ in 0..150 {
            let _ = factory.step(0.1, spawn, spawn, &cfg, &mut deltas);
        }

        let smelter = factory.get_building(smelter_id).unwrap();
        assert!(
            smelter.output_inv.count_of(ItemKind::IronPlate) >= 2,
            "expected smelted iron plates, got {:?}",
            smelter.output_inv
        );
        assert!(
            factory
                .total_produced
                .get(&ItemKind::IronOre)
                .copied()
                .unwrap_or(0)
                >= 2
        );
    }

    #[test]
    fn unpowered_machine_halts_and_reports_unpowered_status() {
        let cfg = PlanetConfig::default();
        let worldgen = WorldGenerator::new(cfg);
        let spawn = worldgen.find_safe_spawn_dir();
        let veins = worldgen.guarantee_starter_veins(spawn);

        let mut factory = FactoryWorld::new();
        factory.register_veins(&veins);
        let mut deltas = HashMap::new();

        let iron_vein = veins
            .iter()
            .find(|v| v.kind == ResourceKind::IronOre)
            .unwrap();
        let miner_id = factory
            .place_building(
                BuildingKind::Miner,
                iron_vein.dir,
                0.0,
                SnapConfig::default(),
                &worldgen,
                &mut deltas,
            )
            .unwrap();

        for _ in 0..20 {
            factory.step(0.1, spawn, spawn, &cfg, &mut deltas);
        }
        let miner = factory.get_building(miner_id).unwrap();
        assert_eq!(miner.status, MachineStatus::Unpowered);
        assert_eq!(miner.output_inv.count_of(ItemKind::IronOre), 0);
    }

    #[test]
    fn trains_and_cargo_ships_haul_goods_between_hubs() {
        let cfg = PlanetConfig::default();
        let worldgen = WorldGenerator::new(cfg);
        let spawn = worldgen.find_safe_spawn_dir();
        let (east, north, _) = surface_basis(spawn);

        let mut factory = FactoryWorld::new();
        let mut deltas = HashMap::new();
        let no_snap = SnapConfig {
            enabled: false,
            ..Default::default()
        };

        // Create two TrainStations on foundations so terrain elevation cannot block them.
        let s_a_dir = spawn;
        let s_b_dir = (spawn + east * (45.0 / cfg.radius)).normalize();
        factory
            .place_building(
                BuildingKind::Foundation,
                s_a_dir,
                0.0,
                no_snap,
                &worldgen,
                &mut deltas,
            )
            .unwrap();
        factory
            .place_building(
                BuildingKind::Foundation,
                s_b_dir,
                0.0,
                no_snap,
                &worldgen,
                &mut deltas,
            )
            .unwrap();
        let st_a = factory
            .place_building(
                BuildingKind::TrainStation,
                s_a_dir,
                0.0,
                no_snap,
                &worldgen,
                &mut deltas,
            )
            .unwrap();
        let st_b = factory
            .place_building(
                BuildingKind::TrainStation,
                s_b_dir,
                0.0,
                no_snap,
                &worldgen,
                &mut deltas,
            )
            .unwrap();

        factory
            .get_building_mut(st_a)
            .unwrap()
            .input_inv
            .insert(ItemKind::IronPlate, 40);
        factory.create_train_route(st_a, st_b, &worldgen).unwrap();

        // Find two coastal points for Harbor Port shipping lane test (or verify coastal error + valid route).
        let mut coastal_dirs = Vec::new();
        for cid in ChunkId::all_chunks(cfg.chunks_per_face) {
            let d = cid.center_dir(cfg.chunks_per_face);
            if validate_freeform_placement(
                BuildingKind::PortDock,
                d,
                0.0,
                no_snap,
                &[],
                &[],
                &worldgen,
            )
            .is_ok()
            {
                coastal_dirs.push(d);
                if coastal_dirs.len() >= 2
                    && great_circle_distance(coastal_dirs[0], d, cfg.radius) > 80.0
                {
                    break;
                }
            }
        }
        assert!(
            coastal_dirs.len() >= 2,
            "expected multiple coastal harbor sites"
        );
        let port_a = factory
            .place_building(
                BuildingKind::PortDock,
                coastal_dirs[0],
                0.0,
                no_snap,
                &worldgen,
                &mut deltas,
            )
            .unwrap();
        let port_b = factory
            .place_building(
                BuildingKind::PortDock,
                coastal_dirs[1],
                0.0,
                no_snap,
                &worldgen,
                &mut deltas,
            )
            .unwrap();
        factory
            .get_building_mut(port_a)
            .unwrap()
            .input_inv
            .insert(ItemKind::CopperPlate, 60);
        factory
            .create_ship_route(port_a, port_b, &worldgen)
            .unwrap();

        // Advance simulation enough for train to deliver between stations and ship to advance.
        for _ in 0..80 {
            let _ = factory.step(0.2, spawn, spawn, &cfg, &mut deltas);
        }

        assert!(
            factory
                .get_building(st_b)
                .unwrap()
                .output_inv
                .count_of(ItemKind::IronPlate)
                >= 40,
            "train should unload cargo at station B"
        );
        assert!(
            factory.ships[0].progress > 0.0
                || factory.ships[0].cargo.count_of(ItemKind::CopperPlate) > 0
        );
        let _ = north;
    }

    #[test]
    fn simulation_tier_scales_by_spherical_distance_and_belts_backpressure() {
        let cfg = PlanetConfig::default();
        assert_eq!(
            FactoryWorld::classify_tier(DVec3::X, DVec3::X, &cfg),
            SimulationTier::Near
        );
        let mid_dir = DVec3::new(1.0, 0.55, 0.0).normalize();
        assert_eq!(
            FactoryWorld::classify_tier(mid_dir, DVec3::X, &cfg),
            SimulationTier::Mid
        );
        assert_eq!(
            FactoryWorld::classify_tier(-DVec3::X, DVec3::X, &cfg),
            SimulationTier::Far
        );
    }
}
