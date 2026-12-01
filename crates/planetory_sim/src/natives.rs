//! Native humanoid settlements, sensory noise & pollution aggro, and low-tech raiding parties
//! armed with knives, spears, and bows, plus automated gun turret defense resolution.

use glam::DVec3;

use crate::factory::{BuildingState, FactoryWorld, NoiseEmitter};
use crate::items::ItemKind;
use crate::math::great_circle_distance;
use crate::placement::BuildingKind;
use crate::worldgen::{SettlementBlueprint, WorldGenerator};

/// Low-tech native weaponry equipped by settlement defenders and raiders.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NativeWeapon {
    Knife,
    Spear,
    Bow,
}

impl NativeWeapon {
    /// Attack reach in meters along the surface.
    #[must_use]
    pub const fn range_m(self) -> f64 {
        match self {
            Self::Knife => 3.0,
            Self::Spear => 5.5,
            Self::Bow => 28.0,
        }
    }

    /// Damage dealt per hit.
    #[must_use]
    pub const fn damage(self) -> f32 {
        match self {
            Self::Knife => 7.0,
            Self::Spear => 12.0,
            Self::Bow => 9.0,
        }
    }

    /// Cooldown between strikes/shots in seconds.
    #[must_use]
    pub const fn cooldown_s(self) -> f32 {
        match self {
            Self::Knife => 0.75,
            Self::Spear => 1.25,
            Self::Bow => 1.85,
        }
    }
}

/// Diplomatic/alertness state of a native settlement.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AlertLevel {
    Neutral,
    Agitated,
    Hostile,
}

/// Live settlement runtime state tracking noise & pollution exposure.
#[derive(Clone, Debug)]
pub struct SettlementState {
    pub blueprint: SettlementBlueprint,
    /// Instantaneous perceived industrial noise (`dB` scaled).
    pub noise_level: f32,
    /// Accumulated drifting pollution/smog load (`0.0..=1.0+`).
    pub pollution_level: f32,
    /// Aggregate sensory aggro (`0.0..=1.0`).
    pub aggro: f32,
    pub alert_level: AlertLevel,
    pub raid_cooldown: f32,
}

/// Active native warrior raiding noisy/polluting infrastructure.
#[derive(Clone, Debug)]
pub struct RaiderAgent {
    pub id: u32,
    pub settlement_id: u32,
    pub weapon: NativeWeapon,
    pub dir: DVec3,
    pub pos: DVec3,
    pub hp: f32,
    pub max_hp: f32,
    pub speed_mps: f64,
    pub target_building_id: Option<u32>,
    pub attack_cooldown: f32,
}

/// In-flight arrow launched by bow-armed native raiders.
#[derive(Clone, Debug)]
pub struct ArrowProjectile {
    pub pos: DVec3,
    pub vel: DVec3,
    pub target_building_id: Option<u32>,
    pub damage: f32,
    pub ttl_s: f32,
}

/// Simulation events produced by `NativeWorld::step`.
#[derive(Clone, Debug, Default)]
pub struct NativeTickReport {
    pub destroyed_buildings: Vec<u32>,
    pub turret_shots: Vec<(DVec3, DVec3)>,
    pub player_damage_taken: f32,
    pub raiders_defeated: u32,
}

/// Manages all settlements, sensory aggro accumulation, raiders, and turret/raider combat.
pub struct NativeWorld {
    pub settlements: Vec<SettlementState>,
    pub raiders: Vec<RaiderAgent>,
    pub arrows: Vec<ArrowProjectile>,
    next_raider_id: u32,
}

impl NativeWorld {
    /// Initializes live settlements from deterministic worldgen blueprints.
    #[must_use]
    pub fn from_blueprints(blueprints: Vec<SettlementBlueprint>) -> Self {
        let settlements = blueprints
            .into_iter()
            .map(|blueprint| SettlementState {
                blueprint,
                noise_level: 0.0,
                pollution_level: 0.0,
                aggro: 0.0,
                alert_level: AlertLevel::Neutral,
                raid_cooldown: 10.0,
            })
            .collect();
        Self {
            settlements,
            raiders: Vec::new(),
            arrows: Vec::new(),
            next_raider_id: 1,
        }
    }

    /// Advances sensory aggro, raid spawning, raider spherical pathing, and turret defense.
    pub fn step(
        &mut self,
        dt: f32,
        emitters: &[NoiseEmitter],
        factory: &mut FactoryWorld,
        player_pos: DVec3,
        worldgen: &WorldGenerator,
    ) -> NativeTickReport {
        let mut report = NativeTickReport::default();
        let planet = worldgen.config();

        // 1. Update sensory noise & pollution exposure for every settlement.
        for s_idx in 0..self.settlements.len() {
            let s_dir = self.settlements[s_idx].blueprint.center_dir;
            let territory = self.settlements[s_idx].blueprint.territory_radius;

            let mut perceived_noise = 0.0_f32;
            let mut pollution_inflow = 0.0_f32;
            let mut provocation_target: Option<u32> = None;
            let mut max_prov = 0.0_f32;

            for emitter in emitters {
                let dist = great_circle_distance(s_dir, emitter.dir, planet.radius);
                let falloff = (dist as f32 / (territory as f32 * 0.65)).max(0.25);
                let noise_here = emitter.noise_db / (falloff * falloff);
                let poll_here = if dist <= territory * 2.4 {
                    emitter.pollution_rate / falloff
                } else {
                    0.0
                };
                perceived_noise += noise_here;
                pollution_inflow += poll_here;

                let prov = noise_here + poll_here * 12.0;
                if prov > max_prov {
                    max_prov = prov;
                    provocation_target = Some(emitter.building_id);
                }
            }

            let s = &mut self.settlements[s_idx];
            s.noise_level = perceived_noise;
            s.pollution_level =
                (s.pollution_level + pollution_inflow * dt * 0.06 - dt * 0.012).clamp(0.0, 2.0);

            // Aggro builds when noise or pollution crosses sensory tolerance.
            let sensory_stress = ((perceived_noise - 8.0).max(0.0) * 0.012)
                + ((s.pollution_level - 0.12).max(0.0) * 0.08);
            if sensory_stress > 0.0 {
                s.aggro = (s.aggro + sensory_stress * dt).min(1.0);
            } else {
                s.aggro = (s.aggro - dt * 0.015).max(0.0);
            }

            s.alert_level = if s.aggro >= 0.72 {
                AlertLevel::Hostile
            } else if s.aggro >= 0.30 {
                AlertLevel::Agitated
            } else {
                AlertLevel::Neutral
            };

            if s.raid_cooldown > 0.0 {
                s.raid_cooldown = (s.raid_cooldown - dt).max(0.0);
            }

            // Spawn a mixed raiding party (Knife, Spear, Bow) when hostile!
            if s.alert_level == AlertLevel::Hostile
                && s.raid_cooldown <= 0.0
                && self.raiders.len() < 48
            {
                let squad_size = 3 + ((s.aggro * 3.0) as usize);
                s.raid_cooldown = 18.0;
                let center_dir = s.blueprint.center_dir;
                let center_pos = s.blueprint.center_pos;
                let settlement_id = s.blueprint.id;

                for member_i in 0..squad_size {
                    let weapon = match member_i % 3 {
                        0 => NativeWeapon::Knife,
                        1 => NativeWeapon::Spear,
                        _ => NativeWeapon::Bow,
                    };
                    let id = self.next_raider_id;
                    self.next_raider_id += 1;
                    self.raiders.push(RaiderAgent {
                        id,
                        settlement_id,
                        weapon,
                        dir: center_dir,
                        pos: center_pos,
                        hp: if weapon == NativeWeapon::Spear {
                            55.0
                        } else {
                            40.0
                        },
                        max_hp: if weapon == NativeWeapon::Spear {
                            55.0
                        } else {
                            40.0
                        },
                        speed_mps: match weapon {
                            NativeWeapon::Knife => 11.5,
                            NativeWeapon::Spear => 9.5,
                            NativeWeapon::Bow => 8.5,
                        },
                        target_building_id: provocation_target,
                        attack_cooldown: 0.2 * (member_i as f32),
                    });
                }
            }
        }

        // 2. Step Gun Turrets defending against raiders.
        for b in &mut factory.buildings {
            if b.kind != BuildingKind::GunTurret || b.fire_cooldown > 0.0 {
                continue;
            }
            if b.status == crate::factory::MachineStatus::Unpowered
                || b.input_inv.count_of(ItemKind::AmmoMag) == 0
            {
                continue;
            }
            let turret_pos = b.pos;
            if let Some(target_raider) = self
                .raiders
                .iter_mut()
                .filter(|r| r.hp > 0.0 && r.pos.distance(turret_pos) <= 52.0)
                .min_by(|a, b_r| {
                    a.pos
                        .distance_squared(turret_pos)
                        .total_cmp(&b_r.pos.distance_squared(turret_pos))
                })
                && b.input_inv.remove(ItemKind::AmmoMag, 1) > 0
            {
                target_raider.hp -= 18.0;
                b.fire_cooldown = 0.45;
                report.turret_shots.push((turret_pos, target_raider.pos));
            }
        }

        let before_count = self.raiders.len();
        self.raiders.retain(|r| r.hp > 0.0);
        report.raiders_defeated += (before_count - self.raiders.len()) as u32;

        // 3. Step raider spherical pathing and melee/bow attacks.
        for r in &mut self.raiders {
            if r.attack_cooldown > 0.0 {
                r.attack_cooldown = (r.attack_cooldown - dt).max(0.0);
            }

            // Re-acquire noisy/exposed target if current target vanished.
            let target_building_pos = r
                .target_building_id
                .and_then(|bid| factory.get_building(bid).map(|b| (b.id, b.pos)));

            let chosen_building = target_building_pos
                .or_else(|| pick_nearest_target_building(&factory.buildings, r.pos));

            if let Some((bid, b_pos)) = chosen_building {
                r.target_building_id = Some(bid);
                let dist_b = r.pos.distance(b_pos);
                let dist_player = r.pos.distance(player_pos);

                // Attack player if closer and within 22m, otherwise march toward target machine.
                let (goal_pos, attacking_player) = if dist_player < 22.0 && dist_player < dist_b {
                    (player_pos, true)
                } else {
                    (b_pos, false)
                };

                let dist = r.pos.distance(goal_pos);
                if dist > r.weapon.range_m() * 0.9 {
                    let step_dir = (goal_pos - r.pos).normalize_or_zero();
                    let next_pos = r.pos + step_dir * (r.speed_mps * f64::from(dt));
                    let next_unit = next_pos.normalize_or_zero();
                    r.dir = next_unit;
                    r.pos = worldgen.surface_or_sea_position(next_unit);
                } else if r.attack_cooldown <= 0.0 {
                    r.attack_cooldown = r.weapon.cooldown_s();
                    if r.weapon == NativeWeapon::Bow {
                        let vel = (goal_pos - r.pos).normalize_or_zero() * 38.0;
                        self.arrows.push(ArrowProjectile {
                            pos: r.pos + r.dir * 1.4,
                            vel,
                            target_building_id: if attacking_player { None } else { Some(bid) },
                            damage: r.weapon.damage(),
                            ttl_s: 1.5,
                        });
                    } else if attacking_player {
                        report.player_damage_taken += r.weapon.damage();
                    } else if let Some(b) = factory.get_building_mut(bid) {
                        b.hp -= r.weapon.damage();
                    }
                }
            }
        }

        // 4. Advance bow arrow projectiles.
        let mut remaining_arrows = Vec::with_capacity(self.arrows.len());
        for mut arrow in self.arrows.drain(..) {
            arrow.ttl_s -= dt;
            arrow.pos += arrow.vel * f64::from(dt);
            if arrow.ttl_s <= 0.0 {
                continue;
            }
            if let Some(bid) = arrow.target_building_id {
                if let Some(b) = factory.get_building_mut(bid) {
                    if arrow.pos.distance(b.pos) <= 3.5 {
                        b.hp -= arrow.damage;
                        continue;
                    }
                } else {
                    continue;
                }
            } else if arrow.pos.distance(player_pos) <= 2.2 {
                report.player_damage_taken += arrow.damage;
                continue;
            }
            remaining_arrows.push(arrow);
        }
        self.arrows = remaining_arrows;

        // 5. Remove any destroyed factory structures.
        let dead_ids: Vec<u32> = factory
            .buildings
            .iter()
            .filter(|b| b.hp <= 0.0)
            .map(|b| b.id)
            .collect();
        for dead_id in dead_ids {
            let _ = factory.remove_building(dead_id);
            report.destroyed_buildings.push(dead_id);
        }

        report
    }

    /// Applies direct player weapon damage to the closest raider within `range_m` of `hit_origin`.
    pub fn damage_nearest_raider(&mut self, hit_origin: DVec3, range_m: f64, damage: f32) -> bool {
        if let Some(raider) = self
            .raiders
            .iter_mut()
            .filter(|r| r.hp > 0.0 && r.pos.distance(hit_origin) <= range_m)
            .min_by(|a, b| {
                a.pos
                    .distance_squared(hit_origin)
                    .total_cmp(&b.pos.distance_squared(hit_origin))
            })
        {
            raider.hp -= damage;
            self.raiders.retain(|r| r.hp > 0.0);
            true
        } else {
            false
        }
    }
}

fn pick_nearest_target_building(
    buildings: &[BuildingState],
    from_pos: DVec3,
) -> Option<(u32, DVec3)> {
    buildings
        .iter()
        .filter(|b| b.kind != BuildingKind::Foundation)
        .min_by(|a, b| {
            let score_a = a.pos.distance(from_pos) - f64::from(a.kind.base_noise()) * 2.0;
            let score_b = b.pos.distance(from_pos) - f64::from(b.kind.base_noise()) * 2.0;
            score_a.total_cmp(&score_b)
        })
        .map(|b| (b.id, b.pos))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::math::{PlanetConfig, surface_basis};
    use crate::worldgen::ResourceKind;

    #[test]
    fn high_noise_and_pollution_triggers_raid_and_turret_defends() {
        let cfg = PlanetConfig::default();
        let worldgen = WorldGenerator::new(cfg);
        let spawn = worldgen.find_safe_spawn_dir();

        let (east, _, _) = surface_basis(spawn);
        let village_dir = (spawn + east * (80.0 / cfg.radius)).normalize();
        let village_pos = worldgen.surface_or_sea_position(village_dir);

        let bp = SettlementBlueprint {
            id: 1,
            center_dir: village_dir,
            center_pos: village_pos,
            territory_radius: 170.0,
            campfire_pos: village_pos,
            house_positions: vec![village_pos],
            population: 8,
        };
        let mut natives = NativeWorld::from_blueprints(vec![bp]);
        natives.settlements[0].raid_cooldown = 0.0;

        let mut factory = FactoryWorld::new();
        let mut deltas = std::collections::HashMap::new();
        let miner_dir = spawn;
        let veins = worldgen.guarantee_starter_veins(miner_dir);
        let iron_vein = veins
            .iter()
            .find(|v| v.kind == ResourceKind::IronOre)
            .unwrap();
        factory.register_veins(&veins);

        let miner_id = factory
            .place_building(
                BuildingKind::Miner,
                iron_vein.dir,
                0.0,
                crate::placement::SnapConfig::default(),
                &worldgen,
                &mut deltas,
            )
            .unwrap();

        // Place concrete foundation pad first so turret placement works reliably even near river edges.
        let turret_dir = (iron_vein.dir + east * (6.0 / cfg.radius)).normalize();
        let _ = factory
            .place_building(
                BuildingKind::Foundation,
                turret_dir,
                0.0,
                crate::placement::SnapConfig {
                    enabled: false,
                    ..Default::default()
                },
                &worldgen,
                &mut deltas,
            )
            .unwrap();
        let turret_id = factory
            .place_building(
                BuildingKind::GunTurret,
                turret_dir,
                0.0,
                crate::placement::SnapConfig {
                    enabled: false,
                    ..Default::default()
                },
                &worldgen,
                &mut deltas,
            )
            .unwrap();
        factory
            .get_building_mut(turret_id)
            .unwrap()
            .input_inv
            .insert(ItemKind::AmmoMag, 50);

        let emitters = [NoiseEmitter {
            building_id: miner_id,
            dir: iron_vein.dir,
            pos: iron_vein.world_pos,
            noise_db: 45.0,
            pollution_rate: 4.0,
        }];

        let mut total_turret_shots = 0usize;
        let mut saw_raid = false;
        for _ in 0..80 {
            let report = natives.step(0.2, &emitters, &mut factory, DVec3::ZERO, &worldgen);
            if !natives.raiders.is_empty() {
                saw_raid = true;
            }
            total_turret_shots += report.turret_shots.len();
        }

        assert!(
            saw_raid,
            "expected noisy factory near settlement to provoke a raid"
        );
        assert!(
            total_turret_shots > 0,
            "expected loaded turret to fire on raiders"
        );
    }
}
