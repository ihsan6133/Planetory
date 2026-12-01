//! Free-form surface-normal building placement, smart local alignment snapping,
//! concrete foundation pads, and geodesic surface splines for belts and rails.

use glam::DVec3;
use rkyv::{Archive, Deserialize, Serialize};

use crate::error::SimError;
use crate::items::ItemKind;
use crate::math::{geodesic_slerp, great_circle_distance, surface_basis, surface_orientation};
use crate::worldgen::{ResourceKind, ResourceVein, WorldGenerator};

/// Categories of buildable structures aligned to the spherical gravity normal.
#[derive(
    Archive, Serialize, Deserialize, Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord,
)]
#[repr(u16)]
pub enum BuildingKind {
    Foundation = 1,
    Miner = 2,
    Smelter = 3,
    Assembler = 4,
    CoalGenerator = 5,
    SolarPanel = 6,
    PowerPole = 7,
    StorageContainer = 8,
    Pumpjack = 9,
    TrainStation = 10,
    PortDock = 11,
    GunTurret = 12,
    RocketSilo = 13,
    RadarTower = 14,
}

impl BuildingKind {
    /// Converts a placeable `ItemKind` into its `BuildingKind`, if placeable as a structure.
    #[must_use]
    pub const fn from_item(item: ItemKind) -> Option<Self> {
        match item {
            ItemKind::Foundation => Some(Self::Foundation),
            ItemKind::Miner => Some(Self::Miner),
            ItemKind::Smelter => Some(Self::Smelter),
            ItemKind::Assembler => Some(Self::Assembler),
            ItemKind::CoalGenerator => Some(Self::CoalGenerator),
            ItemKind::SolarPanel => Some(Self::SolarPanel),
            ItemKind::PowerPole => Some(Self::PowerPole),
            ItemKind::StorageContainer => Some(Self::StorageContainer),
            ItemKind::Pumpjack => Some(Self::Pumpjack),
            ItemKind::TrainStation => Some(Self::TrainStation),
            ItemKind::PortDock => Some(Self::PortDock),
            ItemKind::GunTurret => Some(Self::GunTurret),
            ItemKind::RocketSilo => Some(Self::RocketSilo),
            ItemKind::RadarTower => Some(Self::RadarTower),
            _ => None,
        }
    }

    /// Corresponding inventory item returned when dismantling or consumed when placing.
    #[must_use]
    pub const fn as_item(self) -> ItemKind {
        match self {
            Self::Foundation => ItemKind::Foundation,
            Self::Miner => ItemKind::Miner,
            Self::Smelter => ItemKind::Smelter,
            Self::Assembler => ItemKind::Assembler,
            Self::CoalGenerator => ItemKind::CoalGenerator,
            Self::SolarPanel => ItemKind::SolarPanel,
            Self::PowerPole => ItemKind::PowerPole,
            Self::StorageContainer => ItemKind::StorageContainer,
            Self::Pumpjack => ItemKind::Pumpjack,
            Self::TrainStation => ItemKind::TrainStation,
            Self::PortDock => ItemKind::PortDock,
            Self::GunTurret => ItemKind::GunTurret,
            Self::RocketSilo => ItemKind::RocketSilo,
            Self::RadarTower => ItemKind::RadarTower,
        }
    }

    /// Footprint collision radius in meters along the surface.
    #[must_use]
    pub const fn footprint_radius(self) -> f64 {
        match self {
            Self::Foundation => 5.5,
            Self::RocketSilo => 9.5,
            Self::PortDock => 7.0,
            Self::TrainStation => 6.0,
            Self::CoalGenerator | Self::Assembler | Self::Pumpjack => 3.5,
            Self::Smelter | Self::Miner | Self::SolarPanel => 2.8,
            Self::StorageContainer | Self::GunTurret | Self::RadarTower => 2.2,
            Self::PowerPole => 1.0,
        }
    }

    /// Power supply (+) or demand (-) in MW when active.
    #[must_use]
    pub const fn power_mw(self) -> f32 {
        match self {
            Self::CoalGenerator => 24.0,
            Self::SolarPanel => 8.0,
            Self::Miner => -2.2,
            Self::Smelter => -2.8,
            Self::Assembler => -3.2,
            Self::Pumpjack => -2.5,
            Self::RadarTower => -1.5,
            Self::GunTurret => -0.8,
            Self::RocketSilo => -6.0,
            Self::TrainStation | Self::PortDock => -1.0,
            Self::Foundation | Self::PowerPole | Self::StorageContainer => 0.0,
        }
    }

    /// Base mechanical noise emission (decibel-equivalent units) when operating.
    #[must_use]
    pub const fn base_noise(self) -> f32 {
        match self {
            Self::Miner => 28.0,
            Self::Pumpjack => 24.0,
            Self::CoalGenerator => 22.0,
            Self::Assembler => 16.0,
            Self::Smelter => 14.0,
            Self::TrainStation => 18.0,
            Self::RocketSilo => 35.0,
            Self::GunTurret => 12.0,
            _ => 0.0,
        }
    }

    /// Base pollution emission units/sec when running.
    #[must_use]
    pub const fn base_pollution(self) -> f32 {
        match self {
            Self::CoalGenerator => 1.8,
            Self::Smelter => 1.2,
            Self::Pumpjack => 0.9,
            Self::Miner => 0.45,
            Self::Assembler => 0.35,
            Self::RocketSilo => 1.5,
            _ => 0.0,
        }
    }
}

/// Optional smart-snapping guide settings for tidy alignment without a global planetary grid.
#[derive(Clone, Copy, Debug)]
pub struct SnapConfig {
    pub enabled: bool,
    /// Maximum distance from a neighboring building to snap local alignment.
    pub snap_range_m: f64,
    /// Desired center-to-center spacing when aligning side-by-side.
    pub grid_step_m: f64,
}

impl Default for SnapConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            snap_range_m: 18.0,
            grid_step_m: 8.0,
        }
    }
}

/// Reference anchor from a nearby building used for alignment guides.
#[derive(Clone, Copy, Debug)]
pub struct PlacementAnchor {
    pub id: u32,
    pub kind: BuildingKind,
    pub dir: DVec3,
    pub yaw: f32,
}

/// Visual smart-snapping guide segment shown in placement ghost preview.
#[derive(Clone, Copy, Debug)]
pub struct SnapGuide {
    pub anchor_id: u32,
    pub from_pos: DVec3,
    pub to_pos: DVec3,
    pub snapped_yaw: f32,
}

/// Validated free-form placement result ready to spawn into the factory world.
#[derive(Clone, Debug)]
pub struct ValidatedPlacement {
    pub kind: BuildingKind,
    pub dir: DVec3,
    pub world_pos: DVec3,
    pub yaw: f32,
    pub linked_vein_id: Option<u32>,
    pub snap_guide: Option<SnapGuide>,
}

/// Validates and computes surface-normal aligned placement for `kind` at `raw_dir`.
pub fn validate_freeform_placement(
    kind: BuildingKind,
    raw_dir: DVec3,
    preferred_yaw: f32,
    snap: SnapConfig,
    existing: &[PlacementAnchor],
    veins: &[ResourceVein],
    worldgen: &WorldGenerator,
) -> Result<ValidatedPlacement, SimError> {
    let mut dir = raw_dir.normalize_or_zero();
    if dir.length_squared() < 0.5 {
        return Err(SimError::InvalidPlacement(
            "invalid surface direction".into(),
        ));
    }
    let mut yaw = preferred_yaw;
    let mut snap_guide = None;

    let planet = worldgen.config();

    // Optional local smart snapping to nearest existing building's tangent frame.
    if snap.enabled
        && let Some(anchor) = existing
            .iter()
            .filter(|a| a.kind != BuildingKind::Foundation || kind == BuildingKind::Foundation)
            .min_by(|a, b| {
                let da = great_circle_distance(dir, a.dir, planet.radius);
                let db = great_circle_distance(dir, b.dir, planet.radius);
                da.total_cmp(&db)
            })
    {
        let dist = great_circle_distance(dir, anchor.dir, planet.radius);
        if dist > 0.5 && dist <= snap.snap_range_m {
            let rot = surface_orientation(anchor.dir, f64::from(anchor.yaw));
            let local_right = rot * DVec3::X;
            let local_fwd = rot * -DVec3::Z;
            let delta = (dir - anchor.dir) * planet.radius;
            let rx = delta.dot(local_right);
            let rz = delta.dot(local_fwd);

            let step =
                if kind == BuildingKind::Foundation && anchor.kind == BuildingKind::Foundation {
                    10.0
                } else {
                    snap.grid_step_m
                };
            let snapped_rx = (rx / step).round() * step;
            let snapped_rz = (rz / step).round() * step;
            if snapped_rx.abs() > 1.0 || snapped_rz.abs() > 1.0 {
                let tangent = local_right * snapped_rx + local_fwd * snapped_rz;
                dir = (anchor.dir + tangent / planet.radius).normalize();
                yaw = anchor.yaw;
                let a_pos = worldgen.surface_or_sea_position(anchor.dir);
                let b_pos = worldgen.surface_or_sea_position(dir);
                snap_guide = Some(SnapGuide {
                    anchor_id: anchor.id,
                    from_pos: a_pos,
                    to_pos: b_pos,
                    snapped_yaw: yaw,
                });
            }
        }
    }

    let sample = worldgen.sample_terrain(dir);
    let has_foundation_under = existing.iter().any(|a| {
        a.kind == BuildingKind::Foundation
            && great_circle_distance(dir, a.dir, planet.radius) <= a.kind.footprint_radius()
    });

    // Terrain constraints per building role.
    match kind {
        BuildingKind::PortDock => {
            if sample.elevation < -4.0 || sample.elevation > 4.5 {
                return Err(SimError::InvalidPlacement(
                    "Harbor Port must be placed along a coastal shoreline".into(),
                ));
            }
            // Check nearby water access within 30m.
            let (east, north, _) = surface_basis(dir);
            let probe_step = 20.0 / planet.radius;
            let near_water = [east, -east, north, -north].into_iter().any(|d| {
                worldgen
                    .sample_terrain((dir + d * probe_step).normalize())
                    .elevation
                    < 0.0
            });
            if !near_water {
                return Err(SimError::InvalidPlacement(
                    "Harbor Port requires navigable ocean/river water nearby".into(),
                ));
            }
        }
        BuildingKind::Foundation => {
            if sample.elevation < -3.5 {
                return Err(SimError::InvalidPlacement(
                    "Foundation cannot be placed in deep ocean".into(),
                ));
            }
        }
        _ => {
            if sample.elevation < planet.sea_level - 0.15 && !has_foundation_under {
                return Err(SimError::InvalidPlacement(
                    "Cannot build underwater without Concrete Foundation".into(),
                ));
            }
        }
    }

    // Overlap check against existing non-foundation buildings (foundations allow building on top!).
    if kind != BuildingKind::Foundation {
        let r_self = kind.footprint_radius();
        for other in existing {
            if other.kind == BuildingKind::Foundation {
                continue;
            }
            let min_dist = (r_self + other.kind.footprint_radius()) * 0.78;
            if great_circle_distance(dir, other.dir, planet.radius) < min_dist {
                return Err(SimError::InvalidPlacement(
                    "Too close to an existing structure".into(),
                ));
            }
        }
    }

    // Miner / Pumpjack vein binding.
    let mut linked_vein_id = None;
    if kind == BuildingKind::Miner {
        let nearest = veins
            .iter()
            .filter(|v| v.kind != ResourceKind::CrudeOil)
            .min_by(|a, b| {
                let da = great_circle_distance(dir, a.dir, planet.radius);
                let db = great_circle_distance(dir, b.dir, planet.radius);
                da.total_cmp(&db)
            });
        let Some(vein) = nearest else {
            return Err(SimError::InvalidPlacement("No mineral vein found".into()));
        };
        if great_circle_distance(dir, vein.dir, planet.radius) > f64::from(vein.radius) + 4.5 {
            return Err(SimError::InvalidPlacement(
                "Mining Drill must be placed on an ore/coal/stone vein".into(),
            ));
        }
        linked_vein_id = Some(vein.id);
    } else if kind == BuildingKind::Pumpjack {
        let nearest = veins
            .iter()
            .filter(|v| v.kind == ResourceKind::CrudeOil)
            .min_by(|a, b| {
                let da = great_circle_distance(dir, a.dir, planet.radius);
                let db = great_circle_distance(dir, b.dir, planet.radius);
                da.total_cmp(&db)
            });
        let Some(vein) = nearest else {
            return Err(SimError::InvalidPlacement("No crude oil seep found".into()));
        };
        if great_circle_distance(dir, vein.dir, planet.radius) > f64::from(vein.radius) + 6.0 {
            return Err(SimError::InvalidPlacement(
                "Oil Pumpjack must be placed over a Crude Oil seep".into(),
            ));
        }
        linked_vein_id = Some(vein.id);
    }

    let elev = if kind == BuildingKind::Foundation {
        sample.elevation.max(planet.sea_level + 0.25)
    } else if has_foundation_under {
        sample.elevation.max(planet.sea_level + 0.35)
    } else {
        sample.elevation
    };

    Ok(ValidatedPlacement {
        kind,
        dir,
        world_pos: dir * (planet.radius + elev),
        yaw,
        linked_vein_id,
        snap_guide,
    })
}

/// Generates surface-conforming geodesic spline control samples between `start_dir` and `end_dir`.
///
/// Used for free-form conveyor belts and curved continental train tracks.
#[must_use]
pub fn build_geodesic_spline(
    start_dir: DVec3,
    end_dir: DVec3,
    start_tangent_hint: Option<DVec3>,
    height_offset: f64,
    worldgen: &WorldGenerator,
) -> (Vec<DVec3>, f64) {
    let planet = worldgen.config();
    let arc_dist = great_circle_distance(start_dir, end_dir, planet.radius).max(0.1);
    let step_count = ((arc_dist / 2.2).ceil() as usize).clamp(4, 48);

    // Compute smooth quadratic/cubic Bezier midpoint bend on unit sphere when tangent hint exists.
    let mid_dir = if let Some(hint) = start_tangent_hint {
        let (_, _, up_s) = surface_basis(start_dir);
        let proj = (hint - up_s * hint.dot(up_s)).normalize_or_zero();
        let ctrl = (start_dir + proj * (arc_dist * 0.35 / planet.radius)).normalize();
        geodesic_slerp(ctrl, end_dir, 0.5)
    } else {
        geodesic_slerp(start_dir, end_dir, 0.5)
    };

    let mut points = Vec::with_capacity(step_count + 1);
    let mut total_len = 0.0;

    for i in 0..=step_count {
        let t = i as f64 / step_count as f64;
        let p0 = geodesic_slerp(start_dir, mid_dir, t);
        let p1 = geodesic_slerp(mid_dir, end_dir, t);
        let dir = geodesic_slerp(p0, p1, t);
        let elev = worldgen
            .sample_terrain(dir)
            .elevation
            .max(planet.sea_level + 0.15);
        let world_p = dir * (planet.radius + elev + height_offset);
        if let Some(prev) = points.last() {
            total_len += world_p.distance(*prev);
        }
        points.push(world_p);
    }

    (points, total_len.max(0.1))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::math::PlanetConfig;

    #[test]
    fn freeform_placement_snaps_alignment_and_validates_miner_vein() {
        let worldgen = WorldGenerator::new(PlanetConfig::default());
        let spawn = worldgen.find_safe_spawn_dir();
        let veins = worldgen.guarantee_starter_veins(spawn);

        let iron_vein = veins
            .iter()
            .find(|v| v.kind == ResourceKind::IronOre)
            .unwrap();

        // Placing miner directly on iron vein succeeds and links vein id.
        let placed_miner = validate_freeform_placement(
            BuildingKind::Miner,
            iron_vein.dir,
            0.4,
            SnapConfig::default(),
            &[],
            &veins,
            &worldgen,
        )
        .unwrap();
        assert_eq!(placed_miner.linked_vein_id, Some(iron_vein.id));

        // Placing miner far away from any vein fails cleanly.
        let far_err = validate_freeform_placement(
            BuildingKind::Miner,
            -spawn,
            0.0,
            SnapConfig::default(),
            &[],
            &veins,
            &worldgen,
        );
        assert!(matches!(far_err, Err(SimError::InvalidPlacement(_))));

        // Placing a smelter near spawn with snapping aligns yaw to existing smelter.
        let first = validate_freeform_placement(
            BuildingKind::Smelter,
            spawn,
            1.1,
            SnapConfig::default(),
            &[],
            &veins,
            &worldgen,
        )
        .unwrap();
        let anchors = [PlacementAnchor {
            id: 1,
            kind: BuildingKind::Smelter,
            dir: first.dir,
            yaw: first.yaw,
        }];
        let (east, _, _) = surface_basis(first.dir);
        let offset_dir = (first.dir + east * (7.5 / worldgen.config().radius)).normalize();
        let second = validate_freeform_placement(
            BuildingKind::Smelter,
            offset_dir,
            0.0,
            SnapConfig::default(),
            &anchors,
            &veins,
            &worldgen,
        )
        .unwrap();
        assert!(second.snap_guide.is_some());
        assert!((second.yaw - first.yaw).abs() < 1e-4);
    }

    #[test]
    fn geodesic_spline_conforms_to_planetary_surface() {
        let worldgen = WorldGenerator::new(PlanetConfig::default());
        let a = worldgen.find_safe_spawn_dir();
        let (east, north, _) = surface_basis(a);
        let b = (a + (east * 28.0 + north * 14.0) / worldgen.config().radius).normalize();
        let (pts, len) = build_geodesic_spline(a, b, Some(east), 0.4, &worldgen);
        assert!(pts.len() >= 5);
        assert!(len >= 28.0);
        for p in &pts {
            assert!(p.length() >= worldgen.config().radius);
        }
    }
}
