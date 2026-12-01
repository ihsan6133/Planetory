//! Deterministic 3D spherical world generation: continents, oceans, winding rivers, biomes,
//! forests, mineral veins, and native humanoid settlements.

use std::collections::HashSet;

use glam::DVec3;
use noise::{Fbm, MultiFractal, NoiseFn, Simplex};
use rkyv::{Archive, Deserialize, Serialize};

use crate::math::{ChunkId, PlanetConfig, great_circle_distance, surface_basis};

/// Spherical surface biome classification.
#[derive(Archive, Serialize, Deserialize, Clone, Copy, Debug, PartialEq, Eq)]
pub enum Biome {
    Ocean,
    CoastBeach,
    TemperateGrassland,
    DenseForest,
    HighlandHills,
    AlpineRock,
}

/// Extractable mineral/fluid deposit type.
#[derive(Archive, Serialize, Deserialize, Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ResourceKind {
    IronOre,
    CopperOre,
    Coal,
    Stone,
    CrudeOil,
}

/// Result of deterministic terrain evaluation at a unit-sphere direction.
#[derive(Clone, Copy, Debug)]
pub struct TerrainSample {
    /// Elevation in meters relative to sea level (`< 0.0` is underwater).
    pub elevation: f64,
    /// Normalized moisture in `[0.0, 1.0]`.
    pub moisture: f64,
    /// Normalized temperature in `[0.0, 1.0]`.
    pub temperature: f64,
    /// Normalized river channel mask in `[0.0, 1.0]` (`> 0.5` indicates carved riverbed).
    pub river_factor: f64,
    /// Resulting surface biome.
    pub biome: Biome,
}

/// Normalized triplanar terrain blend weights (`grass + rock + shore + dirt == 1.0`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TerrainSurfaceWeights {
    pub grass: f32,
    pub rock: f32,
    pub shore: f32,
    pub dirt: f32,
}

/// Computes normalized surface material weights from elevation, slope cosine (`dot(normal, radial_up)`),
/// moisture, and macro soil variation noise (`0.0..=1.0`).
#[must_use]
pub fn compute_terrain_surface_weights(
    elevation: f64,
    slope_cos: f64,
    moisture: f64,
    soil_noise: f64,
    sea_level: f64,
) -> TerrainSurfaceWeights {
    let slope_deg = slope_cos.clamp(-1.0, 1.0).acos().to_degrees();

    // Stratified cliff rock dominates steep slopes (> 32 deg) and high alpine ridges.
    let slope_rock = smoothstep(26.0, 36.0, slope_deg) as f32;
    let alt_rock = smoothstep(46.0, 64.0, elevation) as f32;
    let rock_mask = slope_rock.max(alt_rock).clamp(0.0, 1.0);

    // Sandy/wet shoreline near sea level, allowing steep sea cliffs to expose rock.
    let shore_band = (1.0 - smoothstep(sea_level + 0.5, sea_level + 4.5, elevation)) as f32;
    let shore = (shore_band * (1.0 - rock_mask * 0.85)).clamp(0.0, 1.0);
    let rock = (rock_mask * (1.0 - shore * 0.15)).clamp(0.0, 1.0);

    let land_rem = (1.0 - rock - shore).max(0.0);
    let dryness = (1.0 - moisture.clamp(0.0, 1.0)) as f32;
    let patch = smoothstep(0.38, 0.78, soil_noise.clamp(0.0, 1.0)) as f32;
    let dirt_fraction = (patch * 0.55 + dryness * 0.25).clamp(0.0, 0.85);
    let dirt = land_rem * dirt_fraction;
    let grass = (land_rem - dirt).max(0.0);

    let sum = (grass + rock + shore + dirt).max(1e-6);
    TerrainSurfaceWeights {
        grass: grass / sum,
        rock: rock / sum,
        shore: shore / sum,
        dirt: dirt / sum,
    }
}

fn smoothstep(edge0: f64, edge1: f64, x: f64) -> f64 {
    let t = ((x - edge0) / (edge1 - edge0).max(1e-9)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Procedurally generated tree instance within a chunk.
#[derive(Clone, Copy, Debug)]
pub struct TreeInstance {
    pub index: u16,
    pub dir: DVec3,
    pub world_pos: DVec3,
    pub height: f32,
    pub canopy_radius: f32,
}

/// Procedurally generated mineral vein within a chunk.
#[derive(Clone, Copy, Debug)]
pub struct ResourceVein {
    pub id: u32,
    pub kind: ResourceKind,
    pub dir: DVec3,
    pub world_pos: DVec3,
    pub radius: f32,
    pub max_amount: u32,
}

/// Procedurally placed native humanoid village blueprint.
#[derive(Clone, Debug)]
pub struct SettlementBlueprint {
    pub id: u32,
    pub center_dir: DVec3,
    pub center_pos: DVec3,
    pub territory_radius: f64,
    pub campfire_pos: DVec3,
    pub house_positions: Vec<DVec3>,
    pub population: u16,
}

/// Complete deterministic contents generated for a single cube-sphere chunk.
#[derive(Clone, Debug)]
pub struct GeneratedChunk {
    pub chunk_id: ChunkId,
    pub trees: Vec<TreeInstance>,
    pub veins: Vec<ResourceVein>,
    pub settlement: Option<SettlementBlueprint>,
}

/// Deterministic spherical terrain, resource, forest, and settlement generator.
pub struct WorldGenerator {
    config: PlanetConfig,
    continent_noise: Fbm<Simplex>,
    detail_noise: Fbm<Simplex>,
    river_warp_noise: Fbm<Simplex>,
    river_ridge_noise: Fbm<Simplex>,
    moisture_noise: Fbm<Simplex>,
}

impl WorldGenerator {
    /// Builds a deterministic generator from `PlanetConfig`.
    #[must_use]
    pub fn new(config: PlanetConfig) -> Self {
        let base_seed = (config.seed & 0xFFFF_FFFF) as u32;
        let continent_noise = Fbm::<Simplex>::new(base_seed)
            .set_octaves(4)
            .set_frequency(1.55)
            .set_lacunarity(2.1)
            .set_persistence(0.5);
        let detail_noise = Fbm::<Simplex>::new(base_seed.wrapping_add(101))
            .set_octaves(4)
            .set_frequency(5.2)
            .set_lacunarity(2.0)
            .set_persistence(0.45);
        let river_warp_noise = Fbm::<Simplex>::new(base_seed.wrapping_add(211))
            .set_octaves(3)
            .set_frequency(2.8);
        let river_ridge_noise = Fbm::<Simplex>::new(base_seed.wrapping_add(307))
            .set_octaves(3)
            .set_frequency(2.2);
        let moisture_noise = Fbm::<Simplex>::new(base_seed.wrapping_add(409))
            .set_octaves(3)
            .set_frequency(2.4);

        Self {
            config,
            continent_noise,
            detail_noise,
            river_warp_noise,
            river_ridge_noise,
            moisture_noise,
        }
    }

    /// Returns the planetary configuration used by this generator.
    #[must_use]
    pub const fn config(&self) -> &PlanetConfig {
        &self.config
    }

    /// Evaluates deterministic spherical terrain, winding rivers, and biome at unit direction `dir`.
    #[must_use]
    pub fn sample_terrain(&self, dir: DVec3) -> TerrainSample {
        let d = dir.normalize_or_zero();
        let p = [d.x, d.y, d.z];

        let continent = self.continent_noise.get(p);
        let hills = self.detail_noise.get(p);

        // Base continental elevation: positive for continents, negative for ocean basins.
        let mut elevation = continent * 62.0 + hills * 24.0 + 4.0;
        if continent > 0.15 {
            elevation += (continent - 0.15) * 48.0;
        } else if continent < -0.1 {
            elevation -= (-0.1 - continent) * 35.0;
        }
        elevation = elevation.clamp(
            -self.config.max_terrain_height,
            self.config.max_terrain_height,
        );

        // Domain-warped ridge zero-crossing carves winding rivers through mid-elevation landmasses.
        let warp = [
            d.x + self.river_warp_noise.get([d.x + 3.1, d.y, d.z]) * 0.18,
            d.y + self.river_warp_noise.get([d.x, d.y + 5.7, d.z]) * 0.18,
            d.z + self.river_warp_noise.get([d.x, d.y, d.z + 7.3]) * 0.18,
        ];
        let ridge = self.river_ridge_noise.get(warp).abs();
        let river_band = (1.0 - (ridge / 0.045).min(1.0)).clamp(0.0, 1.0);
        let river_mask = if elevation > 0.5 && elevation < 42.0 {
            river_band
        } else {
            0.0
        };
        if river_mask > 0.05 {
            let target_bed = -2.2;
            let blend = (river_mask * 1.15).clamp(0.0, 1.0);
            elevation = elevation * (1.0 - blend) + target_bed * blend;
        }

        let moisture_raw = self.moisture_noise.get(p) * 0.5 + 0.5 + river_mask * 0.28;
        let moisture = moisture_raw.clamp(0.0, 1.0);
        let latitude_cool = d.y.abs() * 0.45;
        let alt_cool = (elevation.max(0.0) / self.config.max_terrain_height) * 0.55;
        let temperature = (0.85 - latitude_cool - alt_cool).clamp(0.0, 1.0);

        let biome = if elevation < self.config.sea_level {
            Biome::Ocean
        } else if elevation < self.config.sea_level + 2.4 {
            Biome::CoastBeach
        } else if elevation > 56.0 {
            Biome::AlpineRock
        } else if elevation > 32.0 {
            Biome::HighlandHills
        } else if moisture > 0.50 {
            Biome::DenseForest
        } else {
            Biome::TemperateGrassland
        };

        TerrainSample {
            elevation,
            moisture,
            temperature,
            river_factor: river_mask,
            biome,
        }
    }

    /// Returns the exact deterministic planetary surface radius (`planet.radius + elevation`) at `unit_dir`.
    /// Both terrain mesh vertices and player grounding use this identical function.
    #[must_use]
    pub fn sample_terrain_radius(&self, unit_dir: DVec3) -> f64 {
        let sample = self.sample_terrain(unit_dir);
        self.config.radius + sample.elevation
    }

    /// Returns 3D planetary position (`DVec3`) on the solid ground surface at `dir`.
    #[must_use]
    pub fn ground_position(&self, dir: DVec3) -> DVec3 {
        let d = dir.normalize_or_zero();
        d * self.sample_terrain_radius(d)
    }

    /// Computes a smooth outward terrain surface normal at `dir` via central spherical differences
    /// over `sample_terrain`, eliminating chunk-boundary seams and faceted shading.
    #[must_use]
    pub fn sample_terrain_normal(&self, dir: DVec3) -> DVec3 {
        let d = dir.normalize_or_zero();
        let (east, north, _) = surface_basis(d);
        let eps = 2.5e-4;
        let p_ep = self.ground_position((d + east * eps).normalize());
        let p_em = self.ground_position((d - east * eps).normalize());
        let p_np = self.ground_position((d + north * eps).normalize());
        let p_nm = self.ground_position((d - north * eps).normalize());
        let te = p_ep - p_em;
        let tn = p_np - p_nm;
        let n = te.cross(tn).normalize_or_zero();
        if n.length_squared() < 1e-10 {
            d
        } else if n.dot(d) < 0.0 {
            -n
        } else {
            n
        }
    }

    /// Returns 3D planetary position clamping underwater points up to sea level (walkable/water surface).
    #[must_use]
    pub fn surface_or_sea_position(&self, dir: DVec3) -> DVec3 {
        let sample = self.sample_terrain(dir);
        let h = sample.elevation.max(self.config.sea_level);
        dir.normalize_or_zero() * (self.config.radius + h)
    }

    /// Deterministically finds a safe starting landing site on gentle dry grassland near starter ores.
    #[must_use]
    pub fn find_safe_spawn_dir(&self) -> DVec3 {
        let mut best_dir = DVec3::X;
        let mut best_score = f64::NEG_INFINITY;

        // Sample Fibonacci sphere points in equatorial/temperate band.
        let count = 256usize;
        let golden_angle = std::f64::consts::PI * (3.0 - 5.0_f64.sqrt());
        for i in 0..count {
            let y = ((i as f64 / count as f64) - 0.5) * 0.8;
            let r = (1.0 - y * y).sqrt();
            let theta = golden_angle * i as f64;
            let dir = DVec3::new(theta.cos() * r, y, theta.sin() * r).normalize();
            let s = self.sample_terrain(dir);
            if s.elevation > 4.0 && s.elevation < 24.0 && s.river_factor < 0.1 {
                let (east, north, _) = surface_basis(dir);
                let step = 12.0 / self.config.radius;
                let s_e = self
                    .sample_terrain((dir + east * step).normalize())
                    .elevation;
                let s_n = self
                    .sample_terrain((dir + north * step).normalize())
                    .elevation;
                let slope = (s_e - s.elevation).abs() + (s_n - s.elevation).abs();
                let mut score = 20.0 - slope * 2.5;
                if matches!(s.biome, Biome::TemperateGrassland | Biome::DenseForest) {
                    score += 10.0;
                }
                if score > best_score {
                    best_score = score;
                    best_dir = dir;
                }
            }
        }
        best_dir
    }

    /// Generates all procedural trees, resource veins, and any native settlement in `chunk_id`.
    #[must_use]
    pub fn generate_chunk(&self, chunk_id: ChunkId) -> GeneratedChunk {
        let mut rng = ChunkRng::from_chunk(self.config.seed, chunk_id);
        let mut trees = Vec::new();
        let mut veins = Vec::new();

        // 1. Procedural forests based on biome & moisture.
        let tree_candidates = 18u16;
        for idx in 0..tree_candidates {
            let u = rng.next_f64();
            let v = rng.next_f64();
            let dir = chunk_id.uv_to_dir(u, v, self.config.chunks_per_face);
            let sample = self.sample_terrain(dir);
            let density = match sample.biome {
                Biome::DenseForest => 0.82,
                Biome::TemperateGrassland => 0.24,
                Biome::HighlandHills => 0.14,
                _ => 0.0,
            };
            if rng.next_f64() < density && sample.river_factor < 0.25 {
                let h = 4.2 + (rng.next_f64() as f32) * 5.0;
                let r = 1.4 + (rng.next_f64() as f32) * 1.3;
                trees.push(TreeInstance {
                    index: idx,
                    dir,
                    world_pos: dir * (self.config.radius + sample.elevation),
                    height: h,
                    canopy_radius: r,
                });
            }
        }

        // 2. Deterministic mineral veins (guarantee starter chunks near spawn have usable veins).
        let base_chunk_id_num = ((u32::from(chunk_id.face) * 1024)
            + (u32::from(chunk_id.iy) * u32::from(self.config.chunks_per_face))
            + u32::from(chunk_id.ix))
            * 16;

        let vein_roll = rng.next_f64();
        let vein_count = if vein_roll > 0.58 {
            2
        } else if vein_roll > 0.26 {
            1
        } else {
            0
        };

        for local_v in 0..vein_count {
            let u = 0.2 + rng.next_f64() * 0.6;
            let v = 0.2 + rng.next_f64() * 0.6;
            let dir = chunk_id.uv_to_dir(u, v, self.config.chunks_per_face);
            let sample = self.sample_terrain(dir);
            if sample.elevation > self.config.sea_level + 1.0 {
                let kind_roll = rng.next_u64() % 100;
                let kind = if kind_roll < 30 {
                    ResourceKind::IronOre
                } else if kind_roll < 56 {
                    ResourceKind::CopperOre
                } else if kind_roll < 76 {
                    ResourceKind::Coal
                } else if kind_roll < 90 {
                    ResourceKind::Stone
                } else {
                    ResourceKind::CrudeOil
                };
                let amount = 3500 + ((rng.next_u64() % 4500) as u32);
                veins.push(ResourceVein {
                    id: base_chunk_id_num + local_v as u32,
                    kind,
                    dir,
                    world_pos: dir * (self.config.radius + sample.elevation),
                    radius: 5.5 + (rng.next_f64() as f32) * 4.5,
                    max_amount: amount,
                });
            }
        }

        // 3. Procedural native humanoid settlement (rare deterministic placement).
        let settlement = self.maybe_generate_settlement(chunk_id, &mut rng, base_chunk_id_num);

        GeneratedChunk {
            chunk_id,
            trees,
            veins,
            settlement,
        }
    }

    fn maybe_generate_settlement(
        &self,
        chunk_id: ChunkId,
        rng: &mut ChunkRng,
        base_id: u32,
    ) -> Option<SettlementBlueprint> {
        // Use a stable spatial hash so ~1 in 24 habitable chunks hosts a settlement.
        if !rng.next_u64().is_multiple_of(23) {
            return None;
        }
        let dir = chunk_id.center_dir(self.config.chunks_per_face);
        let sample = self.sample_terrain(dir);
        if sample.elevation < 2.5 || sample.elevation > 30.0 || sample.river_factor > 0.2 {
            return None;
        }
        let (east, north, _) = surface_basis(dir);
        let center_pos = dir * (self.config.radius + sample.elevation);
        let house_count = 4 + (rng.next_u64() % 4) as usize;
        let mut house_positions = Vec::with_capacity(house_count);
        for i in 0..house_count {
            let angle = (i as f64 / house_count as f64) * std::f64::consts::TAU
                + (rng.next_f64() - 0.5) * 0.4;
            let dist = 12.0 + rng.next_f64() * 14.0;
            let offset_tangent = east * (angle.cos() * dist) + north * (angle.sin() * dist);
            let h_dir = (dir + offset_tangent / self.config.radius).normalize();
            let h_elev = self.sample_terrain(h_dir).elevation.max(1.0);
            house_positions.push(h_dir * (self.config.radius + h_elev));
        }

        Some(SettlementBlueprint {
            id: base_id + 900,
            center_dir: dir,
            center_pos,
            territory_radius: 170.0,
            campfire_pos: center_pos,
            house_positions,
            population: (house_count as u16) * 2,
        })
    }

    /// Generates all procedural settlements across the entire sphere deterministically,
    /// excluding a safe starter perimeter around `safe_spawn_dir`.
    #[must_use]
    pub fn collect_all_settlements(&self, safe_spawn_dir: DVec3) -> Vec<SettlementBlueprint> {
        let mut list = Vec::new();
        for cid in ChunkId::all_chunks(self.config.chunks_per_face) {
            let chunk = self.generate_chunk(cid);
            if let Some(s) = chunk.settlement
                && great_circle_distance(s.center_dir, safe_spawn_dir, self.config.radius) > 210.0
            {
                list.push(s);
            }
        }
        list
    }

    /// Ensures the spawn area contains starter iron, copper, coal, and stone veins within quick walking range.
    #[must_use]
    pub fn guarantee_starter_veins(&self, spawn_dir: DVec3) -> Vec<ResourceVein> {
        let (east, north, _) = surface_basis(spawn_dir);
        let specs = [
            (900_001, ResourceKind::IronOre, 28.0, 18.0),
            (900_002, ResourceKind::CopperOre, -26.0, 22.0),
            (900_003, ResourceKind::Coal, 22.0, -28.0),
            (900_004, ResourceKind::Stone, -24.0, -22.0),
            (900_005, ResourceKind::CrudeOil, 55.0, -40.0),
        ];
        specs
            .into_iter()
            .map(|(id, kind, e_off, n_off)| {
                let offset = east * e_off + north * n_off;
                let dir = (spawn_dir + offset / self.config.radius).normalize();
                let elev = self.sample_terrain(dir).elevation.max(1.0);
                ResourceVein {
                    id,
                    kind,
                    dir,
                    world_pos: dir * (self.config.radius + elev),
                    radius: 7.0,
                    max_amount: 8000,
                }
            })
            .collect()
    }

    /// Returns visible tree indices in `chunk` after filtering out `cleared_indices`.
    #[must_use]
    pub fn active_trees(chunk: &GeneratedChunk, cleared_indices: &[u16]) -> Vec<TreeInstance> {
        if cleared_indices.is_empty() {
            return chunk.trees.clone();
        }
        let cleared: HashSet<u16> = cleared_indices.iter().copied().collect();
        chunk
            .trees
            .iter()
            .copied()
            .filter(|t| !cleared.contains(&t.index))
            .collect()
    }
}

/// Fast deterministic SplitMix64 PRNG seeded per chunk.
struct ChunkRng {
    state: u64,
}

impl ChunkRng {
    fn from_chunk(master_seed: u64, chunk: ChunkId) -> Self {
        let mut s = master_seed
            ^ (u64::from(chunk.face).wrapping_mul(0x9E37_79B9_7F4A_7C15))
            ^ (u64::from(chunk.ix).wrapping_mul(0xBF58_476D_1CE4_E5B9))
            ^ (u64::from(chunk.iy).wrapping_mul(0x94D0_49BB_1331_11EB));
        if s == 0 {
            s = 0xDEAD_BEEF_CAFE_BABE;
        }
        Self { state: s }
    }

    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn next_f64(&mut self) -> f64 {
        let bits = (self.next_u64() >> 11) as f64;
        bits / ((1u64 << 53) as f64)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn worldgen_is_strictly_deterministic_and_seamless() {
        let cfg = PlanetConfig::default();
        let gen_a = WorldGenerator::new(cfg);
        let gen_b = WorldGenerator::new(cfg);

        for dir in [
            DVec3::X,
            -DVec3::X,
            DVec3::Y,
            -DVec3::Y,
            DVec3::new(1.0, 1.0, 1.0).normalize(),
        ] {
            let ta = gen_a.sample_terrain(dir);
            let tb = gen_b.sample_terrain(dir);
            assert!((ta.elevation - tb.elevation).abs() < 1e-12);
            assert_eq!(ta.biome, tb.biome);
        }

        // Cross-face boundary continuity check around (+X/+Y edge).
        let edge_a = DVec3::new(1.0, 0.999_9, 0.25).normalize();
        let edge_b = DVec3::new(0.999_9, 1.0, 0.25).normalize();
        let elev_diff =
            (gen_a.sample_terrain(edge_a).elevation - gen_a.sample_terrain(edge_b).elevation).abs();
        assert!(elev_diff < 0.25, "seam discontinuity detected: {elev_diff}");
    }

    #[test]
    fn planet_contains_oceans_continents_rivers_and_settlements() {
        let cfg = PlanetConfig::default();
        let worldgen = WorldGenerator::new(cfg);
        let spawn = worldgen.find_safe_spawn_dir();
        let spawn_sample = worldgen.sample_terrain(spawn);
        assert!(spawn_sample.elevation > 0.0);

        let mut ocean_count = 0;
        let mut land_count = 0;
        let mut river_count = 0;
        for cid in ChunkId::all_chunks(cfg.chunks_per_face) {
            let sample = worldgen.sample_terrain(cid.center_dir(cfg.chunks_per_face));
            if sample.elevation < 0.0 {
                ocean_count += 1;
            } else {
                land_count += 1;
            }
            if sample.river_factor > 0.45 {
                river_count += 1;
            }
        }
        assert!(
            ocean_count > 100,
            "expected ocean chunks, got {ocean_count}"
        );
        assert!(land_count > 100, "expected land chunks, got {land_count}");
        assert!(river_count > 0, "expected carved river channels");

        let settlements = worldgen.collect_all_settlements(spawn);
        assert!(
            !settlements.is_empty(),
            "expected at least one procedural native settlement"
        );
    }

    #[test]
    fn terrain_surface_weights_always_sum_to_one_and_steep_slopes_are_rocky() {
        let sea = 0.0;
        for elev in [-4.0, 0.2, 2.5, 14.0, 38.0, 68.0] {
            for angle_deg in [0.0_f64, 15.0, 33.0, 48.0, 72.0] {
                let slope_cos = angle_deg.to_radians().cos();
                for moisture in [0.1, 0.5, 0.9] {
                    for soil in [0.1, 0.5, 0.9] {
                        let w =
                            compute_terrain_surface_weights(elev, slope_cos, moisture, soil, sea);
                        let sum = w.grass + w.rock + w.shore + w.dirt;
                        assert!(
                            (sum - 1.0).abs() < 1e-5,
                            "weights did not sum to 1.0: {w:?} (sum={sum})"
                        );
                        assert!(w.grass >= 0.0 && w.rock >= 0.0 && w.shore >= 0.0 && w.dirt >= 0.0);
                        if angle_deg > 35.0 {
                            assert!(
                                w.rock > 0.75,
                                "steep slope ({angle_deg} deg) must be dominated by rock, got {w:?}"
                            );
                        }
                    }
                }
            }
        }
        // Flat gentle grassland assigns substantial grass weight.
        let gentle =
            compute_terrain_surface_weights(14.0, 5.0_f64.to_radians().cos(), 0.7, 0.3, 0.0);
        assert!(
            gentle.grass > 0.7,
            "expected lush grass weight, got {gentle:?}"
        );
        // Low shoreline assigns substantial shore weight.
        let shore = compute_terrain_surface_weights(0.4, 2.0_f64.to_radians().cos(), 0.5, 0.2, 0.0);
        assert!(
            shore.shore > 0.75,
            "expected sandy shore weight, got {shore:?}"
        );
    }
}
