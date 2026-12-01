//! Spherical planetary coordinate math, cube-sphere chunk mapping, and floating-origin transforms.

use glam::{DMat3, DQuat, DVec3, Vec3};
use rkyv::{Archive, Deserialize, Serialize};

use crate::error::SimError;

/// Planetary physical constants and generation parameters.
#[derive(Archive, Serialize, Deserialize, Clone, Copy, Debug, PartialEq)]
pub struct PlanetConfig {
    /// Deterministic master seed for terrain, biomes, veins, and settlements.
    pub seed: u64,
    /// Mean sea-level radius of the spherical planet in meters.
    pub radius: f64,
    /// Sea-level elevation offset relative to `radius` (normally `0.0`).
    pub sea_level: f64,
    /// Maximum vertical terrain relief above sea level in meters.
    pub max_terrain_height: f64,
    /// Altitude above mean surface where atmospheric drag drops to zero (meters).
    pub atmosphere_top: f64,
    /// Surface gravitational acceleration `g0` at `radius` (m/s^2).
    pub surface_gravity: f64,
    /// Number of chunks along one edge of each cube-sphere face.
    pub chunks_per_face: u16,
}

impl Default for PlanetConfig {
    fn default() -> Self {
        Self {
            seed: 42_1337_9001,
            radius: 1500.0,
            sea_level: 0.0,
            max_terrain_height: 95.0,
            atmosphere_top: 650.0,
            surface_gravity: 9.81,
            chunks_per_face: 16,
        }
    }
}

impl PlanetConfig {
    /// Standard gravitational parameter `mu = G * M = g0 * R^2`.
    #[must_use]
    pub fn mu(&self) -> f64 {
        self.surface_gravity * self.radius * self.radius
    }

    /// Circular orbital velocity `v = sqrt(mu / r)` at radius `r` from planet center.
    #[must_use]
    pub fn circular_orbit_speed(&self, orbital_radius: f64) -> f64 {
        (self.mu() / orbital_radius.max(1.0)).sqrt()
    }

    /// Escape velocity `v = sqrt(2 * mu / r)` at radius `r` from planet center.
    #[must_use]
    pub fn escape_speed(&self, orbital_radius: f64) -> f64 {
        (2.0 * self.mu() / orbital_radius.max(1.0)).sqrt()
    }
}

/// Double-precision floating origin used to prevent `f32` GPU precision jitter across large globes.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FloatingOrigin {
    /// Current render origin in planetary `f64` world space.
    pub world_pos: DVec3,
    /// Distance threshold before the render origin re-centers onto the active focus.
    pub recenter_threshold: f64,
}

impl Default for FloatingOrigin {
    fn default() -> Self {
        Self {
            world_pos: DVec3::ZERO,
            recenter_threshold: 128.0,
        }
    }
}

impl FloatingOrigin {
    /// Creates a floating origin initialized at `initial_pos`.
    #[must_use]
    pub fn new(initial_pos: DVec3, recenter_threshold: f64) -> Self {
        Self {
            world_pos: initial_pos,
            recenter_threshold: recenter_threshold.max(1.0),
        }
    }

    /// Converts an `f64` world-space coordinate to camera-relative `f32` local space.
    #[must_use]
    pub fn world_to_local(&self, world_pos: DVec3) -> Vec3 {
        (world_pos - self.world_pos).as_vec3()
    }

    /// Converts a local `f32` render-space coordinate back into `f64` planetary space.
    #[must_use]
    pub fn local_to_world(&self, local_pos: Vec3) -> DVec3 {
        self.world_pos + local_pos.as_dvec3()
    }

    /// Re-centers the floating origin if `focus_world_pos` moved beyond `recenter_threshold`.
    /// Returns `true` when the origin shifted.
    pub fn maybe_recenter(&mut self, focus_world_pos: DVec3) -> bool {
        if self.world_pos.distance_squared(focus_world_pos)
            > self.recenter_threshold * self.recenter_threshold
        {
            self.world_pos = focus_world_pos;
            true
        } else {
            false
        }
    }
}

/// Computes an orthonormal right-handed surface tangent frame `(east, north, up)` at unit vector `dir`.
///
/// The `up` axis aligns with the outward planetary gravity normal (`dir.normalize()`).
#[must_use]
pub fn surface_basis(dir: DVec3) -> (DVec3, DVec3, DVec3) {
    let up = if dir.length_squared() > 1e-12 {
        dir.normalize()
    } else {
        DVec3::Y
    };

    let ref_axis = if up.y.abs() > 0.99 {
        DVec3::X
    } else {
        DVec3::Y
    };

    let east = ref_axis.cross(up).normalize();
    let north = up.cross(east).normalize();
    (east, north, up)
}

/// Computes a double-precision rotation aligning local `+Y` with the planetary surface normal
/// at `dir`, rotated around that surface normal by `yaw_rad` radians.
#[must_use]
pub fn surface_orientation(dir: DVec3, yaw_rad: f64) -> DQuat {
    let (east, north, up) = surface_basis(dir);
    // Construct basis where local +X = east, +Y = up, +Z = -north (right-handed, -Z forward).
    let base_rot = DQuat::from_mat3(&DMat3::from_cols(east, up, -north));
    let yaw_rot = DQuat::from_axis_angle(up, yaw_rad);
    (yaw_rot * base_rot).normalize()
}

/// Computes great-circle arc length in meters between two directions on a sphere of `radius`.
#[must_use]
pub fn great_circle_distance(a_dir: DVec3, b_dir: DVec3, radius: f64) -> f64 {
    let a = a_dir.normalize_or_zero();
    let b = b_dir.normalize_or_zero();
    let dot = a.dot(b).clamp(-1.0, 1.0);
    dot.acos() * radius
}

/// Spherical linear interpolation along the unit sphere between `a_dir` and `b_dir`.
#[must_use]
pub fn geodesic_slerp(a_dir: DVec3, b_dir: DVec3, t: f64) -> DVec3 {
    let a = a_dir.normalize_or_zero();
    let b = b_dir.normalize_or_zero();
    let t = t.clamp(0.0, 1.0);
    let dot = a.dot(b).clamp(-1.0, 1.0);
    if dot > 0.999_995 {
        return a.lerp(b, t).normalize();
    }
    if dot < -0.999_995 {
        let (east, _, _) = surface_basis(a);
        let angle = std::f64::consts::PI * t;
        return (a * angle.cos() + east * angle.sin()).normalize();
    }
    let omega = dot.acos();
    let sin_omega = omega.sin();
    let w_a = ((1.0 - t) * omega).sin() / sin_omega;
    let w_b = (t * omega).sin() / sin_omega;
    (a * w_a + b * w_b).normalize()
}

/// Cube-sphere chunk identifier (`face` in `0..6`, `ix`/`iy` in `0..chunks_per_face`).
#[derive(
    Archive, Serialize, Deserialize, Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord,
)]
pub struct ChunkId {
    /// Cube face (`0:+X`, `1:-X`, `2:+Y`, `3:-Y`, `4:+Z`, `5:-Z`).
    pub face: u8,
    /// Grid X index within face.
    pub ix: u16,
    /// Grid Y index within face.
    pub iy: u16,
}

impl ChunkId {
    /// Creates and validates a chunk identifier.
    pub fn new(face: u8, ix: u16, iy: u16, chunks_per_face: u16) -> Result<Self, SimError> {
        if face >= 6 || ix >= chunks_per_face || iy >= chunks_per_face {
            return Err(SimError::ChunkOutOfBounds { face, ix, iy });
        }
        Ok(Self { face, ix, iy })
    }

    /// Maps a unit-sphere direction to its enclosing cube-sphere chunk.
    #[must_use]
    pub fn from_dir(dir: DVec3, chunks_per_face: u16) -> Self {
        let d = dir.normalize_or_zero();
        let ax = d.x.abs();
        let ay = d.y.abs();
        let az = d.z.abs();

        let (face, u_raw, v_raw) = if ax >= ay && ax >= az {
            if d.x >= 0.0 {
                (0u8, -d.z / ax, d.y / ax)
            } else {
                (1u8, d.z / ax, d.y / ax)
            }
        } else if ay >= ax && ay >= az {
            if d.y >= 0.0 {
                (2u8, d.x / ay, -d.z / ay)
            } else {
                (3u8, d.x / ay, d.z / ay)
            }
        } else if d.z >= 0.0 {
            (4u8, d.x / az, d.y / az)
        } else {
            (5u8, -d.x / az, d.y / az)
        };

        // Map `[-1, 1]` cube coordinates via atan-spherified mapping for even cell areas.
        let u_ang = (u_raw.clamp(-1.0, 1.0).atan() * (4.0 / std::f64::consts::PI) + 1.0) * 0.5;
        let v_ang = (v_raw.clamp(-1.0, 1.0).atan() * (4.0 / std::f64::consts::PI) + 1.0) * 0.5;

        let n = f64::from(chunks_per_face);
        let ix = (u_ang * n).floor().clamp(0.0, n - 1.0) as u16;
        let iy = (v_ang * n).floor().clamp(0.0, n - 1.0) as u16;
        Self { face, ix, iy }
    }

    /// Evaluates unit-sphere direction at normalized chunk UV `(u, v)` in `[0, 1] x [0, 1]`.
    #[must_use]
    pub fn uv_to_dir(self, u: f64, v: f64, chunks_per_face: u16) -> DVec3 {
        let n = f64::from(chunks_per_face.max(1));
        let face_u = (f64::from(self.ix) + u.clamp(0.0, 1.0)) / n;
        let face_v = (f64::from(self.iy) + v.clamp(0.0, 1.0)) / n;

        let sx = ((face_u * 2.0 - 1.0) * std::f64::consts::FRAC_PI_4).tan();
        let sy = ((face_v * 2.0 - 1.0) * std::f64::consts::FRAC_PI_4).tan();

        let cube_p = match self.face {
            0 => DVec3::new(1.0, sy, -sx),
            1 => DVec3::new(-1.0, sy, sx),
            2 => DVec3::new(sx, 1.0, -sy),
            3 => DVec3::new(sx, -1.0, sy),
            4 => DVec3::new(sx, sy, 1.0),
            _ => DVec3::new(-sx, sy, -1.0),
        };
        cube_p.normalize()
    }

    /// Returns the unit-sphere direction at the center of this chunk.
    #[must_use]
    pub fn center_dir(self, chunks_per_face: u16) -> DVec3 {
        self.uv_to_dir(0.5, 0.5, chunks_per_face)
    }

    /// Enumerates all chunk IDs on the globe.
    pub fn all_chunks(chunks_per_face: u16) -> impl Iterator<Item = ChunkId> {
        (0..6u8).flat_map(move |face| {
            (0..chunks_per_face)
                .flat_map(move |iy| (0..chunks_per_face).map(move |ix| ChunkId { face, ix, iy }))
        })
    }

    /// Collects all chunks whose center lies within `arc_radius_m` of `center_dir`.
    #[must_use]
    pub fn chunks_within_radius(
        center_dir: DVec3,
        arc_radius_m: f64,
        planet: &PlanetConfig,
    ) -> Vec<ChunkId> {
        let chunk_half_diag =
            (std::f64::consts::FRAC_PI_2 * planet.radius / f64::from(planet.chunks_per_face)) * 0.8;
        let limit = arc_radius_m + chunk_half_diag;
        Self::all_chunks(planet.chunks_per_face)
            .filter(|cid| {
                great_circle_distance(
                    center_dir,
                    cid.center_dir(planet.chunks_per_face),
                    planet.radius,
                ) <= limit
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn floating_origin_preserves_earth_scale_precision() {
        let surface_point = DVec3::new(6_371_000.0, 120.5, -45.25);
        let nearby = surface_point + DVec3::new(1.25, -0.5, 2.75);
        let origin = FloatingOrigin::new(surface_point, 128.0);
        let local = origin.world_to_local(nearby);
        let restored = origin.local_to_world(local);
        assert!(restored.distance(nearby) < 1e-5);
    }

    #[test]
    fn floating_origin_recenters_past_threshold() {
        let mut origin = FloatingOrigin::new(DVec3::ZERO, 100.0);
        assert!(!origin.maybe_recenter(DVec3::new(50.0, 0.0, 0.0)));
        assert!(origin.maybe_recenter(DVec3::new(105.0, 0.0, 0.0)));
        assert_eq!(origin.world_pos, DVec3::new(105.0, 0.0, 0.0));
    }

    #[test]
    fn surface_orientation_aligns_up_vector_at_poles_and_equator() {
        for dir in [
            DVec3::Y,
            -DVec3::Y,
            DVec3::X,
            -DVec3::X,
            DVec3::Z,
            -DVec3::Z,
            DVec3::new(1.0, 2.0, -3.0).normalize(),
        ] {
            let rot = surface_orientation(dir, 0.85);
            let local_up = rot * DVec3::Y;
            assert!(local_up.distance(dir) < 1e-10, "failed at dir {dir:?}");
        }
    }

    #[test]
    fn chunk_id_round_trips_center_direction() {
        let n = 16u16;
        for cid in ChunkId::all_chunks(n) {
            let dir = cid.center_dir(n);
            let mapped = ChunkId::from_dir(dir, n);
            assert_eq!(cid, mapped);
        }
    }

    #[test]
    fn geodesic_slerp_stays_on_unit_sphere() {
        let a = DVec3::new(1.0, 0.2, 0.1).normalize();
        let b = DVec3::new(-0.3, 0.9, -0.4).normalize();
        for i in 0..=10 {
            let p = geodesic_slerp(a, b, f64::from(i) / 10.0);
            assert!((p.length() - 1.0).abs() < 1e-12);
        }
    }
}
