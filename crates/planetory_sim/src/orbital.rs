//! Double-precision Newtonian/Keplerian rocket ascent, atmospheric drag, gravity-turn
//! guidance, and orbital satellite deployment mechanics.

use glam::DVec3;

use crate::math::{PlanetConfig, surface_basis};

/// Lifecycle phase of a launched rocket.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RocketPhase {
    OnPad,
    AscentBurn,
    Coasting,
    StableOrbit,
    Escaped,
    Impacted,
}

/// Real-time Keplerian orbital telemetry computed from `(pos, vel)` around the spherical planet.
#[derive(Clone, Copy, Debug)]
pub struct OrbitalElements {
    pub altitude_m: f64,
    pub speed_mps: f64,
    pub apoapsis_alt_m: f64,
    pub periapsis_alt_m: f64,
    pub eccentricity: f64,
    pub specific_energy: f64,
    pub is_stable_orbit: bool,
}

/// Simulated rocket vehicle governed by `f64` Newtonian gravity and exponential drag.
#[derive(Clone, Debug)]
pub struct RocketVehicle {
    pub id: u32,
    pub silo_id: u32,
    pub phase: RocketPhase,
    pub pos: DVec3,
    pub vel: DVec3,
    pub forward_dir: DVec3,
    pub dry_mass_kg: f64,
    pub fuel_mass_kg: f64,
    pub max_fuel_mass_kg: f64,
    pub thrust_n: f64,
    pub exhaust_vel_mps: f64,
    pub throttle: f64,
    pub has_satellite_payload: bool,
    pub payload_deployed: bool,
    pub flight_time_s: f64,
    pub trajectory_trail: Vec<DVec3>,
}

/// Deployed orbital satellite circling the planet along a continuous Keplerian orbit.
#[derive(Clone, Debug)]
pub struct OrbitalSatellite {
    pub id: u32,
    pub pos: DVec3,
    pub vel: DVec3,
    pub elements: OrbitalElements,
}

/// Planetary orbital sandbox managing active rockets and deployed satellites.
#[derive(Default)]
pub struct OrbitalWorld {
    pub rockets: Vec<RocketVehicle>,
    pub satellites: Vec<OrbitalSatellite>,
    next_id: u32,
}

impl OrbitalWorld {
    /// Creates an empty orbital simulation container.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Spawns and ignites a rocket from a surface `RocketSilo` oriented along `launch_dir`.
    pub fn launch_rocket(
        &mut self,
        silo_id: u32,
        launch_pos: DVec3,
        launch_dir: DVec3,
        has_satellite: bool,
        planet: &PlanetConfig,
    ) -> u32 {
        let id = self.next_id + 1;
        self.next_id = id;

        // Scale delta-v budget and burn duration to the configured planet radius so rockets reach real orbit cleanly.
        let orbit_speed =
            planet.circular_orbit_speed(planet.radius + planet.atmosphere_top + 130.0);
        let target_dv = (orbit_speed * 2.8).max(260.0);
        let dry_mass_kg = 1_000.0;
        let fuel_mass_kg = 1_000.0; // Mass ratio 2.0 => ln(2) ~= 0.693147.
        let exhaust_vel_mps = target_dv / std::f64::consts::LN_2;
        let initial_mass = dry_mass_kg + fuel_mass_kg;
        // Initial TWR ~ 1.85 at surface gravity gives crisp liftoff and ~15-25s powered ascent.
        let thrust_n = initial_mass * planet.surface_gravity * 1.85;

        let up = launch_dir.normalize_or_zero();
        self.rockets.push(RocketVehicle {
            id,
            silo_id,
            phase: RocketPhase::AscentBurn,
            pos: launch_pos + up * 4.0,
            vel: up * 2.0,
            forward_dir: up,
            dry_mass_kg,
            fuel_mass_kg,
            max_fuel_mass_kg: fuel_mass_kg,
            thrust_n,
            exhaust_vel_mps,
            throttle: 1.0,
            has_satellite_payload: has_satellite,
            payload_deployed: false,
            flight_time_s: 0.0,
            trajectory_trail: vec![launch_pos + up * 4.0],
        });
        id
    }

    /// Advances all flying rockets and orbiting satellites via 4th-order Runge-Kutta integration.
    pub fn step(&mut self, dt: f64, planet: &PlanetConfig) -> Vec<u32> {
        let dt = dt.clamp(0.0, 0.2);
        let mut newly_deployed_satellites = Vec::new();

        for rocket in &mut self.rockets {
            if matches!(rocket.phase, RocketPhase::Impacted) {
                continue;
            }
            step_rocket_rk4(rocket, dt, planet);
            if rocket.flight_time_s.fract() < dt {
                rocket.trajectory_trail.push(rocket.pos);
                if rocket.trajectory_trail.len() > 240 {
                    rocket.trajectory_trail.remove(0);
                }
            }

            let elements = compute_orbital_elements(rocket.pos, rocket.vel, planet);
            if elements.is_stable_orbit {
                rocket.phase = RocketPhase::StableOrbit;
                rocket.throttle = 0.0;
                if rocket.has_satellite_payload && !rocket.payload_deployed {
                    rocket.payload_deployed = true;
                    let sat_id = self.next_id + 1;
                    self.next_id = sat_id;
                    self.satellites.push(OrbitalSatellite {
                        id: sat_id,
                        pos: rocket.pos,
                        vel: rocket.vel,
                        elements,
                    });
                    newly_deployed_satellites.push(sat_id);
                }
            }
        }

        // Propagate satellites purely under inverse-square gravity (`f64` RK4).
        for sat in &mut self.satellites {
            let (new_pos, new_vel) = rk4_ballistic(sat.pos, sat.vel, dt, planet);
            sat.pos = new_pos;
            sat.vel = new_vel;
            sat.elements = compute_orbital_elements(sat.pos, sat.vel, planet);
        }

        newly_deployed_satellites
    }
}

/// Computes inverse-square gravitational acceleration `-mu * r / |r|^3`.
#[must_use]
pub fn gravity_accel(pos: DVec3, mu: f64) -> DVec3 {
    let r2 = pos.length_squared().max(1.0);
    let r = r2.sqrt();
    -pos * (mu / (r2 * r))
}

/// Exponential atmospheric density profile tapering smoothly to zero at `planet.atmosphere_top`.
#[must_use]
pub fn atmospheric_density(altitude_m: f64, planet: &PlanetConfig) -> f64 {
    if altitude_m >= planet.atmosphere_top {
        return 0.0;
    }
    let scale_height = (planet.atmosphere_top * 0.22).max(25.0);
    let alt = altitude_m.max(0.0);
    let taper = 1.0 - (alt / planet.atmosphere_top).clamp(0.0, 1.0);
    1.225 * (-alt / scale_height).exp() * taper
}

/// Computes instantaneous Keplerian orbital parameters for `(pos, vel)` around `planet`.
#[must_use]
pub fn compute_orbital_elements(pos: DVec3, vel: DVec3, planet: &PlanetConfig) -> OrbitalElements {
    let mu = planet.mu();
    let r = pos.length().max(1.0);
    let v2 = vel.length_squared();
    let v = v2.sqrt();
    let altitude_m = r - planet.radius;

    let specific_energy = 0.5 * v2 - mu / r;
    let h = pos.cross(vel);
    let e_vec = vel.cross(h) / mu - pos / r;
    let eccentricity = e_vec.length();

    let (apoapsis_alt_m, periapsis_alt_m) = if specific_energy < -1e-6 {
        let a = -mu / (2.0 * specific_energy);
        let e_clamped = eccentricity.min(1.0);
        let rp = a * (1.0 - e_clamped);
        let ra = a * (1.0 + e_clamped);
        (ra - planet.radius, rp - planet.radius)
    } else {
        // Parabolic/hyperbolic escape trajectory.
        let p = h.length_squared() / mu;
        let rp = p / (1.0 + eccentricity);
        (f64::INFINITY, rp - planet.radius)
    };

    let is_stable_orbit = specific_energy < 0.0
        && eccentricity < 1.0
        && periapsis_alt_m >= planet.atmosphere_top * 0.85;

    OrbitalElements {
        altitude_m,
        speed_mps: v,
        apoapsis_alt_m,
        periapsis_alt_m,
        eccentricity,
        specific_energy,
        is_stable_orbit,
    }
}

/// Closed-loop gravity-turn guidance steering smoothly from vertical liftoff to horizontal orbit insertion.
fn compute_guidance_dir(rocket: &RocketVehicle, planet: &PlanetConfig) -> (DVec3, f64) {
    let r = rocket.pos.length().max(1.0);
    let alt = r - planet.radius;
    let radial_up = rocket.pos / r;
    let (east, _, _) = surface_basis(radial_up);

    // Choose a deterministic prograde horizontal tangent (eastward).
    let horiz_vel = rocket.vel - radial_up * rocket.vel.dot(radial_up);
    let prograde_horiz = if horiz_vel.length_squared() > 4.0 {
        horiz_vel.normalize()
    } else {
        east
    };

    let elements = compute_orbital_elements(rocket.pos, rocket.vel, planet);
    if elements.is_stable_orbit {
        return (prograde_horiz, 0.0);
    }

    let target_orbit_alt = planet.atmosphere_top + 130.0;
    let alt_frac = (alt / target_orbit_alt).clamp(0.0, 1.0);
    // Smooth gravity turn: vertical until 8% target altitude, then pitch toward 68 deg to build apoapsis + speed.
    let pitch_from_vertical = if alt_frac < 0.08 {
        0.0
    } else {
        let t = ((alt_frac - 0.08) / 0.72).clamp(0.0, 1.0);
        t * 1.18
    };

    let mut thrust_dir = (radial_up * pitch_from_vertical.cos()
        + prograde_horiz * pitch_from_vertical.sin())
    .normalize();

    // Circularization phase: once apoapsis reaches target orbital altitude, coast engines-off until
    // approaching apoapsis, then burn horizontally prograde to raise periapsis cleanly into orbit.
    let v_radial = rocket.vel.dot(radial_up);
    let throttle = if elements.apoapsis_alt_m >= target_orbit_alt
        && elements.periapsis_alt_m < planet.atmosphere_top * 0.92
    {
        thrust_dir = prograde_horiz;
        if alt >= target_orbit_alt * 0.86
            || (alt >= planet.atmosphere_top * 0.75 && v_radial <= 4.0)
        {
            1.0
        } else {
            0.0
        }
    } else if rocket.fuel_mass_kg > 0.0 {
        1.0
    } else {
        0.0
    };

    (thrust_dir, throttle)
}

fn step_rocket_rk4(rocket: &mut RocketVehicle, dt: f64, planet: &PlanetConfig) {
    if rocket.fuel_mass_kg <= 0.0 {
        rocket.throttle = 0.0;
        if rocket.phase == RocketPhase::AscentBurn {
            rocket.phase = RocketPhase::Coasting;
        }
    } else if !matches!(
        rocket.phase,
        RocketPhase::StableOrbit | RocketPhase::Escaped
    ) {
        let (dir, throttle) = compute_guidance_dir(rocket, planet);
        rocket.forward_dir = dir;
        rocket.throttle = throttle;
        rocket.phase = if throttle > 0.01 {
            RocketPhase::AscentBurn
        } else {
            RocketPhase::Coasting
        };
    }

    let total_mass = rocket.dry_mass_kg + rocket.fuel_mass_kg;
    let active_thrust = if rocket.fuel_mass_kg > 0.0 {
        rocket.thrust_n * rocket.throttle
    } else {
        0.0
    };
    let thrust_accel = rocket.forward_dir * (active_thrust / total_mass);

    let mu = planet.mu();
    let drag_coeff = 0.012;
    let accel_fn = |p: DVec3, v: DVec3| -> DVec3 {
        let alt = p.length() - planet.radius;
        let rho = atmospheric_density(alt, planet);
        let speed = v.length();
        let drag = -v * (drag_coeff * rho * speed / total_mass);
        gravity_accel(p, mu) + drag + thrust_accel
    };

    let p1 = rocket.pos;
    let v1 = rocket.vel;
    let a1 = accel_fn(p1, v1);

    let p2 = p1 + v1 * (0.5 * dt);
    let v2 = v1 + a1 * (0.5 * dt);
    let a2 = accel_fn(p2, v2);

    let p3 = p1 + v2 * (0.5 * dt);
    let v3 = v1 + a2 * (0.5 * dt);
    let a3 = accel_fn(p3, v3);

    let p4 = p1 + v3 * dt;
    let v4 = v1 + a3 * dt;
    let a4 = accel_fn(p4, v4);

    rocket.pos += (v1 + v2 * 2.0 + v3 * 2.0 + v4) * (dt / 6.0);
    rocket.vel += (a1 + a2 * 2.0 + a3 * 2.0 + a4) * (dt / 6.0);
    rocket.flight_time_s += dt;

    if active_thrust > 0.0 {
        let mass_flow = active_thrust / rocket.exhaust_vel_mps;
        rocket.fuel_mass_kg = (rocket.fuel_mass_kg - mass_flow * dt).max(0.0);
    }

    let alt = rocket.pos.length() - planet.radius;
    if alt < -1.0 && rocket.flight_time_s > 2.0 {
        rocket.phase = RocketPhase::Impacted;
        rocket.vel = DVec3::ZERO;
    } else {
        let el = compute_orbital_elements(rocket.pos, rocket.vel, planet);
        if el.specific_energy > 0.0 && alt > planet.atmosphere_top {
            rocket.phase = RocketPhase::Escaped;
        }
    }
}

fn rk4_ballistic(pos: DVec3, vel: DVec3, dt: f64, planet: &PlanetConfig) -> (DVec3, DVec3) {
    let mu = planet.mu();
    let k1_p = vel;
    let k1_v = gravity_accel(pos, mu);

    let k2_p = vel + k1_v * (0.5 * dt);
    let k2_v = gravity_accel(pos + k1_p * (0.5 * dt), mu);

    let k3_p = vel + k2_v * (0.5 * dt);
    let k3_v = gravity_accel(pos + k2_p * (0.5 * dt), mu);

    let k4_p = vel + k3_v * dt;
    let k4_v = gravity_accel(pos + k3_p * dt, mu);

    (
        pos + (k1_p + k2_p * 2.0 + k3_p * 2.0 + k4_p) * (dt / 6.0),
        vel + (k1_v + k2_v * 2.0 + k3_v * 2.0 + k4_v) * (dt / 6.0),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn circular_orbit_elements_and_energy_conservation() {
        let planet = PlanetConfig::default();
        let r_orbit = planet.radius + planet.atmosphere_top + 200.0;
        let v_circ = planet.circular_orbit_speed(r_orbit);
        let mut pos = DVec3::new(r_orbit, 0.0, 0.0);
        let mut vel = DVec3::new(0.0, v_circ, 0.0);

        let e0 = compute_orbital_elements(pos, vel, &planet);
        assert!(e0.is_stable_orbit);
        assert!(e0.eccentricity < 1e-6);

        // Integrate a full orbit and verify energy & radius stability.
        for _ in 0..1000 {
            (pos, vel) = rk4_ballistic(pos, vel, 0.1, &planet);
        }
        let e1 = compute_orbital_elements(pos, vel, &planet);
        assert!((e1.specific_energy - e0.specific_energy).abs() < 1e-4);
        assert!((e1.altitude_m - e0.altitude_m).abs() < 1e-2);
    }

    #[test]
    fn launched_rocket_ascends_through_atmosphere_into_stable_orbit_and_deploys_satellite() {
        let planet = PlanetConfig::default();
        let mut orbital = OrbitalWorld::new();
        let launch_dir = DVec3::X;
        let launch_pos = launch_dir * (planet.radius + 10.0);
        let rocket_id = orbital.launch_rocket(1, launch_pos, launch_dir, true, &planet);

        for _ in 0..1200 {
            let _ = orbital.step(0.1, &planet);
            if !orbital.satellites.is_empty() {
                break;
            }
        }

        let rocket = orbital.rockets.iter().find(|r| r.id == rocket_id).unwrap();
        let el = compute_orbital_elements(rocket.pos, rocket.vel, &planet);
        assert_eq!(
            rocket.phase,
            RocketPhase::StableOrbit,
            "rocket failed to achieve orbit: alt={:.1} peri={:.1} apo={:.1} ecc={:.3} fuel={:.1}",
            el.altitude_m,
            el.periapsis_alt_m,
            el.apoapsis_alt_m,
            el.eccentricity,
            rocket.fuel_mass_kg
        );
        assert_eq!(orbital.satellites.len(), 1);
        assert!(orbital.satellites[0].elements.is_stable_orbit);
    }
}
