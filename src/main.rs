//! Entrypoint for the Planetory 3D spherical factory-building & orbital logistics game.

use bevy::prelude::*;
use planetory::{PlanetoryClientPlugin, game::SmokeExitConfig};

fn parse_smoke_frames() -> Option<u32> {
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        if arg == "--smoke-frames"
            && let Some(val) = args.next()
            && let Ok(n) = val.parse::<u32>()
        {
            return Some(n);
        }
    }
    None
}

fn main() {
    App::new()
        .add_plugins(DefaultPlugins.set(WindowPlugin {
            primary_window: Some(Window {
                title: "Planetory — Spherical Factory & Orbital Logistics".into(),
                resolution: (1440, 860).into(),
                ..default()
            }),
            ..default()
        }))
        .add_plugins(PlanetoryClientPlugin)
        .insert_resource(SmokeExitConfig {
            remaining_frames: parse_smoke_frames(),
        })
        .run();
}
