//! Entrypoint for the Planetory 3D spherical factory-building & orbital logistics game.

use bevy::prelude::*;
use planetory::PlanetoryClientPlugin;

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
        .run();
}
