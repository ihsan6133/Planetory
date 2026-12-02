//! Styled auxiliary windows: Machine Inspector `[F]`, Logistics & Orbital Dashboard `[L]`,
//! and Controls Reference `[F1]`.

use bevy::prelude::*;
use bevy_egui::egui::{self, Color32};
use planetory_sim::{
    BuildingKind, ItemKind, MachineClass, MachineStatus, RECIPES, compute_orbital_elements,
};

use super::slots::{SlotVisual, attach_item_tooltip, draw_minecraft_slot};
use crate::game::state::{
    CameraViewMode, LaunchRocketMsg, PlayerControlState, SimWorldRes, UiOverlayState,
};

/// Draws the machine buffer, recipe selector, and Rocket Silo launch control window (`[F]`).
pub fn draw_machine_inspector_window(
    ctx: &egui::Context,
    building_id: u32,
    sim: &mut SimWorldRes,
    ui_state: &mut UiOverlayState,
    launch_writer: &mut MessageWriter<LaunchRocketMsg>,
) {
    let mut open = true;
    let Some(b_snapshot) = sim.world.factory.get_building(building_id).cloned() else {
        ui_state.inspected_building_id = None;
        return;
    };

    egui::Window::new(format!("{:?} #{} [F]", b_snapshot.kind, building_id))
        .open(&mut open)
        .default_width(440.0)
        .collapsible(false)
        .show(ctx, |ui| {
            let (status_txt, status_col) = match b_snapshot.status {
                MachineStatus::Running => ("RUNNING", Color32::from_rgb(92, 220, 138)),
                MachineStatus::InputStarved => ("INPUT STARVED", Color32::from_rgb(242, 188, 72)),
                MachineStatus::OutputBlocked => ("OUTPUT BLOCKED", Color32::from_rgb(242, 188, 72)),
                MachineStatus::Unpowered => ("UNPOWERED", Color32::from_rgb(236, 98, 92)),
                MachineStatus::Idle => ("IDLE", Color32::from_rgb(138, 184, 240)),
            };
            ui.horizontal(|ui| {
                ui.label(egui::RichText::new(status_txt).strong().color(status_col));
                ui.separator();
                ui.label(format!("HP: {:.0}/{:.0}", b_snapshot.hp, b_snapshot.max_hp));
            });

            if matches!(
                b_snapshot.kind,
                BuildingKind::Smelter | BuildingKind::Assembler
            ) {
                ui.separator();
                ui.strong("Select Recipe:");
                ui.horizontal_wrapped(|ui| {
                    for rec in RECIPES {
                        let compat = match b_snapshot.kind {
                            BuildingKind::Smelter => rec.machine == MachineClass::Smelter,
                            BuildingKind::Assembler => matches!(
                                rec.machine,
                                MachineClass::HandAndAssembler | MachineClass::AssemblerOnly
                            ),
                            _ => false,
                        };
                        if !compat {
                            continue;
                        }
                        let sel = b_snapshot.selected_recipe == Some(rec.id);
                        if ui.selectable_label(sel, rec.name).clicked()
                            && let Some(b_mut) = sim.world.factory.get_building_mut(building_id)
                        {
                            b_mut.selected_recipe = Some(rec.id);
                            b_mut.craft_progress = 0.0;
                        }
                    }
                });
            }

            if b_snapshot.kind == BuildingKind::RocketSilo {
                ui.separator();
                ui.strong("Orbital Launch Complex");
                ui.label(format!(
                    "Rocket Stages: {}/10 | Rocket Fuel: {}/20 | Satellite: {}",
                    b_snapshot.rocket_parts_loaded,
                    b_snapshot.rocket_fuel_loaded,
                    if b_snapshot.satellite_loaded {
                        "LOADED"
                    } else {
                        "Empty"
                    }
                ));
                ui.horizontal(|ui| {
                    if ui.button("Load Supplies from Player Inv").clicked() {
                        load_rocket_supplies_from_player(building_id, sim);
                    }
                    let ready =
                        b_snapshot.rocket_parts_loaded >= 10 && b_snapshot.rocket_fuel_loaded >= 20;
                    if ui
                        .add_enabled(ready, egui::Button::new("IGNITE & LAUNCH ROCKET"))
                        .clicked()
                    {
                        launch_writer.write(LaunchRocketMsg {
                            silo_id: building_id,
                        });
                    }
                });
            }

            ui.separator();
            ui.strong("Machine Buffers");
            if b_snapshot.kind == BuildingKind::CoalGenerator {
                ui.horizontal(|ui| {
                    ui.label(format!(
                        "Fuel Coal: {} | Wood: {}",
                        b_snapshot.fuel_inv.count_of(ItemKind::Coal),
                        b_snapshot.fuel_inv.count_of(ItemKind::Wood)
                    ));
                    if ui.button("Insert 5 Coal").clicked()
                        && sim.world.player.inventory.remove(ItemKind::Coal, 5) > 0
                        && let Some(b_mut) = sim.world.factory.get_building_mut(building_id)
                    {
                        let _ = b_mut.fuel_inv.insert(ItemKind::Coal, 5);
                    }
                });
            }

            ui.horizontal(|ui| {
                if ui.button("Take All Outputs").clicked()
                    && let Some(b_mut) = sim.world.factory.get_building_mut(building_id)
                {
                    for idx in 0..b_mut.output_inv.slots.len() {
                        let _ = b_mut
                            .output_inv
                            .quick_transfer_slot(idx, &mut sim.world.player.inventory);
                    }
                }
                if let Some(rec_id) = b_snapshot.selected_recipe
                    && ui.button("Insert Inputs x5").clicked()
                {
                    let rec = rec_id.get();
                    for &(kind, amt) in rec.inputs {
                        let take = sim.world.player.inventory.remove(kind, amt * 5);
                        if take > 0
                            && let Some(b_mut) = sim.world.factory.get_building_mut(building_id)
                        {
                            let _ = b_mut.input_inv.insert(kind, take);
                        }
                    }
                }
                if b_snapshot.kind == BuildingKind::GunTurret && ui.button("Load 10 Ammo").clicked()
                {
                    let take = sim.world.player.inventory.remove(ItemKind::AmmoMag, 10);
                    if take > 0
                        && let Some(b_mut) = sim.world.factory.get_building_mut(building_id)
                    {
                        let _ = b_mut.input_inv.insert(ItemKind::AmmoMag, take);
                    }
                }
            });

            ui.add_space(4.0);
            ui.columns(2, |cols| {
                cols[0].small("Inputs");
                cols[0].horizontal_wrapped(|ui| {
                    for (idx, slot) in b_snapshot.input_inv.slots.iter().enumerate() {
                        let resp = draw_minecraft_slot(
                            ui,
                            ("machine_in", building_id, idx),
                            40.0,
                            SlotVisual {
                                item: slot.stack.map(|s| s.kind),
                                count: slot.stack.map(|s| s.count),
                                ..Default::default()
                            },
                        );
                        if let Some(st) = slot.stack {
                            let _ = attach_item_tooltip(resp, st.kind, Some(st.count), None);
                        }
                    }
                });
                cols[1].small("Outputs");
                cols[1].horizontal_wrapped(|ui| {
                    for (idx, slot) in b_snapshot.output_inv.slots.iter().enumerate() {
                        let resp = draw_minecraft_slot(
                            ui,
                            ("machine_out", building_id, idx),
                            40.0,
                            SlotVisual {
                                item: slot.stack.map(|s| s.kind),
                                count: slot.stack.map(|s| s.count),
                                ..Default::default()
                            },
                        );
                        if let Some(st) = slot.stack {
                            let _ = attach_item_tooltip(resp, st.kind, Some(st.count), None);
                        }
                    }
                });
            });
        });

    if !open {
        ui_state.inspected_building_id = None;
    }
}

fn load_rocket_supplies_from_player(silo_id: u32, sim: &mut SimWorldRes) {
    let Some(silo) = sim.world.factory.get_building_mut(silo_id) else {
        return;
    };
    let need_parts = 10u32.saturating_sub(silo.rocket_parts_loaded);
    if need_parts > 0 {
        let taken = sim
            .world
            .player
            .inventory
            .remove(ItemKind::RocketPart, need_parts);
        silo.rocket_parts_loaded += taken;
    }
    let need_fuel = 20u32.saturating_sub(silo.rocket_fuel_loaded);
    if need_fuel > 0 {
        let taken = sim
            .world
            .player
            .inventory
            .remove(ItemKind::RocketFuel, need_fuel);
        silo.rocket_fuel_loaded += taken;
    }
    if !silo.satellite_loaded
        && sim
            .world
            .player
            .inventory
            .remove(ItemKind::SatellitePayload, 1)
            > 0
    {
        silo.satellite_loaded = true;
    }
}

/// Draws Logistics, Native Sensory Aggro, and Orbital Telemetry window (`[L]`).
pub fn draw_logistics_and_orbital_dashboard(
    ctx: &egui::Context,
    sim: &SimWorldRes,
    control: &mut PlayerControlState,
    ui_state: &mut UiOverlayState,
) {
    let mut open = ui_state.show_logistics_dashboard;
    let world = &sim.world;

    egui::Window::new("Logistics, Native Aggro & Orbital Telemetry [L]")
        .open(&mut open)
        .default_width(620.0)
        .collapsible(false)
        .show(ctx, |ui| {
            ui.heading("Factory & Power Networks");
            ui.label(format!(
                "Buildings: {} | Conveyor Belts: {} ({} items in transit) | Trains: {} | Ships: {}",
                world.factory.buildings.len(),
                world.factory.belts.len(),
                sim.last_report.factory.belt_items_in_transit,
                world.factory.trains.len(),
                world.factory.ships.len()
            ));
            for net in world.factory.power_networks.values() {
                ui.label(format!(
                    "Grid #{}: Supply {:.1} MW / Demand {:.1} MW ({:.0}% satisfaction, {} poles)",
                    net.network_id,
                    net.supply_mw,
                    net.demand_mw,
                    net.satisfaction * 100.0,
                    net.pole_count
                ));
            }

            ui.separator();
            ui.heading("Native Settlements (Noise & Pollution Aggro)");
            egui::ScrollArea::vertical()
                .max_height(130.0)
                .show(ui, |ui| {
                    for s in &world.natives.settlements {
                        ui.label(format!(
                            "Tribe #{} | {:?} | Aggro {:.0}% | Noise {:.1} | Pollution {:.2}",
                            s.blueprint.id,
                            s.alert_level,
                            s.aggro * 100.0,
                            s.noise_level,
                            s.pollution_level
                        ));
                    }
                });

            ui.separator();
            ui.heading("Orbital Rockets & Satellite Constellation");
            if world.orbital.rockets.is_empty() {
                ui.label("No active rockets launched yet. Build and fuel a Rocket Launch Complex!");
            }
            for rk in &world.orbital.rockets {
                let el = compute_orbital_elements(rk.pos, rk.vel, &world.config);
                ui.horizontal(|ui| {
                    ui.label(format!(
                        "Rocket #{}: {:?} | Alt {:.0}m | Vel {:.1}m/s | Apo {:.0}m / Peri {:.0}m | e={:.3}",
                        rk.id,
                        rk.phase,
                        el.altitude_m,
                        el.speed_mps,
                        el.apoapsis_alt_m,
                        el.periapsis_alt_m,
                        el.eccentricity
                    ));
                    if ui.small_button("Track Camera").clicked() {
                        control.view_mode = CameraViewMode::FollowRocket(rk.id);
                    }
                });
            }
            if !world.orbital.satellites.is_empty() {
                ui.label(format!(
                    "Active Orbital Satellites: {} (providing planetary telemetry)",
                    world.orbital.satellites.len()
                ));
            }
        });
    ui_state.show_logistics_dashboard = open;
}

/// Draws the controls help dialog (`[F1]`).
pub fn draw_controls_help_window(ctx: &egui::Context, ui_state: &mut UiOverlayState) {
    let mut open = ui_state.show_controls_help;
    egui::Window::new("Planetory Controls [F1]")
        .open(&mut open)
        .collapsible(false)
        .show(ctx, |ui| {
            ui.label("WASD: Walk across spherical surface | Shift: Sprint | Space: Jump");
            ui.label("Mouse / Right-Drag: Look around | Scroll Wheel: Surface -> Orbit Zoom");
            ui.label("1..9: Select Hotbar Slot (or bind held slot inside 'E' Inventory)");
            ui.label("E / Tab / I: Inventory (left) & Crafting Menu (right)");
            ui.label("Left Click: Mine / Place Building / Spline Endpoint");
            ui.label("Q: Hand / Mine Mode | X: Dismantle Mode | R: Rotate Building | G: Snap");
            ui.label("F: Inspect Building / Rocket Launch Complex | L: Orbital Telemetry");
            ui.label("M: Toggle Mouse Capture | Esc: Close Active Menu | F5 / F9: Save / Load");
        });
    ui_state.show_controls_help = open;
}
