//! Dense Factorio-inspired `bevy_egui` 0.39 HUD, slot-grid inventory & filters,
//! manual crafting tree, machine inspector, Rocket Launch Control, and planetary dashboard.

use bevy::prelude::*;
use bevy_egui::{EguiContexts, egui};
use planetory_sim::{
    AlertLevel, BuildingKind, Inventory, ItemCategory, ItemKind, MachineClass, MachineStatus,
    RECIPES, RecipeId, compute_orbital_elements,
};

use super::state::{
    CameraViewMode, LaunchRocketMsg, PlayerControlState, SimWorldRes, SparsePersistenceMsg,
    ToolMode, UiOverlayState,
};

/// Draws all Planetory `bevy_egui` HUD bars, hotbars, inventory grids, and orbital dashboards.
pub fn draw_planetory_ui_system(
    mut contexts: EguiContexts,
    mut sim: ResMut<SimWorldRes>,
    mut control: ResMut<PlayerControlState>,
    mut ui_state: ResMut<UiOverlayState>,
    mut launch_writer: MessageWriter<LaunchRocketMsg>,
    mut save_writer: MessageWriter<SparsePersistenceMsg>,
) {
    let Ok(ctx) = contexts.ctx_mut() else {
        return;
    };

    draw_top_telemetry_bar(ctx, &sim, &mut control, &mut ui_state, &mut save_writer);
    draw_bottom_hotbar(ctx, &mut sim, &mut control);

    if ui_state.show_inventory {
        draw_inventory_and_crafting_window(ctx, &mut sim, &mut ui_state);
    }

    if let Some(bid) = ui_state.inspected_building_id {
        draw_machine_inspector_window(ctx, bid, &mut sim, &mut ui_state, &mut launch_writer);
    }

    if ui_state.show_logistics_dashboard {
        draw_logistics_and_orbital_dashboard(ctx, &sim, &mut control, &mut ui_state);
    }

    if ui_state.show_controls_help {
        draw_controls_help_window(ctx, &mut ui_state);
    }

    ui_state.egui_wants_pointer = ctx.is_pointer_over_area() || ctx.wants_pointer_input();
    ui_state.egui_wants_keyboard = ctx.wants_keyboard_input();
}

fn draw_top_telemetry_bar(
    ctx: &egui::Context,
    sim: &SimWorldRes,
    control: &mut PlayerControlState,
    ui_state: &mut UiOverlayState,
    save_writer: &mut MessageWriter<SparsePersistenceMsg>,
) {
    let world = &sim.world;
    let alt = (world.player.pos.length() - world.config.radius).max(0.0);
    let sun_dot = world.player.dir.dot(world.sun_dir());
    let day_label = if sun_dot > 0.12 {
        "DAY"
    } else if sun_dot > -0.15 {
        "TWILIGHT"
    } else {
        "NIGHT"
    };
    let hostile_count = world
        .natives
        .settlements
        .iter()
        .filter(|s| s.alert_level == AlertLevel::Hostile)
        .count();

    egui::TopBottomPanel::top("planetory_top_bar").show(ctx, |ui| {
        ui.horizontal_wrapped(|ui| {
            ui.strong("PLANETORY");
            ui.separator();
            ui.label(format!(
                "HP {:.0}/{:.0} | Alt {:.0}m ({})",
                world.player.hp, world.player.max_hp, alt, day_label
            ));
            ui.separator();
            ui.label(format!(
                "Power {:.1}/{:.1} MW ({:.0}%)",
                sim.last_report.factory.total_power_supply_mw,
                sim.last_report.factory.total_power_demand_mw,
                sim.last_report.factory.global_satisfaction * 100.0
            ));
            ui.separator();
            ui.label(format!(
                "Orbit Sats: {} | Raiders: {} | Hostile Tribes: {}",
                world.orbital.satellites.len(),
                world.natives.raiders.len(),
                hostile_count
            ));
            ui.separator();
            if ui.button("Inv [Tab]").clicked() {
                ui_state.show_inventory = !ui_state.show_inventory;
            }
            if ui.button("Dashboard [L]").clicked() {
                ui_state.show_logistics_dashboard = !ui_state.show_logistics_dashboard;
            }
            if ui.button("Save [F5]").clicked() {
                save_writer.write(SparsePersistenceMsg { is_save: true });
            }
            if ui.button("Load [F9]").clicked() {
                save_writer.write(SparsePersistenceMsg { is_save: false });
            }
            if ui.button("Help [F1]").clicked() {
                ui_state.show_controls_help = !ui_state.show_controls_help;
            }
            if !world.orbital.rockets.is_empty() && ui.button("Follow Rocket [V]").clicked() {
                control.view_mode = match control.view_mode {
                    CameraViewMode::FollowRocket(_) => CameraViewMode::SurfaceOrOrbitZoom,
                    CameraViewMode::SurfaceOrOrbitZoom => CameraViewMode::FollowRocket(
                        world.orbital.rockets.last().map_or(0, |r| r.id),
                    ),
                };
            }
        });
        ui.small(format!(
            "Mode: {:?} | Snap[G]: {} | Yaw[R]: {:.0}° | {}",
            control.tool_mode,
            if control.snap.enabled { "ON" } else { "OFF" },
            control.build_yaw.to_degrees(),
            sim.last_status_msg
        ));
    });
}

fn draw_bottom_hotbar(
    ctx: &egui::Context,
    sim: &mut SimWorldRes,
    control: &mut PlayerControlState,
) {
    egui::TopBottomPanel::bottom("planetory_hotbar").show(ctx, |ui| {
        ui.horizontal_wrapped(|ui| {
            ui.label("Tools:");
            let tools = [
                (ToolMode::HarvestOrCombat, "Mine/Atk"),
                (ToolMode::BuildSelected, "Build"),
                (ToolMode::BeltSpline, "Belt Spline"),
                (ToolMode::InserterLink, "Inserter"),
                (ToolMode::RailRoute, "Rail Route"),
                (ToolMode::ShippingRoute, "Ship Lane"),
                (ToolMode::Dismantle, "Dismantle"),
            ];
            for (mode, label) in tools {
                if ui
                    .selectable_label(control.tool_mode == mode, label)
                    .clicked()
                {
                    control.tool_mode = mode;
                    control.pending_start_dir = None;
                    control.pending_start_building = None;
                }
            }
            ui.separator();

            for slot_idx in 0..9 {
                let item_opt = sim.world.player.hotbar[slot_idx];
                let selected = sim.world.player.selected_hotbar == slot_idx;
                let text = match item_opt {
                    Some(k) => {
                        let m = k.meta();
                        let count = sim.world.player.inventory.count_of(k);
                        format!("[{}] {} ({})", slot_idx + 1, m.short_code, count)
                    }
                    None => format!("[{}] ---", slot_idx + 1),
                };
                if ui.selectable_label(selected, text).clicked() {
                    sim.world.player.selected_hotbar = slot_idx;
                    if let Some(k) = item_opt {
                        control.tool_mode = if k == ItemKind::BeltConveyor {
                            ToolMode::BeltSpline
                        } else if k == ItemKind::Inserter {
                            ToolMode::InserterLink
                        } else if BuildingKind::from_item(k).is_some() {
                            ToolMode::BuildSelected
                        } else {
                            ToolMode::HarvestOrCombat
                        };
                    }
                }
            }
        });
    });
}

fn draw_inventory_and_crafting_window(
    ctx: &egui::Context,
    sim: &mut SimWorldRes,
    ui_state: &mut UiOverlayState,
) {
    let mut open = ui_state.show_inventory;
    egui::Window::new("Inventory & Industrial Crafting [Tab]")
        .open(&mut open)
        .default_width(780.0)
        .show(ctx, |ui| {
            ui.columns(2, |cols| {
                // Left column: Dense Factorio-style 6x6 slot inventory grid.
                cols[0].horizontal(|ui| {
                    ui.heading("Inventory Grid");
                    if ui.button("Sort").clicked() {
                        sim.world.player.inventory.sort_and_compact();
                    }
                    if ui.button("Clear Selection").clicked() {
                        ui_state.selected_player_slot = None;
                    }
                });
                cols[0].small("Click slot to move/swap | Right-click to split/toggle filter | Assign selected item to hotbar 1..9 below");

                let slot_count = sim.world.player.inventory.slots.len();
                egui::Grid::new("player_inv_grid")
                    .spacing([4.0, 4.0])
                    .show(&mut cols[0], |ui| {
                        for idx in 0..slot_count {
                            let slot = sim.world.player.inventory.slots[idx];
                            let is_sel = ui_state.selected_player_slot == Some(idx);
                            let label = match (slot.stack, slot.filter) {
                                (Some(st), Some(_)) => format!("*{} x{}", st.kind.meta().short_code, st.count),
                                (Some(st), None) => format!("{} x{}", st.kind.meta().short_code, st.count),
                                (None, Some(f)) => format!("[{}]", f.meta().short_code),
                                (None, None) => "---".to_string(),
                            };
                            let fill = if is_sel {
                                egui::Color32::from_rgb(76, 118, 178)
                            } else if let Some(st) = slot.stack {
                                let [r, g, b] = st.kind.meta().color_rgb;
                                egui::Color32::from_rgb(r / 3 + 28, g / 3 + 28, b / 3 + 28)
                            } else {
                                egui::Color32::from_rgb(34, 36, 42)
                            };
                            let btn = egui::Button::new(label)
                                .min_size(egui::vec2(76.0, 34.0))
                                .fill(fill);
                            let resp = ui.add(btn);
                            if resp.clicked() {
                                if let Some(from_idx) = ui_state.selected_player_slot.take() {
                                    if from_idx != idx {
                                        let mut temp = Inventory::new(1);
                                        temp.slots[0] = sim.world.player.inventory.slots[idx];
                                        if sim.world.player.inventory.move_between_slots(from_idx, &mut temp, 0, false) {
                                            sim.world.player.inventory.slots[idx] = temp.slots[0];
                                        }
                                    }
                                } else {
                                    ui_state.selected_player_slot = Some(idx);
                                }
                            } else if resp.secondary_clicked() {
                                if let Some(st) = slot.stack {
                                    let next_filter = if slot.filter.is_some() { None } else { Some(st.kind) };
                                    let _ = sim.world.player.inventory.set_filter(idx, next_filter);
                                } else if slot.filter.is_some() {
                                    let _ = sim.world.player.inventory.set_filter(idx, None);
                                }
                            }
                            if (idx + 1) % 6 == 0 {
                                ui.end_row();
                            }
                        }
                    });

                if let Some(sel_idx) = ui_state.selected_player_slot
                    && let Some(st) = sim.world.player.inventory.slots.get(sel_idx).and_then(|s| s.stack)
                {
                    cols[0].separator();
                    cols[0].horizontal_wrapped(|ui| {
                        ui.label(format!("Bind {} to Hotbar:", st.kind.meta().name));
                        for hb in 0..9 {
                            if ui.small_button(format!("{}", hb + 1)).clicked() {
                                sim.world.player.hotbar[hb] = Some(st.kind);
                            }
                        }
                    });
                }

                // Right column: Hand-crafting tree & active queue.
                cols[1].heading("Crafting Tree");
                cols[1].horizontal_wrapped(|ui| {
                    let cats = [
                        (0, "All"),
                        (1, "Logistics"),
                        (2, "Production"),
                        (3, "Power"),
                        (4, "Defense/Orbital"),
                    ];
                    for (ci, name) in cats {
                        if ui
                            .selectable_label(ui_state.selected_craft_category == ci, name)
                            .clicked()
                        {
                            ui_state.selected_craft_category = ci;
                        }
                    }
                });

                egui::ScrollArea::vertical()
                    .max_height(260.0)
                    .show(&mut cols[1], |ui| {
                        for recipe in RECIPES {
                            if recipe.machine != MachineClass::HandAndAssembler {
                                continue;
                            }
                            let out_cat = recipe.outputs[0].0.meta().category;
                            let show = match ui_state.selected_craft_category {
                                1 => out_cat == ItemCategory::Logistics,
                                2 => out_cat == ItemCategory::Production || out_cat == ItemCategory::Processed,
                                3 => out_cat == ItemCategory::Power,
                                4 => out_cat == ItemCategory::Defense || out_cat == ItemCategory::Orbital,
                                _ => true,
                            };
                            if !show {
                                continue;
                            }
                            let can_craft = sim.world.player.inventory.contains_all(recipe.inputs);
                            let ing_text: Vec<String> = recipe
                                .inputs
                                .iter()
                                .map(|&(k, a)| format!("{}x{}", a, k.meta().short_code))
                                .collect();
                            ui.horizontal(|ui| {
                                let btn_text = format!("{} [{}]", recipe.name, ing_text.join(", "));
                                if ui.add_enabled(can_craft, egui::Button::new(btn_text)).clicked() {
                                    let _ = sim.world.player.crafting_queue.enqueue(
                                        recipe.id,
                                        1,
                                        &mut sim.world.player.inventory,
                                    );
                                }
                                if ui.add_enabled(can_craft, egui::Button::new("x5")).clicked() {
                                    let _ = sim.world.player.crafting_queue.enqueue(
                                        recipe.id,
                                        5,
                                        &mut sim.world.player.inventory,
                                    );
                                }
                            });
                        }
                    });

                cols[1].separator();
                cols[1].strong("Crafting Queue");
                let mut cancel_idx = None;
                for (qi, ord) in sim.world.player.crafting_queue.orders.iter().enumerate() {
                    let rec = ord.recipe_id.get();
                    let pct = (ord.elapsed_s / rec.craft_time_s.max(0.01)).clamp(0.0, 1.0);
                    cols[1].horizontal(|ui| {
                        ui.label(format!("{} x{} ({:.0}%)", rec.name, ord.remaining_count, pct * 100.0));
                        if ui.small_button("Cancel").clicked() {
                            cancel_idx = Some(qi);
                        }
                    });
                }
                if let Some(idx) = cancel_idx {
                    sim.world
                        .player
                        .crafting_queue
                        .cancel(idx, &mut sim.world.player.inventory);
                }
            });
        });
    ui_state.show_inventory = open;
}

fn draw_machine_inspector_window(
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

    egui::Window::new(format!("{:?} #{}", b_snapshot.kind, building_id))
        .open(&mut open)
        .default_width(420.0)
        .show(ctx, |ui| {
            let status_txt = match b_snapshot.status {
                MachineStatus::Running => "RUNNING (Green LED)",
                MachineStatus::InputStarved => "INPUT STARVED (Amber LED)",
                MachineStatus::OutputBlocked => "OUTPUT BLOCKED (Amber LED)",
                MachineStatus::Unpowered => "UNPOWERED (Red LED)",
                MachineStatus::Idle => "IDLE (Blue LED)",
            };
            ui.horizontal(|ui| {
                ui.strong(format!("Status: {status_txt}"));
                ui.separator();
                ui.label(format!("HP: {:.0}/{:.0}", b_snapshot.hp, b_snapshot.max_hp));
            });

            // Recipe selector for Smelters & Assemblers.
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
                            BuildingKind::Assembler => {
                                matches!(
                                    rec.machine,
                                    MachineClass::HandAndAssembler | MachineClass::AssemblerOnly
                                )
                            }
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

            // Rocket Silo launch control & payload assembly.
            if b_snapshot.kind == BuildingKind::RocketSilo {
                ui.separator();
                ui.heading("Orbital Launch Complex");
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

            // Quick-transfer buttons between player inventory & machine buffers.
            ui.separator();
            ui.strong("Input / Fuel / Output Buffers");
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
                if ui.button("Take All Outputs -> Player").clicked()
                    && let Some(b_mut) = sim.world.factory.get_building_mut(building_id)
                {
                    for idx in 0..b_mut.output_inv.slots.len() {
                        let _ = b_mut
                            .output_inv
                            .quick_transfer_slot(idx, &mut sim.world.player.inventory);
                    }
                }
                if let Some(rec_id) = b_snapshot.selected_recipe
                    && ui.button("Insert Recipe Inputs x5").clicked()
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

            // Show current machine inventory slots.
            ui.horizontal_wrapped(|ui| {
                for slot in &b_snapshot.input_inv.slots {
                    if let Some(st) = slot.stack {
                        ui.label(format!("IN: {} x{}", st.kind.meta().short_code, st.count));
                    }
                }
                for slot in &b_snapshot.output_inv.slots {
                    if let Some(st) = slot.stack {
                        ui.label(format!("OUT: {} x{}", st.kind.meta().short_code, st.count));
                    }
                }
            });
        });

    if !open {
        ui_state.inspected_building_id = None;
    }
    let _ = RecipeId::SmeltIron;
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

fn draw_logistics_and_orbital_dashboard(
    ctx: &egui::Context,
    sim: &SimWorldRes,
    control: &mut PlayerControlState,
    ui_state: &mut UiOverlayState,
) {
    let mut open = ui_state.show_logistics_dashboard;
    let world = &sim.world;

    egui::Window::new("Logistics, Sensory Aggro & Orbital Telemetry [L]")
        .open(&mut open)
        .default_width(640.0)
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

fn draw_controls_help_window(ctx: &egui::Context, ui_state: &mut UiOverlayState) {
    let mut open = ui_state.show_controls_help;
    egui::Window::new("Planetory Controls [F1]")
        .open(&mut open)
        .show(ctx, |ui| {
            ui.label("WASD: Walk across spherical surface | Shift: Sprint | Space: Jetpack boost");
            ui.label(
                "Right-Mouse Drag or M: Rotate Camera Look | Scroll Wheel: Zoom Surface -> Orbit",
            );
            ui.label("1..9: Select Hotbar | R: Rotate Building | G: Toggle Smart Alignment Snap");
            ui.label("Left Click: Mine/Attack or Place Building / Spline Endpoint");
            ui.label("E: Inspect Building / Rocket Launch Complex");
            ui.label("Tab / I: Inventory & Crafting Tree | L: Logistics & Orbital Telemetry");
            ui.label("V: Toggle Rocket Follow Camera | F5 / F9: Sparse Zstd+Rkyv Save / Load");
        });
    ui_state.show_controls_help = open;
}
