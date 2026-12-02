//! Centered Minecraft-inspired `'E'` Inventory (left) & Crafting Menu (right).

use bevy_egui::egui::{
    self, Align2, Color32, CornerRadius, FontId, Margin, Rect, Stroke, Vec2, pos2, vec2,
};
use planetory_sim::{Inventory, ItemCategory, ItemKind, MachineClass, RECIPES, Recipe};

use super::icons::draw_item_icon;
use super::slots::{
    CRAFT_SLOT_SIZE, HOTBAR_KEY_LABELS, INV_SLOT_SIZE, SlotVisual, attach_item_tooltip,
    draw_minecraft_slot, format_slot_count,
};
use crate::game::state::{SimWorldRes, UiOverlayState};

const CRAFT_CATEGORIES: [(usize, &str); 7] = [
    (0, "All"),
    (1, "Ready"),
    (2, "Parts"),
    (3, "Logistics"),
    (4, "Factory"),
    (5, "Power"),
    (6, "Space"),
];

/// Returns all hand-craftable recipes matching category filter `cat_idx`,
/// placing recipes with all ingredients available first so craftables stand out immediately.
#[must_use]
pub fn filtered_hand_recipes(
    inv: &Inventory,
    cat_idx: usize,
    ready_only: bool,
) -> Vec<&'static Recipe> {
    let mut ready = Vec::new();
    let mut missing = Vec::new();

    for recipe in RECIPES {
        if recipe.machine != MachineClass::HandAndAssembler {
            continue;
        }
        let out_cat = recipe.outputs[0].0.meta().category;
        let matches_cat = match cat_idx {
            1 => true,
            2 => out_cat == ItemCategory::Processed,
            3 => out_cat == ItemCategory::Logistics,
            4 => out_cat == ItemCategory::Production,
            5 => out_cat == ItemCategory::Power,
            6 => out_cat == ItemCategory::Defense || out_cat == ItemCategory::Orbital,
            _ => true,
        };
        if !matches_cat {
            continue;
        }
        let can_craft = inv.contains_all(recipe.inputs);
        if (ready_only || cat_idx == 1) && !can_craft {
            continue;
        }
        if can_craft {
            ready.push(recipe);
        } else {
            missing.push(recipe);
        }
    }

    ready.extend(missing);
    ready
}

/// Draws the centered `'E'` Inventory (Left) + Crafting Menu (Right) overlay.
pub fn draw_e_inventory_crafting_menu(
    ctx: &egui::Context,
    sim: &mut SimWorldRes,
    ui_state: &mut UiOverlayState,
) {
    let screen = ctx.content_rect();

    // Soft full-screen dimmed backdrop behind the centered E menu.
    egui::Area::new(egui::Id::new("planetory_e_backdrop"))
        .fixed_pos(screen.min)
        .order(egui::Order::Middle)
        .interactable(false)
        .fade_in(false)
        .show(ctx, |ui| {
            let (bg_rect, _) = ui.allocate_exact_size(screen.size(), egui::Sense::empty());
            ui.painter().rect_filled(
                bg_rect,
                CornerRadius::ZERO,
                Color32::from_rgba_unmultiplied(8, 10, 14, 150),
            );
        });

    let panel_width = (screen.width() - 32.0).clamp(520.0, 920.0);

    egui::Area::new(egui::Id::new("planetory_e_menu"))
        .anchor(Align2::CENTER_CENTER, Vec2::ZERO)
        .order(egui::Order::Foreground)
        .fade_in(false)
        .show(ctx, |ui| {
            egui::Frame::new()
                .fill(Color32::from_rgb(24, 27, 34))
                .stroke(Stroke::new(2.0, Color32::from_rgb(66, 74, 92)))
                .corner_radius(CornerRadius::same(6))
                .inner_margin(Margin::same(14))
                .show(ui, |ui| {
                    ui.set_width(panel_width);

                    // Top bar with clean title and [E / Esc] close action.
                    ui.horizontal(|ui| {
                        ui.label(
                            egui::RichText::new("INVENTORY & CRAFTING")
                                .size(16.0)
                                .strong()
                                .color(Color32::from_rgb(238, 242, 248)),
                        );
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            if ui.button("Close [E / Esc]").clicked() {
                                ui_state.show_inventory = false;
                                ui_state.selected_player_slot = None;
                            }
                            if let Some(sel) = ui_state.selected_player_slot
                                && ui.small_button("Release Held").clicked()
                            {
                                let _ = sel;
                                ui_state.selected_player_slot = None;
                            }
                        });
                    });
                    ui.add_space(6.0);
                    ui.separator();
                    ui.add_space(8.0);

                    // Balanced dual-column layout: Left = Player Inventory, Right = Crafting Menu.
                    ui.columns(2, |cols| {
                        draw_left_inventory_pane(&mut cols[0], sim, ui_state);
                        draw_right_crafting_pane(&mut cols[1], sim, ui_state);
                    });
                });
        });

    // Draw floating cursor preview for the currently picked-up inventory stack.
    if let Some(sel_idx) = ui_state.selected_player_slot
        && let Some(st) = sim
            .world
            .player
            .inventory
            .slots
            .get(sel_idx)
            .and_then(|s| s.stack)
        && let Some(ptr) = ctx.pointer_latest_pos()
    {
        let painter = ctx.layer_painter(egui::LayerId::new(
            egui::Order::Tooltip,
            egui::Id::new("held_cursor_item"),
        ));
        let float_rect = Rect::from_center_size(ptr + vec2(18.0, 18.0), Vec2::splat(38.0));
        painter.rect_filled(
            float_rect,
            CornerRadius::same(4),
            Color32::from_rgba_unmultiplied(28, 32, 42, 225),
        );
        painter.rect_stroke(
            float_rect,
            CornerRadius::same(4),
            Stroke::new(1.5, Color32::from_rgb(255, 206, 90)),
            egui::StrokeKind::Inside,
        );
        draw_item_icon(&painter, float_rect.shrink(5.0), st.kind, false);
        painter.text(
            float_rect.right_bottom() - vec2(3.0, 1.0),
            Align2::RIGHT_BOTTOM,
            format_slot_count(st.count),
            FontId::proportional(11.5),
            Color32::WHITE,
        );
    }
}

fn draw_left_inventory_pane(
    ui: &mut egui::Ui,
    sim: &mut SimWorldRes,
    ui_state: &mut UiOverlayState,
) {
    let slot_count = sim.world.player.inventory.slots.len();
    let used_slots = sim
        .world
        .player
        .inventory
        .slots
        .iter()
        .filter(|s| s.stack.is_some())
        .count();

    ui.horizontal(|ui| {
        ui.strong(
            egui::RichText::new("PLAYER INVENTORY")
                .size(13.5)
                .color(Color32::from_rgb(232, 212, 140)),
        );
        ui.label(
            egui::RichText::new(format!("{used_slots}/{slot_count}"))
                .small()
                .color(Color32::from_rgb(154, 166, 186)),
        );
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            if ui.small_button("Sort").clicked() {
                sim.world.player.inventory.sort_and_compact();
                ui_state.selected_player_slot = None;
            }
        });
    });
    ui.label(
        egui::RichText::new(
            "L-Click: Move/Swap · R-Click: Split Half · Shift+Click: Bind Hotbar · Ctrl+R: Filter",
        )
        .small()
        .color(Color32::from_rgb(142, 154, 174)),
    );
    ui.add_space(6.0);

    let shift_held = ui.input(|i| i.modifiers.shift);
    let ctrl_held = ui.input(|i| i.modifiers.ctrl);

    // Minecraft 9x4 grid (3 rows main bag + gap + 1 bottom row).
    egui::Frame::new()
        .fill(Color32::from_rgb(19, 21, 27))
        .stroke(Stroke::new(1.0, Color32::from_rgb(48, 54, 68)))
        .corner_radius(CornerRadius::same(4))
        .inner_margin(Margin::same(6))
        .show(ui, |ui| {
            ui.spacing_mut().item_spacing = vec2(3.0, 3.0);
            for row in 0..4 {
                if row == 3 {
                    ui.add_space(4.0);
                }
                ui.horizontal(|ui| {
                    for col in 0..9 {
                        let idx = row * 9 + col;
                        if idx >= slot_count {
                            break;
                        }
                        let slot = sim.world.player.inventory.slots[idx];
                        let is_sel = ui_state.selected_player_slot == Some(idx);

                        let resp = draw_minecraft_slot(
                            ui,
                            ("player_inv_slot", idx),
                            INV_SLOT_SIZE,
                            SlotVisual {
                                item: slot.stack.map(|s| s.kind),
                                count: slot.stack.map(|s| s.count),
                                hotkey_badge: None,
                                filter: slot.filter,
                                selected: is_sel,
                                craftable: None,
                                count_prefix: "",
                                dimmed: false,
                            },
                        );

                        if resp.clicked() {
                            if shift_held && let Some(st) = slot.stack {
                                bind_item_to_hotbar(
                                    &mut sim.world.player.hotbar,
                                    sim.world.player.selected_hotbar,
                                    st.kind,
                                );
                            } else if let Some(from_idx) = ui_state.selected_player_slot {
                                if from_idx == idx {
                                    ui_state.selected_player_slot = None;
                                } else {
                                    move_or_swap_slots(
                                        &mut sim.world.player.inventory,
                                        from_idx,
                                        idx,
                                        false,
                                    );
                                    ui_state.selected_player_slot = None;
                                }
                            } else if slot.stack.is_some() {
                                ui_state.selected_player_slot = Some(idx);
                            }
                        } else if resp.secondary_clicked() {
                            if ctrl_held {
                                toggle_slot_filter(&mut sim.world.player.inventory, idx);
                            } else if let Some(from_idx) = ui_state.selected_player_slot {
                                if from_idx != idx {
                                    move_or_swap_slots(
                                        &mut sim.world.player.inventory,
                                        from_idx,
                                        idx,
                                        true,
                                    );
                                    if sim.world.player.inventory.slots[from_idx].stack.is_none() {
                                        ui_state.selected_player_slot = None;
                                    }
                                }
                            } else if slot.stack.is_some() {
                                // Split half into an empty slot immediately if one is free.
                                if let Some(empty_idx) =
                                    find_first_empty_unfiltered_slot(&sim.world.player.inventory)
                                {
                                    move_or_swap_slots(
                                        &mut sim.world.player.inventory,
                                        idx,
                                        empty_idx,
                                        true,
                                    );
                                }
                            } else if slot.filter.is_some() {
                                let _ = sim.world.player.inventory.set_filter(idx, None);
                            }
                        }

                        if let Some(st) = slot.stack {
                            let _ = attach_item_tooltip(
                                resp,
                                st.kind,
                                Some(st.count),
                                Some("Shift+Click: Bind to hotbar · Press 1..9 while selected"),
                            );
                        } else if let Some(f) = slot.filter {
                            let _ = attach_item_tooltip(
                                resp,
                                f,
                                Some(0),
                                Some("Filtered slot · Ctrl+R-Click to clear filter"),
                            );
                        }
                    }
                });
            }
        });

    ui.add_space(8.0);

    // Hotbar loadout bar aligned cleanly underneath the 9 inventory columns.
    ui.horizontal(|ui| {
        ui.strong(
            egui::RichText::new("HOTBAR LOADOUT [1–9]")
                .small()
                .color(Color32::from_rgb(186, 198, 218)),
        );
        ui.label(
            egui::RichText::new("Click with held item to bind · R-Click to clear")
                .small()
                .color(Color32::from_rgb(132, 144, 164)),
        );
    });
    ui.add_space(3.0);

    egui::Frame::new()
        .fill(Color32::from_rgb(18, 20, 26))
        .stroke(Stroke::new(1.0, Color32::from_rgb(48, 54, 68)))
        .corner_radius(CornerRadius::same(4))
        .inner_margin(Margin::same(6))
        .show(ui, |ui| {
            ui.spacing_mut().item_spacing.x = 3.0;
            ui.horizontal(|ui| {
                for (hb, &badge) in HOTBAR_KEY_LABELS.iter().enumerate() {
                    let hb_item = sim.world.player.hotbar[hb];
                    let hb_count = hb_item.map(|k| sim.world.player.inventory.count_of(k));
                    let is_active = sim.world.player.selected_hotbar == hb;

                    let resp = draw_minecraft_slot(
                        ui,
                        ("inv_hotbar_bind", hb),
                        INV_SLOT_SIZE,
                        SlotVisual {
                            item: hb_item,
                            count: hb_count,
                            hotkey_badge: Some(badge),
                            filter: None,
                            selected: is_active,
                            craftable: None,
                            count_prefix: "",
                            dimmed: hb_count == Some(0),
                        },
                    );

                    if resp.clicked() {
                        if let Some(sel_idx) = ui_state.selected_player_slot
                            && let Some(st) = sim
                                .world
                                .player
                                .inventory
                                .slots
                                .get(sel_idx)
                                .and_then(|s| s.stack)
                        {
                            sim.world.player.hotbar[hb] = Some(st.kind);
                            ui_state.selected_player_slot = None;
                        } else {
                            sim.world.player.selected_hotbar = hb;
                        }
                    } else if resp.secondary_clicked() {
                        sim.world.player.hotbar[hb] = None;
                    }

                    if let Some(k) = hb_item {
                        let _ = attach_item_tooltip(
                            resp,
                            k,
                            hb_count,
                            Some("R-Click to unbind hotbar slot"),
                        );
                    }
                }
            });
        });
}

fn draw_right_crafting_pane(
    ui: &mut egui::Ui,
    sim: &mut SimWorldRes,
    ui_state: &mut UiOverlayState,
) {
    let all_hand = filtered_hand_recipes(&sim.world.player.inventory, 0, false);
    let ready_count = all_hand
        .iter()
        .filter(|r| sim.world.player.inventory.contains_all(r.inputs))
        .count();

    ui.horizontal(|ui| {
        ui.strong(
            egui::RichText::new("CRAFTING")
                .size(13.5)
                .color(Color32::from_rgb(138, 224, 168)),
        );
        ui.label(
            egui::RichText::new(format!("{ready_count}/{} ready", all_hand.len()))
                .small()
                .color(Color32::from_rgb(154, 166, 186)),
        );
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            ui.checkbox(&mut ui_state.craft_ready_only, "Craftable Only");
        });
    });

    ui.horizontal_wrapped(|ui| {
        ui.spacing_mut().item_spacing = vec2(4.0, 4.0);
        for (ci, label) in CRAFT_CATEGORIES {
            if ui
                .selectable_label(ui_state.selected_craft_category == ci, label)
                .clicked()
            {
                ui_state.selected_craft_category = ci;
            }
        }
    });
    ui.add_space(4.0);

    let recipes = filtered_hand_recipes(
        &sim.world.player.inventory,
        ui_state.selected_craft_category,
        ui_state.craft_ready_only,
    );
    let shift_held = ui.input(|i| i.modifiers.shift);
    let mut hovered_recipe: Option<&'static Recipe> = None;

    // Square Minecraft-style craftable item grid (7 columns).
    egui::Frame::new()
        .fill(Color32::from_rgb(19, 21, 27))
        .stroke(Stroke::new(1.0, Color32::from_rgb(48, 54, 68)))
        .corner_radius(CornerRadius::same(4))
        .inner_margin(Margin::same(6))
        .show(ui, |ui| {
            egui::ScrollArea::vertical()
                .id_salt("crafting_grid_scroll")
                .max_height(216.0)
                .show(ui, |ui| {
                    if recipes.is_empty() {
                        ui.centered_and_justified(|ui| {
                            ui.label(
                                egui::RichText::new("No matching craftable recipes.")
                                    .color(Color32::from_rgb(150, 160, 178)),
                            );
                        });
                        return;
                    }
                    ui.spacing_mut().item_spacing = vec2(4.0, 4.0);
                    for chunk in recipes.chunks(7) {
                        ui.horizontal(|ui| {
                            for &rec in chunk {
                                let (out_kind, out_qty) = rec.outputs[0];
                                let can_craft = sim.world.player.inventory.contains_all(rec.inputs);
                                let is_selected = ui_state.selected_recipe == Some(rec.id);

                                let resp = draw_minecraft_slot(
                                    ui,
                                    ("craft_recipe_tile", rec.id as u16),
                                    CRAFT_SLOT_SIZE,
                                    SlotVisual {
                                        item: Some(out_kind),
                                        count: (out_qty > 1).then_some(out_qty),
                                        hotkey_badge: None,
                                        filter: None,
                                        selected: is_selected,
                                        craftable: Some(can_craft),
                                        count_prefix: "x",
                                        dimmed: !can_craft,
                                    },
                                );

                                if resp.hovered() {
                                    hovered_recipe = Some(rec);
                                }
                                if resp.clicked() {
                                    ui_state.selected_recipe = Some(rec.id);
                                    if can_craft {
                                        let batch = if shift_held { 5 } else { 1 };
                                        let _ = sim.world.player.crafting_queue.enqueue(
                                            rec.id,
                                            batch,
                                            &mut sim.world.player.inventory,
                                        );
                                    }
                                } else if resp.secondary_clicked() {
                                    ui_state.selected_recipe = Some(rec.id);
                                    if can_craft {
                                        let _ = sim.world.player.crafting_queue.enqueue(
                                            rec.id,
                                            5,
                                            &mut sim.world.player.inventory,
                                        );
                                    }
                                }

                                let _ =
                                    attach_recipe_tooltip(resp, rec, &sim.world.player.inventory);
                            }
                        });
                    }
                });
        });

    ui.add_space(6.0);

    // Selected / Hovered recipe detail card with clear ingredient chips & Craft 1 / x5 actions.
    let active_recipe = hovered_recipe
        .or_else(|| {
            ui_state.selected_recipe.and_then(|id| {
                recipes
                    .iter()
                    .copied()
                    .find(|r| r.id == id)
                    .or(Some(id.get()))
            })
        })
        .or_else(|| recipes.first().copied())
        .or_else(|| all_hand.first().copied());

    if let Some(rec) = active_recipe {
        let can_1 = sim.world.player.inventory.contains_all(rec.inputs);
        let inputs_x5: Vec<(ItemKind, u32)> = rec.inputs.iter().map(|&(k, a)| (k, a * 5)).collect();
        let can_5 = sim.world.player.inventory.contains_all(&inputs_x5);
        let (out_kind, out_amt) = rec.outputs[0];

        egui::Frame::new()
            .fill(Color32::from_rgb(20, 23, 30))
            .stroke(Stroke::new(1.0, Color32::from_rgb(54, 62, 78)))
            .corner_radius(CornerRadius::same(4))
            .inner_margin(Margin::same(8))
            .show(ui, |ui| {
                ui.horizontal(|ui| {
                    let _ = draw_minecraft_slot(
                        ui,
                        ("recipe_preview", rec.id as u16),
                        40.0,
                        SlotVisual {
                            item: Some(out_kind),
                            count: (out_amt > 1).then_some(out_amt),
                            craftable: Some(can_1),
                            count_prefix: "x",
                            ..Default::default()
                        },
                    );
                    ui.vertical(|ui| {
                        ui.horizontal(|ui| {
                            ui.strong(egui::RichText::new(rec.name).color(Color32::WHITE));
                            ui.label(
                                egui::RichText::new(format!("({:.1}s)", rec.craft_time_s))
                                    .small()
                                    .color(Color32::from_rgb(154, 166, 186)),
                            );
                        });
                        ui.horizontal_wrapped(|ui| {
                            for &(ing, need) in rec.inputs {
                                let have = sim.world.player.inventory.count_of(ing);
                                let ok = have >= need;
                                let col = if ok {
                                    Color32::from_rgb(112, 224, 152)
                                } else {
                                    Color32::from_rgb(238, 118, 112)
                                };
                                ui.label(
                                    egui::RichText::new(format!(
                                        "{} {have}/{need}",
                                        ing.meta().short_code
                                    ))
                                    .small()
                                    .color(col),
                                );
                            }
                        });
                    });

                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if ui
                            .add_enabled(can_5, egui::Button::new("Craft x5"))
                            .clicked()
                        {
                            let _ = sim.world.player.crafting_queue.enqueue(
                                rec.id,
                                5,
                                &mut sim.world.player.inventory,
                            );
                        }
                        if ui.add_enabled(can_1, egui::Button::new("Craft")).clicked() {
                            let _ = sim.world.player.crafting_queue.enqueue(
                                rec.id,
                                1,
                                &mut sim.world.player.inventory,
                            );
                        }
                    });
                });
            });
    }

    ui.add_space(6.0);

    // Compact Crafting Queue strip showing active queue & click-to-cancel.
    ui.strong(
        egui::RichText::new("CRAFTING QUEUE")
            .small()
            .color(Color32::from_rgb(186, 198, 218)),
    );
    let mut cancel_idx = None;
    if sim.world.player.crafting_queue.orders.is_empty() {
        ui.label(
            egui::RichText::new("Idle — click any highlighted recipe tile above to craft")
                .small()
                .color(Color32::from_rgb(130, 140, 160)),
        );
    } else {
        ui.horizontal_wrapped(|ui| {
            ui.spacing_mut().item_spacing = vec2(4.0, 4.0);
            for (qi, ord) in sim.world.player.crafting_queue.orders.iter().enumerate() {
                let rec = ord.recipe_id.get();
                let pct = (ord.elapsed_s / rec.craft_time_s.max(0.01)).clamp(0.0, 1.0);
                let out_kind = rec.outputs[0].0;
                let resp = draw_minecraft_slot(
                    ui,
                    ("craft_queue_item", qi),
                    40.0,
                    SlotVisual {
                        item: Some(out_kind),
                        count: Some(ord.remaining_count),
                        craftable: Some(true),
                        ..Default::default()
                    },
                );
                // Progress underline bar across bottom of active head item.
                if qi == 0 {
                    let bar = Rect::from_min_size(
                        pos2(resp.rect.left() + 2.0, resp.rect.bottom() - 4.0),
                        vec2((resp.rect.width() - 4.0) * pct, 3.0),
                    );
                    ui.painter().rect_filled(
                        bar,
                        CornerRadius::ZERO,
                        Color32::from_rgb(92, 232, 146),
                    );
                }
                if resp.clicked() || resp.secondary_clicked() {
                    cancel_idx = Some(qi);
                }
                let _ = attach_item_tooltip(
                    resp,
                    out_kind,
                    Some(ord.remaining_count),
                    Some("Click to cancel & refund ingredients"),
                );
            }
        });
    }
    if let Some(idx) = cancel_idx {
        sim.world
            .player
            .crafting_queue
            .cancel(idx, &mut sim.world.player.inventory);
    }
}

fn attach_recipe_tooltip(
    resp: egui::Response,
    rec: &'static Recipe,
    inv: &Inventory,
) -> egui::Response {
    resp.on_hover_ui(|ui| {
        ui.set_max_width(240.0);
        ui.strong(egui::RichText::new(rec.name).color(Color32::WHITE));
        ui.label(
            egui::RichText::new(format!(
                "Yield: {}x {} · {:.1}s",
                rec.outputs[0].1,
                rec.outputs[0].0.meta().name,
                rec.craft_time_s
            ))
            .small()
            .color(Color32::from_rgb(168, 182, 204)),
        );
        ui.separator();
        for &(ing, need) in rec.inputs {
            let have = inv.count_of(ing);
            let ok = have >= need;
            let col = if ok {
                Color32::from_rgb(112, 224, 152)
            } else {
                Color32::from_rgb(238, 118, 112)
            };
            ui.label(
                egui::RichText::new(format!("{} : {have} / {need}", ing.meta().name))
                    .small()
                    .color(col),
            );
        }
        ui.label(
            egui::RichText::new("Click: Craft 1 · Shift/R-Click: Craft x5")
                .small()
                .color(Color32::from_rgb(130, 188, 240)),
        );
    })
}

fn move_or_swap_slots(inv: &mut Inventory, from_idx: usize, to_idx: usize, half_only: bool) {
    if from_idx >= inv.slots.len() || to_idx >= inv.slots.len() || from_idx == to_idx {
        return;
    }
    let mut temp = Inventory::new(1);
    temp.slots[0] = inv.slots[to_idx];
    if inv.move_between_slots(from_idx, &mut temp, 0, half_only) {
        inv.slots[to_idx] = temp.slots[0];
    }
}

fn toggle_slot_filter(inv: &mut Inventory, idx: usize) {
    let Some(slot) = inv.slots.get(idx).copied() else {
        return;
    };
    if let Some(st) = slot.stack {
        let next = if slot.filter.is_some() {
            None
        } else {
            Some(st.kind)
        };
        let _ = inv.set_filter(idx, next);
    } else if slot.filter.is_some() {
        let _ = inv.set_filter(idx, None);
    }
}

fn find_first_empty_unfiltered_slot(inv: &Inventory) -> Option<usize> {
    inv.slots
        .iter()
        .position(|s| s.stack.is_none() && s.filter.is_none())
}

fn bind_item_to_hotbar(hotbar: &mut [Option<ItemKind>; 9], active_slot: usize, kind: ItemKind) {
    if let Some(existing) = hotbar.iter().position(|&h| h == Some(kind)) {
        let _ = existing;
        return;
    }
    if hotbar.get(active_slot).copied().flatten().is_none() {
        hotbar[active_slot] = Some(kind);
    } else if let Some(empty) = hotbar.iter().position(|h| h.is_none()) {
        hotbar[empty] = Some(kind);
    } else if let Some(slot) = hotbar.get_mut(active_slot) {
        *slot = Some(kind);
    }
}
