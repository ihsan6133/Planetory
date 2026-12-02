//! Minimalist floating HUD pills, center-screen crosshair, and Minecraft-style 9-slot hotbar.

use bevy::prelude::*;
use bevy_egui::egui::{
    self, Align2, Color32, CornerRadius, FontId, Margin, Rect, Stroke, pos2, vec2,
};
use planetory_sim::AlertLevel;

use super::slots::{
    HOTBAR_KEY_LABELS, HOTBAR_SLOT_SIZE, SlotVisual, attach_item_tooltip, draw_minecraft_slot,
};
use crate::game::{
    player_camera::tool_mode_for_hotbar_item,
    state::{
        CameraViewMode, PlayerControlState, SimWorldRes, SparsePersistenceMsg, ToolMode,
        UiOverlayState,
    },
};

/// Draws the centered `+` reticle during active gameplay (and optional aimed building prompt).
pub fn draw_crosshair(
    ctx: &egui::Context,
    sim: &SimWorldRes,
    control: &PlayerControlState,
    ui_state: &UiOverlayState,
) {
    if ui_state.show_inventory
        || ui_state.show_logistics_dashboard
        || ui_state.show_controls_help
        || ui_state.inspected_building_id.is_some()
    {
        return;
    }

    egui::Area::new(egui::Id::new("planetory_crosshair"))
        .anchor(Align2::CENTER_CENTER, egui::Vec2::ZERO)
        .order(egui::Order::Middle)
        .interactable(false)
        .sense(egui::Sense::empty())
        .fade_in(false)
        .show(ctx, |ui| {
            let (rect, _) = ui.allocate_exact_size(vec2(24.0, 24.0), egui::Sense::empty());
            let center = rect.center().round();
            let painter = ui.painter().with_clip_rect(ctx.content_rect());

            let gap = 2.5_f32;
            let arm = 9.0_f32;
            let outline_stroke = Stroke::new(4.0, Color32::from_rgba_unmultiplied(12, 14, 18, 200));
            let inner_stroke =
                Stroke::new(2.0, Color32::from_rgba_unmultiplied(248, 250, 255, 235));

            let arms = [
                [
                    pos2(center.x - arm, center.y),
                    pos2(center.x - gap, center.y),
                ],
                [
                    pos2(center.x + gap, center.y),
                    pos2(center.x + arm, center.y),
                ],
                [
                    pos2(center.x, center.y - arm),
                    pos2(center.x, center.y - gap),
                ],
                [
                    pos2(center.x, center.y + gap),
                    pos2(center.x, center.y + arm),
                ],
            ];

            for seg in arms {
                painter.line_segment(seg, outline_stroke);
            }
            for seg in arms {
                painter.line_segment(seg, inner_stroke);
            }
            painter.circle_filled(
                center,
                1.3,
                Color32::from_rgba_unmultiplied(255, 255, 255, 220),
            );

            // Contextual crosshair caption when targeting an existing structure or finishing a spline.
            let prompt = if control.pending_start_dir.is_some() {
                Some("Click destination to finish belt spline".to_string())
            } else if let Some(bid) = control.pending_start_building {
                Some(format!("Click destination target to link from #{bid}"))
            } else if let Some(aim_dir) = control.aim_dir {
                sim.world
                    .factory
                    .find_nearest_building(aim_dir, 14.0, &sim.world.config)
                    .and_then(|bid| {
                        sim.world
                            .factory
                            .get_building(bid)
                            .map(|b| format!("[F] Inspect {:?} #{}", b.kind, bid))
                    })
            } else {
                None
            };

            if let Some(text) = prompt {
                let pos = center + vec2(0.0, 20.0);
                let galley = painter.layout_no_wrap(
                    text,
                    FontId::proportional(11.5),
                    Color32::from_rgb(236, 242, 252),
                );
                let pill_rect = Rect::from_center_size(
                    pos + vec2(0.0, galley.size().y * 0.5),
                    galley.size() + vec2(14.0, 6.0),
                );
                painter.rect_filled(
                    pill_rect,
                    CornerRadius::same(4),
                    Color32::from_rgba_unmultiplied(16, 19, 25, 180),
                );
                painter.galley(
                    pos2(pos.x - galley.size().x * 0.5, pos.y),
                    galley,
                    Color32::WHITE,
                );
            }
        });
}

/// Formats real-time FPS telemetry for the top-left HUD pill with readability color coding.
#[must_use]
pub fn format_hud_fps(fps: Option<f64>) -> (String, Color32) {
    match fps {
        Some(v) if v.is_finite() && v >= 0.0 => {
            let color = if v >= 55.0 {
                Color32::from_rgb(106, 224, 146)
            } else if v >= 30.0 {
                Color32::from_rgb(242, 192, 82)
            } else {
                Color32::from_rgb(242, 102, 92)
            };
            (format!("{v:.0} FPS"), color)
        }
        _ => ("-- FPS".to_string(), Color32::from_rgb(168, 178, 194)),
    }
}

/// Draws sleek floating corner HUD pills instead of wide default grey bars.
pub fn draw_hud_telemetry_and_actions(
    ctx: &egui::Context,
    sim: &SimWorldRes,
    control: &mut PlayerControlState,
    ui_state: &mut UiOverlayState,
    save_writer: &mut MessageWriter<SparsePersistenceMsg>,
    fps: Option<f64>,
) {
    let world = &sim.world;
    let alt = (world.player.pos.length() - world.config.radius).max(0.0);
    let sun_dot = world.player.dir.dot(world.sun_dir());
    let (day_label, day_color) = if sun_dot > 0.12 {
        ("DAY", Color32::from_rgb(252, 214, 112))
    } else if sun_dot > -0.15 {
        ("TWILIGHT", Color32::from_rgb(238, 152, 108))
    } else {
        ("NIGHT", Color32::from_rgb(138, 174, 238))
    };
    let hostile_count = world
        .natives
        .settlements
        .iter()
        .filter(|s| s.alert_level == AlertLevel::Hostile)
        .count();

    let hud_frame = egui::Frame::new()
        .fill(Color32::from_rgba_unmultiplied(18, 21, 28, 210))
        .stroke(Stroke::new(1.0, Color32::from_rgb(52, 58, 72)))
        .corner_radius(CornerRadius::same(5))
        .inner_margin(Margin::symmetric(10, 6));

    // Top-left vital telemetry pill (HP bar + Altitude/Sun/Power).
    egui::Area::new(egui::Id::new("planetory_top_left_hud"))
        .anchor(Align2::LEFT_TOP, vec2(12.0, 12.0))
        .order(egui::Order::Middle)
        .interactable(false)
        .fade_in(false)
        .show(ctx, |ui| {
            hud_frame.show(ui, |ui| {
                ui.horizontal(|ui| {
                    let hp_frac = (world.player.hp / world.player.max_hp.max(1.0)).clamp(0.0, 1.0);
                    let (bar_rect, _) =
                        ui.allocate_exact_size(vec2(96.0, 14.0), egui::Sense::empty());
                    let p = ui.painter();
                    p.rect_filled(
                        bar_rect,
                        CornerRadius::same(3),
                        Color32::from_rgb(28, 30, 38),
                    );
                    let fill_rect = Rect::from_min_size(
                        bar_rect.min + vec2(1.5, 1.5),
                        vec2((bar_rect.width() - 3.0) * hp_frac, bar_rect.height() - 3.0),
                    );
                    let hp_col = if hp_frac > 0.5 {
                        Color32::from_rgb(66, 198, 118)
                    } else if hp_frac > 0.25 {
                        Color32::from_rgb(232, 172, 62)
                    } else {
                        Color32::from_rgb(226, 76, 70)
                    };
                    p.rect_filled(fill_rect, CornerRadius::same(2), hp_col);
                    p.rect_stroke(
                        bar_rect,
                        CornerRadius::same(3),
                        Stroke::new(1.0, Color32::from_rgb(70, 78, 94)),
                        egui::StrokeKind::Inside,
                    );
                    p.text(
                        bar_rect.center(),
                        Align2::CENTER_CENTER,
                        format!("HP {:.0}/{:.0}", world.player.hp, world.player.max_hp),
                        FontId::proportional(10.5),
                        Color32::WHITE,
                    );

                    ui.separator();
                    ui.label(
                        egui::RichText::new(format!("{alt:>4.0}m · "))
                            .small()
                            .monospace()
                            .color(Color32::from_rgb(206, 214, 226)),
                    );
                    ui.label(
                        egui::RichText::new(day_label)
                            .small()
                            .strong()
                            .color(day_color),
                    );
                    ui.separator();
                    ui.label(
                        egui::RichText::new(format!(
                            "{:.1}/{:.1} MW",
                            sim.last_report.factory.total_power_supply_mw,
                            sim.last_report.factory.total_power_demand_mw,
                        ))
                        .small()
                        .monospace()
                        .color(Color32::from_rgb(164, 212, 244)),
                    );
                    if hostile_count > 0 || !world.natives.raiders.is_empty() {
                        ui.separator();
                        ui.label(
                            egui::RichText::new(format!("Raiders {}", world.natives.raiders.len()))
                                .small()
                                .color(Color32::from_rgb(240, 128, 108)),
                        );
                    }
                    if !world.orbital.satellites.is_empty() {
                        ui.separator();
                        ui.label(
                            egui::RichText::new(format!("Sats {}", world.orbital.satellites.len()))
                                .small()
                                .color(Color32::from_rgb(244, 206, 98)),
                        );
                    }
                    let (fps_text, fps_color) = format_hud_fps(fps);
                    ui.separator();
                    ui.label(
                        egui::RichText::new(fps_text)
                            .small()
                            .monospace()
                            .strong()
                            .color(fps_color),
                    );
                });
            });
        });

    // Top-right quick panel toggles.
    egui::Area::new(egui::Id::new("planetory_top_right_hud"))
        .anchor(Align2::RIGHT_TOP, vec2(-12.0, 12.0))
        .order(egui::Order::Middle)
        .interactable(true)
        .fade_in(false)
        .show(ctx, |ui| {
            hud_frame.show(ui, |ui| {
                ui.horizontal(|ui| {
                    if ui
                        .selectable_label(ui_state.show_inventory, "[E] Bag")
                        .clicked()
                    {
                        ui_state.show_inventory = !ui_state.show_inventory;
                        if !ui_state.show_inventory {
                            ui_state.selected_player_slot = None;
                        }
                    }
                    if ui
                        .selectable_label(ui_state.show_logistics_dashboard, "[L] Orbit")
                        .clicked()
                    {
                        ui_state.show_logistics_dashboard = !ui_state.show_logistics_dashboard;
                    }
                    if ui.small_button("[F5] Save").clicked() {
                        save_writer.write(SparsePersistenceMsg { is_save: true });
                    }
                    if ui.small_button("[F9] Load").clicked() {
                        save_writer.write(SparsePersistenceMsg { is_save: false });
                    }
                    if ui
                        .selectable_label(ui_state.show_controls_help, "[F1] ?")
                        .clicked()
                    {
                        ui_state.show_controls_help = !ui_state.show_controls_help;
                    }
                    if !world.orbital.rockets.is_empty() && ui.small_button("[V] Rocket").clicked()
                    {
                        control.view_mode = match control.view_mode {
                            CameraViewMode::FollowRocket(_) => CameraViewMode::SurfaceOrOrbitZoom,
                            CameraViewMode::SurfaceOrOrbitZoom => CameraViewMode::FollowRocket(
                                world.orbital.rockets.last().map_or(0, |r| r.id),
                            ),
                        };
                    }
                });
            });
        });

    // Top-center concise event/status capsule.
    if !sim.last_status_msg.is_empty() && !ui_state.show_inventory {
        egui::Area::new(egui::Id::new("planetory_status_toast"))
            .anchor(Align2::CENTER_TOP, vec2(0.0, 12.0))
            .order(egui::Order::Background)
            .interactable(false)
            .fade_in(false)
            .show(ctx, |ui| {
                egui::Frame::new()
                    .fill(Color32::from_rgba_unmultiplied(18, 21, 28, 175))
                    .stroke(Stroke::new(1.0, Color32::from_rgb(46, 52, 66)))
                    .corner_radius(CornerRadius::same(12))
                    .inner_margin(Margin::symmetric(12, 4))
                    .show(ui, |ui| {
                        ui.label(
                            egui::RichText::new(&sim.last_status_msg)
                                .small()
                                .color(Color32::from_rgb(212, 222, 238)),
                        );
                    });
            });
    }
}

/// Draws the centered Minecraft-style 9-slot square hotbar and active tool strip at bottom center.
pub fn draw_minecraft_hotbar(
    ctx: &egui::Context,
    sim: &mut SimWorldRes,
    control: &mut PlayerControlState,
) {
    let selected_slot = sim.world.player.selected_hotbar;
    let equipped_item = sim
        .world
        .player
        .hotbar
        .get(selected_slot)
        .copied()
        .flatten();
    let equipped_caption = match equipped_item {
        Some(item) => {
            let cnt = sim.world.player.inventory.count_of(item);
            format!("{} ({cnt})", item.meta().name)
        }
        None => "Empty Slot".to_string(),
    };

    egui::Area::new(egui::Id::new("planetory_minecraft_hotbar"))
        .anchor(Align2::CENTER_BOTTOM, vec2(0.0, -14.0))
        .order(egui::Order::Middle)
        .interactable(true)
        .fade_in(false)
        .show(ctx, |ui| {
            ui.vertical_centered(|ui| {
                // Sleek compact mode & selected item caption strip right above hotbar.
                egui::Frame::new()
                    .fill(Color32::from_rgba_unmultiplied(16, 19, 26, 200))
                    .stroke(Stroke::new(1.0, Color32::from_rgb(48, 54, 68)))
                    .corner_radius(CornerRadius::same(5))
                    .inner_margin(Margin::symmetric(8, 3))
                    .show(ui, |ui| {
                        ui.horizontal(|ui| {
                            ui.label(
                                egui::RichText::new(&equipped_caption)
                                    .small()
                                    .strong()
                                    .color(Color32::from_rgb(245, 222, 146)),
                            );
                            ui.separator();
                            let tools = [
                                (ToolMode::HarvestOrCombat, "Mine[Q]"),
                                (ToolMode::BuildSelected, "Build"),
                                (ToolMode::BeltSpline, "Belt"),
                                (ToolMode::InserterLink, "Inserter"),
                                (ToolMode::RailRoute, "Rail"),
                                (ToolMode::ShippingRoute, "Ship"),
                                (ToolMode::Dismantle, "Dism[X]"),
                            ];
                            for (mode, label) in tools {
                                if ui
                                    .selectable_label(
                                        control.tool_mode == mode,
                                        egui::RichText::new(label).small(),
                                    )
                                    .clicked()
                                {
                                    control.tool_mode = mode;
                                    control.pending_start_dir = None;
                                    control.pending_start_building = None;
                                }
                            }
                            if control.tool_mode == ToolMode::BuildSelected {
                                ui.separator();
                                ui.label(
                                    egui::RichText::new(format!(
                                        "{:.0}° {}",
                                        control.build_yaw.to_degrees(),
                                        if control.snap.enabled { "Snap" } else { "Free" }
                                    ))
                                    .small()
                                    .color(Color32::from_rgb(156, 174, 198)),
                                );
                            }
                        });
                    });

                ui.add_space(5.0);

                // Minecraft-style dark bordered 9-slot square hotbar tray.
                egui::Frame::new()
                    .fill(Color32::from_rgba_unmultiplied(18, 20, 26, 236))
                    .stroke(Stroke::new(2.0, Color32::from_rgb(56, 62, 76)))
                    .corner_radius(CornerRadius::same(4))
                    .inner_margin(Margin::same(6))
                    .show(ui, |ui| {
                        ui.spacing_mut().item_spacing.x = 4.0;
                        ui.horizontal(|ui| {
                            for (slot_idx, &key_badge) in HOTBAR_KEY_LABELS.iter().enumerate() {
                                let item_opt = sim.world.player.hotbar[slot_idx];
                                let selected = sim.world.player.selected_hotbar == slot_idx;
                                let count =
                                    item_opt.map(|k| sim.world.player.inventory.count_of(k));

                                let resp = draw_minecraft_slot(
                                    ui,
                                    ("hotbar", slot_idx),
                                    HOTBAR_SLOT_SIZE,
                                    SlotVisual {
                                        item: item_opt,
                                        count,
                                        hotkey_badge: Some(key_badge),
                                        filter: None,
                                        selected,
                                        craftable: None,
                                        count_prefix: "",
                                        dimmed: count == Some(0),
                                    },
                                );

                                if resp.clicked() {
                                    sim.world.player.selected_hotbar = slot_idx;
                                    control.pending_start_dir = None;
                                    control.pending_start_building = None;
                                    control.tool_mode = tool_mode_for_hotbar_item(item_opt);
                                }

                                if let Some(k) = item_opt {
                                    let _ = attach_item_tooltip(
                                        resp,
                                        k,
                                        count,
                                        Some("Click or press 1..9 to equip"),
                                    );
                                }
                            }
                        });
                    });
            });
        });
}
