//! Custom-styled Planetory HUD, center-screen crosshair, Minecraft-style hotbar,
//! `'E'` Inventory & Crafting menu, and auxiliary telemetry windows.

pub mod hud;
pub mod icons;
pub mod inventory_menu;
pub mod slots;
pub mod windows;

use bevy::{
    diagnostic::{DiagnosticsStore, FrameTimeDiagnosticsPlugin},
    prelude::*,
};
use bevy_egui::{
    EguiContexts,
    egui::{self, Color32, CornerRadius, Stroke},
};

use self::{
    hud::{draw_crosshair, draw_hud_telemetry_and_actions, draw_minecraft_hotbar},
    inventory_menu::draw_e_inventory_crafting_menu,
    windows::{
        draw_controls_help_window, draw_logistics_and_orbital_dashboard,
        draw_machine_inspector_window,
    },
};
use super::state::{
    LaunchRocketMsg, PlayerControlState, SimWorldRes, SparsePersistenceMsg, UiOverlayState,
};

/// Configures Planetory's clean dark-slate visual theme instead of raw default egui styling.
pub fn apply_planetory_theme(ctx: &egui::Context) {
    let mut visuals = egui::Visuals::dark();
    visuals.window_fill = Color32::from_rgb(24, 27, 34);
    visuals.panel_fill = Color32::from_rgb(20, 23, 30);
    visuals.window_corner_radius = CornerRadius::same(6);
    visuals.window_stroke = Stroke::new(1.5, Color32::from_rgb(60, 68, 84));
    visuals.selection.bg_fill = Color32::from_rgb(56, 98, 152);
    visuals.selection.stroke = Stroke::new(1.0, Color32::from_rgb(138, 194, 250));

    visuals.widgets.noninteractive.bg_fill = Color32::from_rgb(28, 32, 40);
    visuals.widgets.noninteractive.bg_stroke = Stroke::new(1.0, Color32::from_rgb(48, 54, 68));

    visuals.widgets.inactive.weak_bg_fill = Color32::from_rgb(38, 43, 54);
    visuals.widgets.inactive.bg_fill = Color32::from_rgb(38, 43, 54);
    visuals.widgets.inactive.bg_stroke = Stroke::new(1.0, Color32::from_rgb(64, 72, 88));
    visuals.widgets.inactive.corner_radius = CornerRadius::same(4);

    visuals.widgets.hovered.weak_bg_fill = Color32::from_rgb(54, 62, 78);
    visuals.widgets.hovered.bg_fill = Color32::from_rgb(54, 62, 78);
    visuals.widgets.hovered.bg_stroke = Stroke::new(1.0, Color32::from_rgb(122, 158, 210));
    visuals.widgets.hovered.corner_radius = CornerRadius::same(4);

    visuals.widgets.active.weak_bg_fill = Color32::from_rgb(68, 92, 130);
    visuals.widgets.active.bg_fill = Color32::from_rgb(68, 92, 130);
    visuals.widgets.active.corner_radius = CornerRadius::same(4);

    ctx.set_visuals(visuals);
}

/// Draws the center crosshair, corner telemetry, Minecraft-style hotbar, `'E'` menu, and windows.
#[expect(clippy::too_many_arguments)]
pub fn draw_planetory_ui_system(
    mut contexts: EguiContexts,
    mut sim: ResMut<SimWorldRes>,
    mut control: ResMut<PlayerControlState>,
    mut ui_state: ResMut<UiOverlayState>,
    mut launch_writer: MessageWriter<LaunchRocketMsg>,
    mut save_writer: MessageWriter<SparsePersistenceMsg>,
    diagnostics: Option<Res<DiagnosticsStore>>,
    mut theme_applied: Local<bool>,
) {
    let Ok(ctx) = contexts.ctx_mut() else {
        return;
    };

    if !*theme_applied {
        apply_planetory_theme(ctx);
        *theme_applied = true;
    }

    let fps = diagnostics
        .as_deref()
        .and_then(|store| store.get(&FrameTimeDiagnosticsPlugin::FPS))
        .and_then(|d| d.smoothed().or_else(|| d.value()));

    draw_crosshair(ctx, &sim, &control, &ui_state);
    draw_hud_telemetry_and_actions(
        ctx,
        &sim,
        &mut control,
        &mut ui_state,
        &mut save_writer,
        fps,
    );
    draw_minecraft_hotbar(ctx, &mut sim, &mut control);

    if ui_state.show_inventory {
        draw_e_inventory_crafting_menu(ctx, &mut sim, &mut ui_state);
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

    ui_state.egui_wants_pointer =
        ui_state.show_inventory || ctx.is_pointer_over_area() || ctx.wants_pointer_input();
    ui_state.egui_wants_keyboard = ctx.wants_keyboard_input();
}

#[cfg(test)]
mod tests {
    use super::*;
    use bevy_egui::egui;
    use planetory_sim::{ItemKind, MachineClass, RECIPES};

    #[test]
    fn crafting_catalog_prioritizes_ready_recipes_and_includes_all_hand_craftables() {
        let sim = SimWorldRes::default();
        let all_hand_expected = RECIPES
            .iter()
            .filter(|r| r.machine == MachineClass::HandAndAssembler)
            .count();

        let all_sorted =
            inventory_menu::filtered_hand_recipes(&sim.world.player.inventory, 0, false);
        assert_eq!(all_sorted.len(), all_hand_expected);

        let ready_only =
            inventory_menu::filtered_hand_recipes(&sim.world.player.inventory, 0, true);
        assert!(!ready_only.is_empty());
        assert!(ready_only.len() <= all_sorted.len());

        // Ready recipes appear at the front of the unfiltered catalog.
        assert!(
            all_sorted.iter().take(ready_only.len()).all(|r| sim
                .world
                .player
                .inventory
                .contains_all(r.inputs))
        );
    }

    #[test]
    fn slot_count_formatting_stays_compact() {
        assert_eq!(slots::format_slot_count(0), "0");
        assert_eq!(slots::format_slot_count(42), "42");
        assert_eq!(slots::format_slot_count(1_250), "1.2k");
        assert_eq!(slots::format_slot_count(1_300), "1.3k");
        assert_eq!(slots::format_slot_count(12_400), "12k");
        assert_eq!(hud::format_hud_fps(None).0, "-- FPS");
        assert_eq!(hud::format_hud_fps(Some(64.2)).0, "64 FPS");
    }

    #[test]
    fn headless_egui_renders_crosshair_hotbar_e_menu_and_all_item_icons() {
        let ctx = egui::Context::default();
        let mut sim = SimWorldRes::default();
        let mut control = PlayerControlState::default();
        let mut ui_state = UiOverlayState {
            show_inventory: true,
            ..Default::default()
        };

        let raw_input = egui::RawInput {
            screen_rect: Some(egui::Rect::from_min_size(
                egui::Pos2::ZERO,
                egui::vec2(1280.0, 720.0),
            )),
            ..Default::default()
        };

        let out = ctx.run(raw_input, |ctx| {
            apply_planetory_theme(ctx);
            draw_crosshair(ctx, &sim, &control, &UiOverlayState::default());
            draw_minecraft_hotbar(ctx, &mut sim, &mut control);
            draw_e_inventory_crafting_menu(ctx, &mut sim, &mut ui_state);

            // Render every ItemKind vector icon to verify full variant coverage without panics.
            egui::Area::new(egui::Id::new("test_all_icons"))
                .fixed_pos(egui::pos2(8.0, 8.0))
                .show(ctx, |ui| {
                    for (idx, &kind) in ItemKind::ALL.iter().enumerate() {
                        let _ = slots::draw_minecraft_slot(
                            ui,
                            ("all_icon", idx),
                            40.0,
                            slots::SlotVisual {
                                item: Some(kind),
                                count: Some(1),
                                ..Default::default()
                            },
                        );
                    }
                });
        });

        assert!(
            !out.shapes.is_empty(),
            "expected non-empty egui draw output"
        );
    }

    #[test]
    fn non_interactive_crosshair_area_does_not_capture_center_pointer() {
        let ctx = egui::Context::default();
        let sim = SimWorldRes::default();
        let control = PlayerControlState::default();
        let ui_state = UiOverlayState::default();

        // Run two frames with the pointer parked at screen center over the crosshair Area.
        // Assert inside ctx.run (while active pass state is bound) across both initial and
        // steady-state frames so both visible_areas_current_frame and visible_areas_last_frame
        // are exercised.
        let center = egui::pos2(640.0, 360.0);
        let crosshair_layer =
            egui::LayerId::new(egui::Order::Middle, egui::Id::new("planetory_crosshair"));
        for _ in 0..2 {
            let raw_input = egui::RawInput {
                screen_rect: Some(egui::Rect::from_min_size(
                    egui::Pos2::ZERO,
                    egui::vec2(1280.0, 720.0),
                )),
                events: vec![egui::Event::PointerMoved(center)],
                ..Default::default()
            };
            let _ = ctx.run(raw_input, |ctx| {
                draw_crosshair(ctx, &sim, &control, &ui_state);
                assert_ne!(
                    ctx.layer_id_at(center),
                    Some(crosshair_layer),
                    "non-interactive crosshair layer must not match center hit test"
                );
                assert!(
                    !ctx.is_pointer_over_area(),
                    "non-interactive crosshair Area must not intercept center cursor"
                );
            });
        }
    }
}
