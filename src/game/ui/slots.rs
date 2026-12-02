//! Reusable Minecraft-style beveled square slot widget, count formatting, and tooltips.

use bevy_egui::egui::{self, Align2, Color32, CornerRadius, FontId, Stroke, Vec2, vec2};
use planetory_sim::{ItemCategory, ItemKind};

use super::icons::draw_item_icon;

/// Standard hotbar slot square dimension in logical pixels.
pub const HOTBAR_SLOT_SIZE: f32 = 52.0;

/// Corner keycap labels `1..9` shared by both the HUD hotbar and `'E'` hotbar loadout row.
pub const HOTBAR_KEY_LABELS: [&str; 9] = ["1", "2", "3", "4", "5", "6", "7", "8", "9"];

/// Standard player inventory square slot dimension in logical pixels.
pub const INV_SLOT_SIZE: f32 = 48.0;

/// Standard crafting catalog square tile dimension in logical pixels.
pub const CRAFT_SLOT_SIZE: f32 = 48.0;

/// Display parameters for a single square Minecraft-style slot.
#[derive(Clone, Copy, Default)]
pub struct SlotVisual<'a> {
    pub item: Option<ItemKind>,
    pub count: Option<u32>,
    pub hotkey_badge: Option<&'a str>,
    pub filter: Option<ItemKind>,
    pub selected: bool,
    pub craftable: Option<bool>,
    pub count_prefix: &'a str,
    pub dimmed: bool,
}

/// Formats item stack quantities cleanly for corner overlays (`12`, `1.4k`).
#[must_use]
pub fn format_slot_count(count: u32) -> String {
    if count >= 10_000 {
        format!("{}k", count / 1000)
    } else if count >= 1_000 {
        format!("{:.1}k", count as f32 / 1000.0)
    } else {
        count.to_string()
    }
}

/// Returns a short readable category tag for item hover cards.
#[must_use]
pub const fn category_label(cat: ItemCategory) -> &'static str {
    match cat {
        ItemCategory::Raw => "Raw Resource",
        ItemCategory::Processed => "Component",
        ItemCategory::Logistics => "Logistics",
        ItemCategory::Production => "Factory",
        ItemCategory::Power => "Power Grid",
        ItemCategory::Defense => "Defense",
        ItemCategory::Orbital => "Orbital",
    }
}

/// Draws a beveled Minecraft-style square inventory/hotbar/recipe slot and returns its interaction `Response`.
pub fn draw_minecraft_slot(
    ui: &mut egui::Ui,
    id_salt: impl std::hash::Hash,
    size: f32,
    visual: SlotVisual<'_>,
) -> egui::Response {
    let (rect, resp) = ui
        .push_id(id_salt, |ui| {
            ui.allocate_exact_size(Vec2::splat(size), egui::Sense::click())
        })
        .inner;
    if !ui.is_rect_visible(rect) {
        return resp;
    }

    let painter = ui.painter();
    let hovered = resp.hovered();

    // Base recessed cavity fill, tinted subtly by state.
    let bg = match (visual.selected, visual.craftable, hovered, visual.item) {
        (true, _, _, _) => Color32::from_rgb(64, 76, 98),
        (false, Some(true), true, _) => Color32::from_rgb(44, 78, 62),
        (false, Some(true), false, _) => Color32::from_rgb(34, 62, 50),
        (false, Some(false), true, _) => Color32::from_rgb(46, 48, 56),
        (false, Some(false), false, _) => Color32::from_rgb(31, 33, 40),
        (false, None, true, _) => Color32::from_rgb(68, 74, 88),
        (false, None, false, Some(_)) => Color32::from_rgb(48, 52, 62),
        (false, None, false, None) => Color32::from_rgb(34, 37, 45),
    };

    // Outer frame + Minecraft recessed top/left shadow & bottom/right highlight bevel.
    painter.rect_filled(rect, CornerRadius::same(2), bg);
    painter.rect_stroke(
        rect,
        CornerRadius::same(2),
        Stroke::new(1.0, Color32::from_rgb(16, 18, 22)),
        egui::StrokeKind::Inside,
    );

    let bevel = rect.shrink(1.0);
    let dark_bevel = Stroke::new(1.5, Color32::from_rgb(22, 24, 30));
    let light_bevel = Stroke::new(1.2, Color32::from_rgb(84, 92, 108));
    painter.line_segment([bevel.left_top(), bevel.right_top()], dark_bevel);
    painter.line_segment([bevel.left_top(), bevel.left_bottom()], dark_bevel);
    painter.line_segment([bevel.left_bottom(), bevel.right_bottom()], light_bevel);
    painter.line_segment([bevel.right_top(), bevel.right_bottom()], light_bevel);

    if let Some(true) = visual.craftable {
        painter.rect_stroke(
            rect.shrink(1.5),
            CornerRadius::same(2),
            Stroke::new(1.5, Color32::from_rgb(76, 206, 122)),
            egui::StrokeKind::Inside,
        );
    }

    if visual.selected {
        painter.rect_stroke(
            rect.expand(1.0),
            CornerRadius::same(3),
            Stroke::new(2.0, Color32::from_rgb(250, 252, 255)),
            egui::StrokeKind::Outside,
        );
        painter.rect_stroke(
            rect.shrink(1.5),
            CornerRadius::same(2),
            Stroke::new(1.5, Color32::from_rgb(255, 206, 90)),
            egui::StrokeKind::Inside,
        );
    }

    // Item artwork (or ghost filter icon if slot is empty with an active filter).
    let icon_rect = rect.shrink((size * 0.14).round());
    if let Some(kind) = visual.item {
        let is_dim = visual.dimmed || visual.craftable == Some(false);
        draw_item_icon(painter, icon_rect, kind, is_dim);
    } else if let Some(filter_kind) = visual.filter {
        draw_item_icon(painter, icon_rect, filter_kind, true);
    }

    // Top-left hotkey / filter badge.
    if let Some(badge) = visual.hotkey_badge {
        let pos = rect.left_top() + vec2(4.0, 2.0);
        painter.text(
            pos + vec2(1.0, 1.0),
            Align2::LEFT_TOP,
            badge,
            FontId::proportional(10.0),
            Color32::from_rgba_unmultiplied(0, 0, 0, 190),
        );
        painter.text(
            pos,
            Align2::LEFT_TOP,
            badge,
            FontId::proportional(10.0),
            Color32::from_rgb(184, 192, 206),
        );
    } else if visual.filter.is_some() {
        let pos = rect.left_top() + vec2(4.0, 2.0);
        painter.text(
            pos,
            Align2::LEFT_TOP,
            "F",
            FontId::proportional(9.5),
            Color32::from_rgb(112, 186, 245),
        );
    }

    // Bottom-right shadowed quantity badge.
    if let Some(count) = visual.count {
        let label = format!("{}{}", visual.count_prefix, format_slot_count(count));
        let pos = rect.right_bottom() - vec2(4.0, 2.0);
        let text_color = if count == 0 {
            Color32::from_rgb(236, 98, 92)
        } else {
            Color32::WHITE
        };
        painter.text(
            pos + vec2(1.0, 1.0),
            Align2::RIGHT_BOTTOM,
            &label,
            FontId::proportional(12.5),
            Color32::from_rgba_unmultiplied(0, 0, 0, 225),
        );
        painter.text(
            pos,
            Align2::RIGHT_BOTTOM,
            label,
            FontId::proportional(12.5),
            text_color,
        );
    }

    resp
}

/// Attaches a crisp themed tooltip card to an item slot `Response`.
pub fn attach_item_tooltip(
    resp: egui::Response,
    kind: ItemKind,
    count: Option<u32>,
    hint: Option<&str>,
) -> egui::Response {
    let meta = kind.meta();
    resp.on_hover_ui(|ui| {
        ui.set_max_width(240.0);
        ui.horizontal(|ui| {
            ui.strong(egui::RichText::new(meta.name).color(Color32::WHITE));
            if let Some(n) = count {
                ui.label(
                    egui::RichText::new(format!("x{n}")).color(Color32::from_rgb(255, 210, 102)),
                );
            }
        });
        let fuel_str = if meta.fuel_mj > 0.0 {
            format!(" · Fuel {:.0} MJ", meta.fuel_mj)
        } else {
            String::new()
        };
        ui.label(
            egui::RichText::new(format!(
                "{} · Stack {}{}",
                category_label(meta.category),
                meta.stack_limit,
                fuel_str
            ))
            .small()
            .color(Color32::from_rgb(160, 174, 194)),
        );
        if let Some(h) = hint {
            ui.label(
                egui::RichText::new(h)
                    .small()
                    .color(Color32::from_rgb(130, 188, 240)),
            );
        }
    })
}
