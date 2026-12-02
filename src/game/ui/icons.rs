//! Procedural vector icon renderer for every Planetory `ItemKind` inside square inventory slots.

use std::f32::consts::{FRAC_PI_4, TAU};

use bevy_egui::egui::{self, Color32, CornerRadius, Pos2, Rect, Stroke, pos2, vec2};
use planetory_sim::ItemKind;

/// Renders a stylized, high-contrast vector icon for `kind` inside `rect`.
pub fn draw_item_icon(painter: &egui::Painter, rect: Rect, kind: ItemKind, dimmed: bool) {
    let alpha = if dimmed { 110 } else { 255 };
    let tint = |[r, g, b]: [u8; 3]| Color32::from_rgba_unmultiplied(r, g, b, alpha);
    let outline = Color32::from_rgba_unmultiplied(16, 18, 24, alpha);
    let highlight = Color32::from_rgba_unmultiplied(245, 248, 255, if dimmed { 70 } else { 190 });
    let c = rect.center();
    let s = rect.width().min(rect.height());

    match kind {
        ItemKind::Wood => {
            let r = Rect::from_center_size(c, vec2(s * 0.72, s * 0.42));
            painter.rect_filled(r, CornerRadius::same(4), tint([142, 92, 48]));
            painter.rect_stroke(
                r,
                CornerRadius::same(4),
                Stroke::new(1.2, outline),
                egui::StrokeKind::Middle,
            );
            painter.circle_filled(
                pos2(r.right() - s * 0.10, c.y),
                s * 0.14,
                tint([204, 158, 96]),
            );
            painter.line_segment(
                [
                    pos2(r.left() + s * 0.1, c.y - s * 0.08),
                    pos2(r.right() - s * 0.22, c.y - s * 0.08),
                ],
                Stroke::new(1.0, tint([96, 60, 30])),
            );
        }
        ItemKind::Stone => draw_rock_chunk(
            painter,
            c,
            s,
            tint([154, 152, 146]),
            tint([194, 192, 184]),
            outline,
        ),
        ItemKind::Coal => draw_rock_chunk(
            painter,
            c,
            s,
            tint([42, 45, 52]),
            tint([92, 98, 110]),
            outline,
        ),
        ItemKind::IronOre => {
            draw_rock_chunk(
                painter,
                c,
                s,
                tint([112, 118, 128]),
                tint([148, 156, 168]),
                outline,
            );
            draw_ore_specks(painter, c, s, tint([110, 178, 232]), outline);
        }
        ItemKind::CopperOre => {
            draw_rock_chunk(
                painter,
                c,
                s,
                tint([116, 108, 102]),
                tint([146, 134, 126]),
                outline,
            );
            draw_ore_specks(painter, c, s, tint([236, 128, 56]), outline);
        }
        ItemKind::CrudeOil => {
            let drum = Rect::from_center_size(c, vec2(s * 0.56, s * 0.72));
            painter.rect_filled(drum, CornerRadius::same(3), tint([32, 34, 42]));
            painter.rect_stroke(
                drum,
                CornerRadius::same(3),
                Stroke::new(1.2, outline),
                egui::StrokeKind::Middle,
            );
            for dy in [-0.14_f32, 0.14] {
                painter.line_segment(
                    [
                        pos2(drum.left(), c.y + s * dy),
                        pos2(drum.right(), c.y + s * dy),
                    ],
                    Stroke::new(1.5, tint([120, 132, 148])),
                );
            }
            painter.circle_filled(pos2(c.x, c.y), s * 0.10, tint([70, 200, 190]));
        }
        ItemKind::IronPlate => draw_metal_plate(
            painter,
            c,
            s,
            tint([188, 202, 218]),
            tint([228, 238, 248]),
            outline,
        ),
        ItemKind::CopperPlate => draw_metal_plate(
            painter,
            c,
            s,
            tint([226, 128, 66]),
            tint([248, 176, 116]),
            outline,
        ),
        ItemKind::SteelBeam => {
            let bar = Rect::from_center_size(c, vec2(s * 0.72, s * 0.22));
            let top = Rect::from_center_size(pos2(c.x, c.y - s * 0.16), vec2(s * 0.74, s * 0.16));
            let bot = Rect::from_center_size(pos2(c.x, c.y + s * 0.16), vec2(s * 0.74, s * 0.16));
            painter.rect_filled(bar, CornerRadius::ZERO, tint([106, 116, 128]));
            painter.rect_filled(top, CornerRadius::same(1), tint([148, 160, 174]));
            painter.rect_filled(bot, CornerRadius::same(1), tint([126, 136, 148]));
            painter.rect_stroke(
                top,
                CornerRadius::same(1),
                Stroke::new(1.0, outline),
                egui::StrokeKind::Middle,
            );
            painter.rect_stroke(
                bot,
                CornerRadius::same(1),
                Stroke::new(1.0, outline),
                egui::StrokeKind::Middle,
            );
        }
        ItemKind::Concrete => {
            let slab = Rect::from_center_size(c, vec2(s * 0.72, s * 0.62));
            painter.rect_filled(slab, CornerRadius::same(2), tint([176, 178, 172]));
            painter.rect_stroke(
                slab,
                CornerRadius::same(2),
                Stroke::new(1.2, outline),
                egui::StrokeKind::Middle,
            );
            for offset in [
                vec2(-0.18, -0.14),
                vec2(0.18, -0.14),
                vec2(-0.18, 0.14),
                vec2(0.18, 0.14),
            ] {
                painter.circle_filled(c + offset * s, s * 0.04, tint([108, 112, 118]));
            }
        }
        ItemKind::CopperWire => {
            for r_mul in [0.30_f32, 0.21, 0.12] {
                painter.circle_stroke(c, s * r_mul, Stroke::new(2.0, tint([238, 144, 72])));
            }
            painter.line_segment(
                [
                    pos2(c.x - s * 0.34, c.y + s * 0.24),
                    pos2(c.x + s * 0.34, c.y + s * 0.24),
                ],
                Stroke::new(1.8, tint([210, 110, 48])),
            );
        }
        ItemKind::Gear => draw_gear_wheel(painter, c, s * 0.34, 8, tint([174, 184, 198]), outline),
        ItemKind::Plastic => {
            for dy in [-0.14_f32, 0.10] {
                let bar = Rect::from_center_size(pos2(c.x, c.y + s * dy), vec2(s * 0.68, s * 0.22));
                painter.rect_filled(bar, CornerRadius::same(3), tint([228, 236, 244]));
                painter.rect_stroke(
                    bar,
                    CornerRadius::same(3),
                    Stroke::new(1.0, outline),
                    egui::StrokeKind::Middle,
                );
            }
        }
        ItemKind::CircuitBoard => {
            let pcb = Rect::from_center_size(c, vec2(s * 0.70, s * 0.64));
            painter.rect_filled(pcb, CornerRadius::same(2), tint([44, 148, 72]));
            painter.rect_stroke(
                pcb,
                CornerRadius::same(2),
                Stroke::new(1.2, outline),
                egui::StrokeKind::Middle,
            );
            painter.line_segment(
                [
                    pos2(pcb.left() + 3.0, c.y - s * 0.12),
                    pos2(pcb.right() - 3.0, c.y - s * 0.12),
                ],
                Stroke::new(1.2, tint([224, 188, 72])),
            );
            painter.line_segment(
                [
                    pos2(c.x + s * 0.12, pcb.top() + 3.0),
                    pos2(c.x + s * 0.12, pcb.bottom() - 3.0),
                ],
                Stroke::new(1.2, tint([224, 188, 72])),
            );
            let chip = Rect::from_center_size(c, vec2(s * 0.28, s * 0.28));
            painter.rect_filled(chip, CornerRadius::same(1), tint([28, 32, 40]));
        }
        ItemKind::ElectricMotor => {
            let housing = Rect::from_center_size(c, vec2(s * 0.60, s * 0.48));
            painter.rect_filled(housing, CornerRadius::same(4), tint([64, 136, 206]));
            painter.rect_stroke(
                housing,
                CornerRadius::same(4),
                Stroke::new(1.2, outline),
                egui::StrokeKind::Middle,
            );
            let shaft = Rect::from_center_size(
                pos2(housing.right() + s * 0.08, c.y),
                vec2(s * 0.16, s * 0.14),
            );
            painter.rect_filled(shaft, CornerRadius::ZERO, tint([200, 208, 218]));
            painter.circle_filled(c, s * 0.12, tint([228, 138, 70]));
        }
        ItemKind::Battery => {
            let cap = Rect::from_center_size(pos2(c.x, c.y - s * 0.30), vec2(s * 0.24, s * 0.10));
            let body = Rect::from_center_size(pos2(c.x, c.y + s * 0.04), vec2(s * 0.46, s * 0.62));
            painter.rect_filled(cap, CornerRadius::same(1), tint([224, 182, 72]));
            painter.rect_filled(body, CornerRadius::same(3), tint([48, 184, 168]));
            painter.rect_stroke(
                body,
                CornerRadius::same(3),
                Stroke::new(1.2, outline),
                egui::StrokeKind::Middle,
            );
            painter.line_segment(
                [pos2(c.x, c.y - s * 0.12), pos2(c.x, c.y + s * 0.14)],
                Stroke::new(2.0, highlight),
            );
            painter.line_segment(
                [pos2(c.x - s * 0.10, c.y), pos2(c.x + s * 0.10, c.y)],
                Stroke::new(2.0, highlight),
            );
        }
        ItemKind::LowDensityStructure => {
            let box_r = Rect::from_center_size(c, vec2(s * 0.68, s * 0.62));
            painter.rect_stroke(
                box_r,
                CornerRadius::same(2),
                Stroke::new(2.2, tint([228, 190, 92])),
                egui::StrokeKind::Inside,
            );
            painter.line_segment(
                [box_r.left_top(), box_r.right_bottom()],
                Stroke::new(1.8, tint([206, 166, 74])),
            );
            painter.line_segment(
                [box_r.right_top(), box_r.left_bottom()],
                Stroke::new(1.8, tint([206, 166, 74])),
            );
        }
        ItemKind::RocketFuel => {
            let tank = Rect::from_center_size(c, vec2(s * 0.48, s * 0.70));
            painter.rect_filled(tank, CornerRadius::same(6), tint([234, 98, 44]));
            painter.rect_stroke(
                tank,
                CornerRadius::same(6),
                Stroke::new(1.2, outline),
                egui::StrokeKind::Middle,
            );
            painter.line_segment(
                [pos2(tank.left() + 2.0, c.y), pos2(tank.right() - 2.0, c.y)],
                Stroke::new(3.0, tint([248, 214, 90])),
            );
        }
        ItemKind::ControlUnit => {
            let plate = Rect::from_center_size(c, vec2(s * 0.68, s * 0.64));
            painter.rect_filled(plate, CornerRadius::same(3), tint([38, 114, 152]));
            painter.rect_stroke(
                plate,
                CornerRadius::same(3),
                Stroke::new(1.2, outline),
                egui::StrokeKind::Middle,
            );
            painter.circle_stroke(c, s * 0.18, Stroke::new(1.6, tint([248, 206, 86])));
            painter.circle_filled(c, s * 0.06, tint([120, 236, 255]));
        }
        ItemKind::RocketPart => {
            let body = Rect::from_center_size(pos2(c.x, c.y + s * 0.06), vec2(s * 0.34, s * 0.56));
            painter.rect_filled(body, CornerRadius::same(2), tint([228, 232, 240]));
            painter.rect_stroke(
                body,
                CornerRadius::same(2),
                Stroke::new(1.1, outline),
                egui::StrokeKind::Middle,
            );
            painter.add(egui::Shape::convex_polygon(
                vec![
                    pos2(c.x, c.y - s * 0.36),
                    pos2(body.left(), body.top()),
                    pos2(body.right(), body.top()),
                ],
                tint([232, 92, 46]),
                Stroke::new(1.0, outline),
            ));
        }
        ItemKind::SatellitePayload => {
            let wing_l =
                Rect::from_center_size(pos2(c.x - s * 0.25, c.y), vec2(s * 0.24, s * 0.38));
            let wing_r =
                Rect::from_center_size(pos2(c.x + s * 0.25, c.y), vec2(s * 0.24, s * 0.38));
            painter.rect_filled(wing_l, CornerRadius::same(1), tint([48, 128, 224]));
            painter.rect_filled(wing_r, CornerRadius::same(1), tint([48, 128, 224]));
            let core = Rect::from_center_size(c, vec2(s * 0.24, s * 0.42));
            painter.rect_filled(core, CornerRadius::same(2), tint([240, 198, 76]));
            painter.rect_stroke(
                core,
                CornerRadius::same(2),
                Stroke::new(1.0, outline),
                egui::StrokeKind::Middle,
            );
        }
        ItemKind::AmmoMag => {
            let casing =
                Rect::from_center_size(pos2(c.x, c.y + s * 0.08), vec2(s * 0.38, s * 0.52));
            painter.rect_filled(casing, CornerRadius::same(2), tint([112, 128, 74]));
            painter.rect_stroke(
                casing,
                CornerRadius::same(2),
                Stroke::new(1.1, outline),
                egui::StrokeKind::Middle,
            );
            let tip = Rect::from_center_size(pos2(c.x, c.y - s * 0.22), vec2(s * 0.28, s * 0.16));
            painter.rect_filled(tip, CornerRadius::same(2), tint([234, 186, 66]));
        }
        ItemKind::Foundation => {
            let pad = Rect::from_center_size(c, vec2(s * 0.74, s * 0.64));
            painter.rect_filled(pad, CornerRadius::same(2), tint([142, 148, 158]));
            painter.rect_stroke(
                pad,
                CornerRadius::same(2),
                Stroke::new(1.8, tint([232, 182, 54])),
                egui::StrokeKind::Inside,
            );
            painter.line_segment(
                [pos2(pad.left(), c.y), pos2(pad.right(), c.y)],
                Stroke::new(1.0, outline),
            );
            painter.line_segment(
                [pos2(c.x, pad.top()), pos2(c.x, pad.bottom())],
                Stroke::new(1.0, outline),
            );
        }
        ItemKind::Miner => {
            let top = Rect::from_center_size(pos2(c.x, c.y - s * 0.14), vec2(s * 0.58, s * 0.32));
            painter.rect_filled(top, CornerRadius::same(2), tint([218, 152, 48]));
            painter.rect_stroke(
                top,
                CornerRadius::same(2),
                Stroke::new(1.2, outline),
                egui::StrokeKind::Middle,
            );
            painter.add(egui::Shape::convex_polygon(
                vec![
                    pos2(c.x - s * 0.18, c.y + s * 0.04),
                    pos2(c.x + s * 0.18, c.y + s * 0.04),
                    pos2(c.x, c.y + s * 0.36),
                ],
                tint([188, 202, 218]),
                Stroke::new(1.2, outline),
            ));
        }
        ItemKind::Smelter => {
            let body = Rect::from_center_size(c, vec2(s * 0.64, s * 0.68));
            painter.rect_filled(body, CornerRadius::same(3), tint([112, 118, 128]));
            painter.rect_stroke(
                body,
                CornerRadius::same(3),
                Stroke::new(1.2, outline),
                egui::StrokeKind::Middle,
            );
            let hearth =
                Rect::from_center_size(pos2(c.x, c.y + s * 0.12), vec2(s * 0.34, s * 0.28));
            painter.rect_filled(hearth, CornerRadius::same(3), tint([246, 128, 38]));
            painter.circle_filled(hearth.center(), s * 0.08, tint([255, 226, 110]));
        }
        ItemKind::Assembler => {
            let frame = Rect::from_center_size(c, vec2(s * 0.72, s * 0.66));
            painter.rect_filled(frame, CornerRadius::same(3), tint([78, 128, 178]));
            painter.rect_stroke(
                frame,
                CornerRadius::same(3),
                Stroke::new(1.2, outline),
                egui::StrokeKind::Middle,
            );
            draw_gear_wheel(
                painter,
                pos2(c.x - s * 0.12, c.y),
                s * 0.16,
                6,
                tint([220, 228, 238]),
                outline,
            );
            draw_gear_wheel(
                painter,
                pos2(c.x + s * 0.14, c.y + s * 0.06),
                s * 0.13,
                6,
                tint([234, 188, 86]),
                outline,
            );
        }
        ItemKind::CoalGenerator => {
            let boiler = Rect::from_center_size(
                pos2(c.x - s * 0.06, c.y + s * 0.10),
                vec2(s * 0.56, s * 0.44),
            );
            let stack = Rect::from_center_size(
                pos2(c.x + s * 0.16, c.y - s * 0.16),
                vec2(s * 0.18, s * 0.38),
            );
            painter.rect_filled(stack, CornerRadius::same(1), tint([82, 86, 94]));
            painter.rect_filled(boiler, CornerRadius::same(3), tint([104, 108, 118]));
            painter.rect_stroke(
                boiler,
                CornerRadius::same(3),
                Stroke::new(1.2, outline),
                egui::StrokeKind::Middle,
            );
            painter.circle_filled(boiler.center(), s * 0.10, tint([246, 146, 46]));
        }
        ItemKind::SolarPanel => {
            let panel = Rect::from_center_size(c, vec2(s * 0.72, s * 0.52));
            painter.rect_filled(panel, CornerRadius::same(2), tint([44, 108, 198]));
            painter.rect_stroke(
                panel,
                CornerRadius::same(2),
                Stroke::new(1.5, tint([200, 212, 228])),
                egui::StrokeKind::Middle,
            );
            for dx in [-0.14_f32, 0.14] {
                painter.line_segment(
                    [
                        pos2(c.x + s * dx, panel.top()),
                        pos2(c.x + s * dx, panel.bottom()),
                    ],
                    Stroke::new(1.0, highlight),
                );
            }
            painter.line_segment(
                [pos2(panel.left(), c.y), pos2(panel.right(), c.y)],
                Stroke::new(1.0, highlight),
            );
        }
        ItemKind::PowerPole => {
            let wire = tint([228, 168, 72]);
            painter.line_segment(
                [
                    pos2(c.x, c.y - s * 0.34),
                    pos2(c.x - s * 0.18, c.y + s * 0.34),
                ],
                Stroke::new(2.0, tint([174, 186, 202])),
            );
            painter.line_segment(
                [
                    pos2(c.x, c.y - s * 0.34),
                    pos2(c.x + s * 0.18, c.y + s * 0.34),
                ],
                Stroke::new(2.0, tint([174, 186, 202])),
            );
            painter.line_segment(
                [
                    pos2(c.x - s * 0.30, c.y - s * 0.18),
                    pos2(c.x + s * 0.30, c.y - s * 0.18),
                ],
                Stroke::new(2.2, tint([194, 204, 218])),
            );
            painter.circle_filled(pos2(c.x - s * 0.28, c.y - s * 0.18), s * 0.06, wire);
            painter.circle_filled(pos2(c.x + s * 0.28, c.y - s * 0.18), s * 0.06, wire);
        }
        ItemKind::BeltConveyor => {
            let track = Rect::from_center_size(c, vec2(s * 0.74, s * 0.44));
            painter.rect_filled(track, CornerRadius::same(3), tint([64, 72, 84]));
            painter.rect_stroke(
                track,
                CornerRadius::same(3),
                Stroke::new(1.3, tint([198, 204, 212])),
                egui::StrokeKind::Middle,
            );
            for cx in [-0.14_f32, 0.12] {
                let p = pos2(c.x + s * cx, c.y);
                painter.line_segment(
                    [p + vec2(-s * 0.08, -s * 0.10), p + vec2(s * 0.06, 0.0)],
                    Stroke::new(2.0, tint([244, 188, 56])),
                );
                painter.line_segment(
                    [p + vec2(-s * 0.08, s * 0.10), p + vec2(s * 0.06, 0.0)],
                    Stroke::new(2.0, tint([244, 188, 56])),
                );
            }
        }
        ItemKind::Inserter => {
            let arm_col = tint([238, 178, 54]);
            painter.circle_filled(
                pos2(c.x - s * 0.18, c.y + s * 0.22),
                s * 0.12,
                tint([86, 94, 108]),
            );
            painter.line_segment(
                [
                    pos2(c.x - s * 0.18, c.y + s * 0.22),
                    pos2(c.x + s * 0.02, c.y - s * 0.18),
                ],
                Stroke::new(2.8, arm_col),
            );
            painter.line_segment(
                [
                    pos2(c.x + s * 0.02, c.y - s * 0.18),
                    pos2(c.x + s * 0.24, c.y + s * 0.06),
                ],
                Stroke::new(2.6, arm_col),
            );
            painter.circle_filled(
                pos2(c.x + s * 0.24, c.y + s * 0.06),
                s * 0.08,
                tint([224, 232, 240]),
            );
        }
        ItemKind::StorageContainer => {
            let crate_r = Rect::from_center_size(c, vec2(s * 0.68, s * 0.64));
            painter.rect_filled(crate_r, CornerRadius::same(2), tint([154, 114, 64]));
            painter.rect_stroke(
                crate_r,
                CornerRadius::same(2),
                Stroke::new(1.5, outline),
                egui::StrokeKind::Middle,
            );
            painter.line_segment(
                [crate_r.left_top(), crate_r.right_bottom()],
                Stroke::new(1.4, tint([104, 72, 36])),
            );
            painter.rect_filled(
                Rect::from_center_size(c, vec2(s * 0.18, s * 0.14)),
                CornerRadius::same(1),
                tint([220, 224, 230]),
            );
        }
        ItemKind::Pumpjack => {
            painter.line_segment(
                [
                    pos2(c.x - s * 0.22, c.y + s * 0.30),
                    pos2(c.x, c.y - s * 0.10),
                ],
                Stroke::new(2.2, tint([164, 172, 184])),
            );
            painter.line_segment(
                [
                    pos2(c.x + s * 0.22, c.y + s * 0.30),
                    pos2(c.x, c.y - s * 0.10),
                ],
                Stroke::new(2.2, tint([164, 172, 184])),
            );
            painter.line_segment(
                [
                    pos2(c.x - s * 0.30, c.y - s * 0.24),
                    pos2(c.x + s * 0.30, c.y - s * 0.02),
                ],
                Stroke::new(3.2, tint([228, 128, 56])),
            );
            painter.circle_filled(
                pos2(c.x - s * 0.30, c.y - s * 0.20),
                s * 0.09,
                tint([76, 84, 98]),
            );
        }
        ItemKind::TrainStation => {
            let roof = Rect::from_center_size(pos2(c.x, c.y - s * 0.14), vec2(s * 0.66, s * 0.26));
            painter.rect_filled(roof, CornerRadius::same(2), tint([192, 82, 62]));
            painter.line_segment(
                [
                    pos2(c.x - s * 0.24, c.y),
                    pos2(c.x - s * 0.24, c.y + s * 0.30),
                ],
                Stroke::new(2.2, tint([200, 206, 214])),
            );
            painter.line_segment(
                [
                    pos2(c.x + s * 0.24, c.y),
                    pos2(c.x + s * 0.24, c.y + s * 0.30),
                ],
                Stroke::new(2.2, tint([200, 206, 214])),
            );
            painter.line_segment(
                [
                    pos2(c.x - s * 0.36, c.y + s * 0.30),
                    pos2(c.x + s * 0.36, c.y + s * 0.30),
                ],
                Stroke::new(2.0, tint([150, 158, 168])),
            );
        }
        ItemKind::TrainTrack => {
            for dy in [-0.20_f32, 0.0, 0.20] {
                painter.line_segment(
                    [
                        pos2(c.x - s * 0.30, c.y + s * dy),
                        pos2(c.x + s * 0.30, c.y + s * dy),
                    ],
                    Stroke::new(2.4, tint([132, 92, 54])),
                );
            }
            for dx in [-0.18_f32, 0.18] {
                painter.line_segment(
                    [
                        pos2(c.x + s * dx, c.y - s * 0.34),
                        pos2(c.x + s * dx, c.y + s * 0.34),
                    ],
                    Stroke::new(2.4, tint([204, 212, 224])),
                );
            }
        }
        ItemKind::Locomotive => {
            let body = Rect::from_center_size(pos2(c.x, c.y + s * 0.04), vec2(s * 0.56, s * 0.54));
            painter.rect_filled(body, CornerRadius::same(4), tint([208, 68, 56]));
            painter.rect_stroke(
                body,
                CornerRadius::same(4),
                Stroke::new(1.2, outline),
                egui::StrokeKind::Middle,
            );
            painter.rect_filled(
                Rect::from_center_size(pos2(c.x, c.y - s * 0.06), vec2(s * 0.36, s * 0.18)),
                CornerRadius::same(1),
                tint([148, 218, 248]),
            );
            painter.circle_filled(pos2(c.x, c.y + s * 0.14), s * 0.08, tint([255, 228, 120]));
        }
        ItemKind::PortDock => {
            painter.line_segment(
                [
                    pos2(c.x - s * 0.34, c.y + s * 0.22),
                    pos2(c.x + s * 0.34, c.y + s * 0.22),
                ],
                Stroke::new(2.5, tint([54, 154, 224])),
            );
            let deck = Rect::from_center_size(pos2(c.x, c.y + s * 0.04), vec2(s * 0.66, s * 0.16));
            painter.rect_filled(deck, CornerRadius::same(1), tint([164, 134, 96]));
            painter.line_segment(
                [
                    pos2(c.x - s * 0.16, c.y),
                    pos2(c.x + s * 0.14, c.y - s * 0.30),
                ],
                Stroke::new(2.2, tint([232, 182, 54])),
            );
        }
        ItemKind::CargoShip => {
            painter.line_segment(
                [
                    pos2(c.x - s * 0.36, c.y + s * 0.24),
                    pos2(c.x + s * 0.36, c.y + s * 0.24),
                ],
                Stroke::new(2.2, tint([54, 154, 224])),
            );
            painter.add(egui::Shape::convex_polygon(
                vec![
                    pos2(c.x - s * 0.32, c.y + s * 0.02),
                    pos2(c.x + s * 0.34, c.y + s * 0.02),
                    pos2(c.x + s * 0.22, c.y + s * 0.20),
                    pos2(c.x - s * 0.24, c.y + s * 0.20),
                ],
                tint([148, 66, 58]),
                Stroke::new(1.1, outline),
            ));
            let cargo = Rect::from_center_size(
                pos2(c.x - s * 0.06, c.y - s * 0.10),
                vec2(s * 0.30, s * 0.18),
            );
            painter.rect_filled(cargo, CornerRadius::same(1), tint([228, 178, 56]));
        }
        ItemKind::GunTurret => {
            let base = Rect::from_center_size(pos2(c.x, c.y + s * 0.12), vec2(s * 0.44, s * 0.40));
            painter.rect_filled(base, CornerRadius::same(3), tint([108, 118, 108]));
            painter.rect_stroke(
                base,
                CornerRadius::same(3),
                Stroke::new(1.1, outline),
                egui::StrokeKind::Middle,
            );
            painter.line_segment(
                [
                    pos2(c.x, c.y - s * 0.04),
                    pos2(c.x + s * 0.34, c.y - s * 0.18),
                ],
                Stroke::new(3.0, tint([194, 202, 214])),
            );
        }
        ItemKind::RocketSilo => {
            let pad = Rect::from_center_size(pos2(c.x, c.y + s * 0.20), vec2(s * 0.72, s * 0.22));
            painter.rect_filled(pad, CornerRadius::same(2), tint([92, 98, 110]));
            let body = Rect::from_center_size(pos2(c.x, c.y - s * 0.02), vec2(s * 0.26, s * 0.42));
            painter.rect_filled(body, CornerRadius::same(2), tint([234, 238, 244]));
            painter.add(egui::Shape::convex_polygon(
                vec![
                    pos2(c.x, c.y - s * 0.36),
                    pos2(body.left(), body.top()),
                    pos2(body.right(), body.top()),
                ],
                tint([226, 76, 52]),
                Stroke::new(1.0, outline),
            ));
        }
        ItemKind::RadarTower => {
            painter.line_segment(
                [
                    pos2(c.x, c.y - s * 0.02),
                    pos2(c.x - s * 0.14, c.y + s * 0.32),
                ],
                Stroke::new(2.0, tint([174, 184, 198])),
            );
            painter.line_segment(
                [
                    pos2(c.x, c.y - s * 0.02),
                    pos2(c.x + s * 0.14, c.y + s * 0.32),
                ],
                Stroke::new(2.0, tint([174, 184, 198])),
            );
            painter.circle_stroke(
                pos2(c.x - s * 0.04, c.y - s * 0.14),
                s * 0.18,
                Stroke::new(2.4, tint([136, 208, 244])),
            );
            painter.circle_filled(
                pos2(c.x + s * 0.14, c.y - s * 0.22),
                s * 0.06,
                tint([248, 210, 86]),
            );
        }
    }
}

fn draw_rock_chunk(
    painter: &egui::Painter,
    c: Pos2,
    s: f32,
    fill: Color32,
    shine: Color32,
    outline: Color32,
) {
    let pts = vec![
        c + vec2(-0.28 * s, -0.10 * s),
        c + vec2(-0.08 * s, -0.32 * s),
        c + vec2(0.24 * s, -0.24 * s),
        c + vec2(0.32 * s, 0.08 * s),
        c + vec2(0.10 * s, 0.32 * s),
        c + vec2(-0.24 * s, 0.24 * s),
    ];
    painter.add(egui::Shape::convex_polygon(
        pts,
        fill,
        Stroke::new(1.2, outline),
    ));
    painter.line_segment(
        [
            c + vec2(-0.18 * s, -0.12 * s),
            c + vec2(0.14 * s, -0.20 * s),
        ],
        Stroke::new(1.8, shine),
    );
}

fn draw_ore_specks(painter: &egui::Painter, c: Pos2, s: f32, color: Color32, outline: Color32) {
    for (offset, r) in [
        (vec2(-0.10, -0.10), 0.09),
        (vec2(0.14, -0.02), 0.10),
        (vec2(-0.02, 0.14), 0.08),
    ] {
        painter.circle_filled(c + offset * s, s * r, color);
        painter.circle_stroke(c + offset * s, s * r, Stroke::new(0.8, outline));
    }
}

fn draw_metal_plate(
    painter: &egui::Painter,
    c: Pos2,
    s: f32,
    fill: Color32,
    shine: Color32,
    outline: Color32,
) {
    let r = Rect::from_center_size(c, vec2(s * 0.70, s * 0.56));
    painter.rect_filled(r, CornerRadius::same(3), fill);
    painter.rect_stroke(
        r,
        CornerRadius::same(3),
        Stroke::new(1.3, outline),
        egui::StrokeKind::Middle,
    );
    painter.line_segment(
        [
            pos2(r.left() + s * 0.12, r.top() + s * 0.10),
            pos2(r.left() + s * 0.36, r.bottom() - s * 0.10),
        ],
        Stroke::new(2.2, shine),
    );
}

fn draw_gear_wheel(
    painter: &egui::Painter,
    c: Pos2,
    outer_r: f32,
    teeth: usize,
    fill: Color32,
    outline: Color32,
) {
    let inner_r = outer_r * 0.68;
    for i in 0..teeth {
        let ang = (i as f32 / teeth as f32) * TAU;
        let p = c + vec2(ang.cos(), ang.sin()) * outer_r * 0.86;
        painter.circle_filled(p, outer_r * 0.22, fill);
    }
    painter.circle_filled(c, inner_r, fill);
    painter.circle_stroke(c, inner_r, Stroke::new(1.1, outline));
    painter.circle_filled(c, outer_r * 0.28, outline);
    let _ = FRAC_PI_4;
}
