use eframe::egui::{self, Align2, Color32, FontId, Pos2, Rect, Sense, Stroke, Vec2};
use sim_core::world::DIR_DELTAS;
use sim_core::{AnimalInspection, RayHitKind, Simulation, SleepState};

use crate::theme::species_color;

#[derive(Debug, Clone)]
pub struct Camera {
    /// Масштаб у пікселях на 1 клітинку.
    pub zoom: f32,
    /// Зміщення центру карти в координатах сітки.
    pub center_x: f32,
    pub center_y: f32,
    initialized: bool,
}

impl Default for Camera {
    fn default() -> Self {
        Self {
            zoom: 6.0,
            center_x: 64.0,
            center_y: 64.0,
            initialized: false,
        }
    }
}

impl Camera {
    pub fn fit_grid(&mut self, width: u16, height: u16, viewport: Vec2) {
        let w = width.max(1) as f32;
        let h = height.max(1) as f32;
        let zx = (viewport.x - 16.0) / w;
        let zy = (viewport.y - 16.0) / h;
        self.zoom = zx.min(zy).clamp(1.0, 40.0);
        self.center_x = w * 0.5;
        self.center_y = h * 0.5;
        self.initialized = true;
    }

    pub fn ensure_fit(&mut self, width: u16, height: u16, viewport: Vec2) {
        if !self.initialized && viewport.x > 10.0 && viewport.y > 10.0 {
            self.fit_grid(width, height, viewport);
        }
    }

    pub fn world_to_screen(&self, rect: Rect, gx: f32, gy: f32) -> Pos2 {
        let c = rect.center();
        Pos2::new(
            c.x + (gx - self.center_x) * self.zoom,
            c.y + (gy - self.center_y) * self.zoom,
        )
    }

    pub fn screen_to_world(&self, rect: Rect, pos: Pos2) -> (f32, f32) {
        let c = rect.center();
        (
            (pos.x - c.x) / self.zoom + self.center_x,
            (pos.y - c.y) / self.zoom + self.center_y,
        )
    }
}

pub struct ViewOptions {
    pub show_plants: bool,
    pub show_poison: bool,
    pub show_grid: bool,
    pub show_rays: bool,
    pub show_directions: bool,
}

impl Default for ViewOptions {
    fn default() -> Self {
        Self {
            show_plants: true,
            show_poison: true,
            show_grid: false,
            show_rays: true,
            show_directions: true,
        }
    }
}

/// Малює 2D-світ із масштабуванням, панорамуванням і кліком для вибору тварини.
/// Повертає `Some(animal_id)` якщо користувач клікнув по тварині.
pub fn draw_world(
    ui: &mut egui::Ui,
    sim: &Simulation,
    cam: &mut Camera,
    opts: &ViewOptions,
    selected: Option<&AnimalInspection>,
) -> Option<u32> {
    let available = ui.available_size();
    let (rect, response) = ui.allocate_exact_size(available, Sense::click_and_drag());
    cam.ensure_fit(sim.grid.width, sim.grid.height, rect.size());

    // Зум коліщатком навколо курсора
    if response.hovered() {
        let scroll = ui.input(|i| i.raw_scroll_delta.y);
        if scroll.abs() > 0.0 {
            let factor = if scroll > 0.0 { 1.15 } else { 1.0 / 1.15 };
            if let Some(pointer) = ui.input(|i| i.pointer.hover_pos()) {
                let (wx_before, wy_before) = cam.screen_to_world(rect, pointer);
                cam.zoom = (cam.zoom * factor).clamp(1.0, 48.0);
                let (wx_after, wy_after) = cam.screen_to_world(rect, pointer);
                cam.center_x += wx_before - wx_after;
                cam.center_y += wy_before - wy_after;
            } else {
                cam.zoom = (cam.zoom * factor).clamp(1.0, 48.0);
            }
        }
    }

    // Панорамування перетягуванням
    if response.dragged() {
        let delta = response.drag_delta();
        cam.center_x -= delta.x / cam.zoom;
        cam.center_y -= delta.y / cam.zoom;
    }

    let mut clicked_animal = None;
    if response.clicked() {
        if let Some(pos) = response.interact_pointer_pos() {
            let (wx, wy) = cam.screen_to_world(rect, pos);
            if wx >= 0.0
                && wy >= 0.0
                && wx < sim.grid.width as f32
                && wy < sim.grid.height as f32
            {
                let cx = wx.floor() as u16;
                let cy = wy.floor() as u16;
                // Спершу точна клітинка, потім пошук у радіусі 1 клітинки для зручності на малому зумі.
                let exact = sim.grid.animal_id[sim.grid.idx(cx, cy)];
                if exact != sim_core::EMPTY_ANIMAL {
                    clicked_animal = Some(exact);
                } else {
                    let mut best = None;
                    let mut best_d2 = 4.0f32;
                    for dy in -1..=1 {
                        for dx in -1..=1 {
                            let (nx, ny) = sim.grid.wrap(cx as i32 + dx, cy as i32 + dy);
                            let id = sim.grid.animal_id[sim.grid.idx(nx, ny)];
                            if id != sim_core::EMPTY_ANIMAL {
                                let d2 = (nx as f32 + 0.5 - wx).powi(2)
                                    + (ny as f32 + 0.5 - wy).powi(2);
                                if d2 < best_d2 {
                                    best_d2 = d2;
                                    best = Some(id);
                                }
                            }
                        }
                    }
                    clicked_animal = best;
                }
            }
        }
    }

    let painter = ui.painter_at(rect);

    // Фон залежно від рівня освітленості (темніший уночі, світліший удень).
    let light_t = ((sim.current_light() - 1.0) / (sim.config.world.day_light_max - 1.0).max(1.0))
        .clamp(0.0, 1.0);
    let bg_outside = Color32::from_rgb(10, 12, 16);
    let bg_world = Color32::from_rgb(
        (16.0 + light_t * 24.0) as u8,
        (20.0 + light_t * 28.0) as u8,
        (26.0 + light_t * 20.0) as u8,
    );
    painter.rect_filled(rect, 0.0, bg_outside);

    let gw = sim.grid.width as usize;
    let gh = sim.grid.height as usize;
    let world_min = cam.world_to_screen(rect, 0.0, 0.0);
    let world_max = cam.world_to_screen(rect, gw as f32, gh as f32);
    let world_rect = Rect::from_min_max(world_min, world_max);
    painter.rect_filled(world_rect, 0.0, bg_world);
    painter.rect_stroke(world_rect, 0.0, Stroke::new(1.0_f32, Color32::from_rgb(70, 82, 100)));

    // Видимий діапазон клітинок (frustum culling для плавної роботи навіть на великих картах).
    let (vx0, vy0) = cam.screen_to_world(rect, rect.min);
    let (vx1, vy1) = cam.screen_to_world(rect, rect.max);
    let x0 = vx0.floor().max(0.0) as usize;
    let y0 = vy0.floor().max(0.0) as usize;
    let x1 = (vx1.ceil().max(0.0) as usize).min(gw);
    let y1 = (vy1.ceil().max(0.0) as usize).min(gh);

    let max_plant_poison = sim.config.plant_poison_ticks().max(sim.config.animal_death_poison_ticks()).max(1) as f32;
    let max_nutr = sim.config.plants.max_nutrition.max(1.0);
    let z = cam.zoom;

    // 1. Отруєння ґрунту та рослини
    if opts.show_poison || opts.show_plants {
        for y in y0..y1 {
            let sy = world_min.y + y as f32 * z;
            let row_start = y * gw;
            for x in x0..x1 {
                let idx = row_start + x;
                let sx = world_min.x + x as f32 * z;

                if opts.show_poison {
                    let pt = sim.grid.poison_ticks[idx];
                    if pt > 0 {
                        let a = ((pt as f32 / max_plant_poison).clamp(0.18, 0.85) * 180.0) as u8;
                        painter.rect_filled(
                            Rect::from_min_size(Pos2::new(sx, sy), Vec2::splat(z)),
                            0.0,
                            Color32::from_rgba_unmultiplied(156, 39, 176, a),
                        );
                    }
                }

                if opts.show_plants {
                    let pa = sim.grid.plant_age[idx];
                    if pa > 0 {
                        let nut = (sim.config.plant_nutrition(pa) / max_nutr).clamp(0.0, 1.0);
                        let is_decaying = pa > sim.config.plant_grow_ticks();
                        let col = if is_decaying {
                            // Жовто-оливковий -> буро-зелений при старінні рослини
                            Color32::from_rgb(
                                (120.0 + (1.0 - nut) * 80.0) as u8,
                                (90.0 + nut * 110.0) as u8,
                                38,
                            )
                        } else {
                            // Світло-зелений -> яскраво-смарагдовий при дозріванні
                            Color32::from_rgb(
                                (35.0 + (1.0 - nut) * 40.0) as u8,
                                (110.0 + nut * 125.0) as u8,
                                (45.0 + nut * 35.0) as u8,
                            )
                        };
                        let pad = if z >= 4.0 { z * 0.12 } else { 0.0 };
                        painter.rect_filled(
                            Rect::from_min_size(
                                Pos2::new(sx + pad, sy + pad),
                                Vec2::splat((z - pad * 2.0).max(1.0)),
                            ),
                            if z >= 8.0 { z * 0.2 } else { 0.0 },
                            col,
                        );
                    }
                }
            }
        }
    }

    // 2. Сітка (коли достатньо збільшено)
    if opts.show_grid && z >= 6.0 {
        let g_col = Color32::from_rgba_unmultiplied(255, 255, 255, 22);
        let stroke = Stroke::new(1.0_f32, g_col);
        for x in x0..=x1 {
            let sx = world_min.x + x as f32 * z;
            painter.line_segment(
                [Pos2::new(sx, world_min.y + y0 as f32 * z), Pos2::new(sx, world_min.y + y1 as f32 * z)],
                stroke,
            );
        }
        for y in y0..=y1 {
            let sy = world_min.y + y as f32 * z;
            painter.line_segment(
                [Pos2::new(world_min.x + x0 as f32 * z, sy), Pos2::new(world_min.x + x1 as f32 * z, sy)],
                stroke,
            );
        }
    }

    // 3. Промені зору вибраної тварини
    if opts.show_rays {
        if let Some(insp) = selected {
            let ox = insp.x as f32 + 0.5;
            let oy = insp.y as f32 + 0.5;
            let origin_screen = cam.world_to_screen(rect, ox, oy);
            for ray in &insp.rays {
                let (dx, dy) = DIR_DELTAS[(ray.ray_dir & 7) as usize];
                let end_gx = ox + dx as f32 * ray.dist as f32;
                let end_gy = oy + dy as f32 * ray.dist as f32;
                let end_screen = cam.world_to_screen(rect, end_gx, end_gy);
                let col = match ray.kind {
                    RayHitKind::None => Color32::from_rgba_unmultiplied(200, 220, 255, 95),
                    RayHitKind::Plant => Color32::from_rgb(102, 255, 130),
                    RayHitKind::Animal => Color32::from_rgb(255, 196, 61),
                    RayHitKind::Poison => Color32::from_rgb(225, 95, 255),
                };
                painter.line_segment([origin_screen, end_screen], Stroke::new(1.8_f32, col));
                if ray.kind != RayHitKind::None {
                    painter.circle_filled(end_screen, (z * 0.2).max(3.0), col);
                }
            }
        }
    }

    // 4. Тварини
    let selected_id = selected.map(|s| s.id);
    for (i, &is_alive) in sim.animals.alive.iter().enumerate() {
        if !is_alive {
            continue;
        }
        let ax = sim.animals.x[i] as usize;
        let ay = sim.animals.y[i] as usize;
        if ax < x0 || ax >= x1 || ay < y0 || ay >= y1 {
            continue;
        }
        let sp = sim.animals.species_idx[i] as usize;
        let col = species_color(&sim.brain_pools[sp].name, sp);
        let center = cam.world_to_screen(rect, ax as f32 + 0.5, ay as f32 + 0.5);
        let radius = (z * 0.42).max(1.5);

        let sleep_state = SleepState::from_u8(sim.animals.sleep_state[i]);
        let fill = if sleep_state == SleepState::Sleeping {
            Color32::from_rgba_unmultiplied(col.r(), col.g(), col.b(), 145)
        } else {
            col
        };

        painter.circle_filled(center, radius, fill);

        if Some(i as u32) == selected_id {
            painter.circle_stroke(center, radius + 3.0, Stroke::new(2.0_f32, Color32::WHITE));
        }

        if opts.show_directions && z >= 6.0 {
            let (dx, dy) = DIR_DELTAS[(sim.animals.dir[i] & 7) as usize];
            let v = Vec2::new(dx as f32, dy as f32).normalized();
            let tip = center + v * (radius * 1.15);
            painter.line_segment([center, tip], Stroke::new(1.5_f32, Color32::from_rgb(15, 18, 24)));
        }

        if sleep_state == SleepState::Sleeping && z >= 10.0 {
            painter.text(
                center + Vec2::new(radius * 0.6, -radius * 0.9),
                Align2::LEFT_BOTTOM,
                "z",
                FontId::proportional((z * 0.48).clamp(8.0, 14.0)),
                Color32::from_rgb(200, 225, 255),
            );
        } else if sleep_state == SleepState::Waking && z >= 10.0 {
            painter.circle_stroke(
                center,
                radius + 1.0,
                Stroke::new(1.2_f32, Color32::from_rgb(255, 215, 80)),
            );
        }
    }

    clicked_animal
}

/// Простий легкий графік ліній на `egui::Painter` без додаткових залежностей.
pub fn draw_line_chart(
    ui: &mut egui::Ui,
    title: &str,
    height: f32,
    series: &[(&str, Color32, &[f32])],
) {
    ui.group(|ui| {
        ui.label(egui::RichText::new(title).strong());
        let width = ui.available_width().max(120.0);
        let (rect, _) = ui.allocate_exact_size(Vec2::new(width, height), Sense::hover());
        let painter = ui.painter_at(rect);
        painter.rect_filled(rect, 4.0, Color32::from_rgb(14, 17, 22));
        painter.rect_stroke(rect, 4.0, Stroke::new(1.0_f32, Color32::from_rgb(45, 52, 66)));

        let mut max_len = 0usize;
        let mut max_val = 0.0f32;
        for (_, _, pts) in series {
            max_len = max_len.max(pts.len());
            for &v in *pts {
                if v > max_val {
                    max_val = v;
                }
            }
        }
        if max_len < 2 || max_val <= 0.0 {
            painter.text(
                rect.center(),
                Align2::CENTER_CENTER,
                "Недостатньо даних",
                FontId::proportional(12.0),
                Color32::GRAY,
            );
            return;
        }

        let pad_l = 42.0;
        let pad_r = 8.0;
        let pad_t = 8.0;
        let pad_b = 10.0;
        let plot = Rect::from_min_max(
            Pos2::new(rect.min.x + pad_l, rect.min.y + pad_t),
            Pos2::new(rect.max.x - pad_r, rect.max.y - pad_b),
        );

        // Горизонтальна сітка + підписи осі Y
        for step in 0..=4 {
            let t = step as f32 / 4.0;
            let y = plot.max.y - t * plot.height();
            painter.line_segment(
                [Pos2::new(plot.min.x, y), Pos2::new(plot.max.x, y)],
                Stroke::new(1.0_f32, Color32::from_rgba_unmultiplied(255, 255, 255, 16)),
            );
            let label = if max_val >= 100.0 {
                format!("{:.0}", max_val * t)
            } else {
                format!("{:.1}", max_val * t)
            };
            painter.text(
                Pos2::new(rect.min.x + pad_l - 4.0, y),
                Align2::RIGHT_CENTER,
                label,
                FontId::proportional(10.0),
                Color32::from_rgb(150, 160, 175),
            );
        }

        let denom_x = (max_len - 1).max(1) as f32;
        for (_, color, pts) in series {
            if pts.len() < 2 {
                continue;
            }
            let points: Vec<Pos2> = pts
                .iter()
                .enumerate()
                .map(|(i, &v)| {
                    let x = plot.min.x + (i as f32 / denom_x) * plot.width();
                    let y = plot.max.y - (v / max_val).clamp(0.0, 1.0) * plot.height();
                    Pos2::new(x, y)
                })
                .collect();
            painter.add(egui::Shape::line(points, Stroke::new(1.7_f32, *color)));
        }

        // Компактна легенда
        ui.horizontal_wrapped(|ui| {
            for (name, color, _) in series {
                let (dot, _) = ui.allocate_exact_size(Vec2::splat(9.0), Sense::hover());
                ui.painter().circle_filled(dot.center(), 4.0, *color);
                ui.label(egui::RichText::new(*name).small());
            }
        });
    });
}
