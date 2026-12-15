//! The ferrofluid behind the liquid glass: the player bar's ferrofluid
//! drawn across the whole window, under the panels, so it is seen through
//! the glass as a soft liquid of the cover's colours.
//!
//! The fluid is a metaball field worked out on a small grid, a pool along
//! the foot whose surface carries the spikes and a few drops that drift
//! and swell with their part of the spectrum, then uploaded as a texture
//! and stretched over the window with linear filtering. The stretch is
//! the blur: no shader, no extra pass, and a grid of about nine thousand
//! cells each frame.

use egui::{Color32, ColorImage, Rect, TextureOptions};

use crate::app::App;
use crate::vis::{FLUID_SPIKES, Ferrofluid};

/// Cells across the field; the rows follow the window's shape.
const COLUMNS: usize = 128;
/// Where the pool lies at rest, how much a loud passage swells it, and how
/// high a full spike reaches, as shares of the window's height.
const POOL: (f32, f32) = (0.07, 0.05);
const REACH: f32 = 0.5;
/// How quickly the pool's pull fades above its surface.
const POOL_FALLOFF: f32 = 0.025;
/// The drops floating over the pool.
const DROPS: usize = 7;
/// Where the liquid's edge lies in the field, softened over this range.
const EDGE: (f32, f32) = (0.7, 1.15);
/// How opaque the liquid is.
const ALPHA: f32 = 0.85;

/// The field last drawn, kept so a still pool is not drawn again.
pub struct GlassFluid {
    texture: egui::TextureHandle,
    clock: f32,
    size: [usize; 2],
    colours: Vec<[f32; 3]>,
}

/// Draws the fluid over `rect`, the whole window, behind the panels.
pub fn paint(app: &mut App, ui: &egui::Ui, rect: Rect) {
    let rows =
        ((COLUMNS as f32 * rect.height() / rect.width().max(1.0)).round() as usize).clamp(24, 200);
    let size = [COLUMNS, rows];
    let colours = colours(app);
    let clock = app.player_bar_fluid.clock();
    let stale = app
        .glass_fluid
        .as_ref()
        .is_none_or(|drawn| drawn.clock != clock || drawn.size != size || drawn.colours != colours);
    if stale {
        let aspect = rect.width() / rect.height().max(1.0);
        let image = field(&app.player_bar_fluid, size, aspect, &colours);
        match &mut app.glass_fluid {
            Some(drawn) => {
                drawn.texture.set(image, TextureOptions::LINEAR);
                drawn.clock = clock;
                drawn.size = size;
                drawn.colours = colours;
            }
            None => {
                let texture = ui
                    .ctx()
                    .load_texture("glass-fluid", image, TextureOptions::LINEAR);
                app.glass_fluid = Some(GlassFluid {
                    texture,
                    clock,
                    size,
                    colours,
                });
            }
        }
    }
    if let Some(drawn) = &app.glass_fluid {
        let uv = Rect::from_min_max(egui::pos2(0.0, 0.0), egui::pos2(1.0, 1.0));
        ui.painter()
            .image(drawn.texture.id(), rect, uv, Color32::WHITE);
    }
}

/// The liquid's colours from left to right: the cover's hues made vivid,
/// or the theme's accent and the same turned a little round the wheel.
fn colours(app: &App) -> Vec<[f32; 3]> {
    use egui::ecolor::Hsva;
    let vivid = |colour: Color32| {
        let mut hsva = Hsva::from(colour);
        hsva.s = hsva.s.max(0.55);
        hsva.v = 1.0;
        let [r, g, b, _] = Color32::from(hsva).to_normalized_gamma_f32();
        [r, g, b]
    };
    let art: Vec<_> = app
        .now_playing_palette()
        .unwrap_or_default()
        .iter()
        .filter(|[r, g, b]| crate::images::has_hue([*r, *g, *b]))
        .map(|[r, g, b]| vivid(Color32::from_rgb(*r, *g, *b)))
        .collect();
    if !art.is_empty() {
        return art;
    }
    let accent = app.palette.accent;
    let mut turned = Hsva::from(accent);
    turned.h = (turned.h + 1.0 / 6.0).fract();
    vec![vivid(accent), vivid(Color32::from(turned))]
}

/// The colour `at` (0 to 1) of the way along `colours`.
fn swept(colours: &[[f32; 3]], at: f32) -> [f32; 3] {
    let Some(last) = colours.len().checked_sub(1) else {
        return [1.0; 3];
    };
    if last == 0 {
        return colours[0];
    }
    let place = at.clamp(0.0, 1.0) * last as f32;
    let index = (place as usize).min(last - 1);
    let mix = place - index as f32;
    let (from, to) = (colours[index], colours[index + 1]);
    [0, 1, 2].map(|channel| from[channel] + (to[channel] - from[channel]) * mix)
}

fn smoothstep(from: f32, to: f32, value: f32) -> f32 {
    let t = ((value - from) / (to - from)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// The fluid as an image `size` cells big, for a window `aspect` times as
/// wide as it is tall.
fn field(fluid: &Ferrofluid, size: [usize; 2], aspect: f32, colours: &[[f32; 3]]) -> ColorImage {
    let [columns, rows] = size;
    let spikes = fluid.heights();
    let time = fluid.clock();
    let pool = POOL.0 + POOL.1 * fluid.pool().clamp(0.0, 1.0);
    let spacing = 1.0 / FLUID_SPIKES as f32;

    // The pool's surface across the window.
    let surface: Vec<f32> = (0..columns)
        .map(|column| {
            let u = (column as f32 + 0.5) / columns as f32;
            let mut height = pool * (1.0 + 0.2 * (u * 9.0 + time * 0.9).sin());
            let nearest = (u / spacing) as isize;
            for spike in (nearest - 2).max(0)..(nearest + 3).min(FLUID_SPIKES as isize) {
                let index = spike as usize;
                let tall = spikes[index].max(0.0);
                let drift = 0.18 * spacing * (time * 0.35 + index as f32 * 2.1).sin();
                let centre = (index as f32 + 0.5) * spacing + drift;
                let half = spacing * (0.62 + 0.25 * tall.min(1.0));
                let along = ((u - centre) / half).abs();
                if along < 1.0 {
                    height += tall * REACH * (1.0 - along).powf(2.6);
                }
            }
            height
        })
        .collect();

    // The drops: each drifts on a slow loop of its own and swells with
    // its share of the spectrum, the bass drop the largest.
    let drops: Vec<(f32, f32, f32)> = (0..DROPS)
        .map(|drop| {
            let seed = drop as f32;
            let start = drop * FLUID_SPIKES / DROPS;
            let end = (drop + 1) * FLUID_SPIKES / DROPS;
            let energy =
                spikes[start..end].iter().map(|h| h.max(0.0)).sum::<f32>() / (end - start) as f32;
            let x = aspect * (0.5 + 0.42 * (time * (0.07 + seed * 0.013) + seed * 1.9).sin());
            let y = 0.42 + 0.3 * (time * (0.05 + seed * 0.011) + seed * 2.7).sin();
            let radius = 0.03 + 0.075 * energy * if drop == 0 { 1.4 } else { 1.0 };
            (x, y, radius)
        })
        .collect();

    let mut strength = vec![0.0f32; columns * rows];
    for row in 0..rows {
        // Height above the foot, 0 to 1.
        let up = 1.0 - (row as f32 + 0.5) / rows as f32;
        for column in 0..columns {
            let u = (column as f32 + 0.5) / columns as f32;
            let x = u * aspect;
            let mut value = (-(up - surface[column]) / POOL_FALLOFF).exp().min(8.0);
            for (drop_x, drop_y, radius) in &drops {
                let distance = (x - drop_x).powi(2) + (up - drop_y).powi(2);
                value += radius * radius / distance.max(1e-5);
            }
            strength[row * columns + column] = value.min(8.0);
        }
    }

    // Lit from the upper left, so each bulge catches a highlight on its
    // shoulder, with a brighter rim just inside the edge.
    let light = (-0.6f32, 0.8f32);
    let mut pixels = Vec::with_capacity(columns * rows);
    for row in 0..rows {
        for column in 0..columns {
            let at = |c: usize, r: usize| strength[r.min(rows - 1) * columns + c.min(columns - 1)];
            let value = at(column, row);
            let alpha = smoothstep(EDGE.0, EDGE.1, value);
            if alpha <= 0.0 {
                pixels.push(Color32::TRANSPARENT);
                continue;
            }
            // The field falls away outward, so its slope points inward.
            let across = at(column + 1, row) - at(column.saturating_sub(1), row);
            let upward = at(column, row.saturating_sub(1)) - at(column, row + 1);
            let length = (across * across + upward * upward).sqrt().max(1e-4);
            let (out_x, out_y) = (-across / length, -upward / length);
            let rim = 1.0 - smoothstep(1.0, 2.4, value);
            let shine = (out_x * light.0 + out_y * light.1).max(0.0).powf(6.0) * rim;
            let tint = swept(colours, column as f32 / columns as f32);
            let colour = tint.map(|channel| {
                let body = channel * 0.32;
                (body + (0.6 + 0.4 * channel) * shine * 0.9 + channel * 0.3 * rim).min(1.0)
            });
            pixels.push(Color32::from_rgba_unmultiplied(
                (colour[0] * 255.0) as u8,
                (colour[1] * 255.0) as u8,
                (colour[2] * 255.0) as u8,
                (alpha * ALPHA * 255.0) as u8,
            ));
        }
    }
    ColorImage::new(size, pixels)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{Duration, Instant};

    #[test]
    fn the_still_pool_fills_the_foot_and_leaves_the_top_clear() {
        let fluid = Ferrofluid::default();
        let image = field(&fluid, [64, 40], 1.6, &[[0.2, 0.9, 0.4]]);
        let alpha = |column: usize, row: usize| image.pixels()[row * 64 + column].a();
        assert!(alpha(32, 39) > 150, "the pool lies along the foot");
        assert_eq!(alpha(32, 0), 0, "the top is clear");
    }

    #[test]
    fn a_loud_bass_raises_spikes_up_the_window() {
        let mut fluid = Ferrofluid::default();
        let start = Instant::now();
        let levels = [1.0; crate::vis::WIDE_BANDS];
        for frame in 1..=20 {
            fluid.step(&levels, start + Duration::from_millis(frame * 16));
        }
        let still = field(&Ferrofluid::default(), [64, 40], 1.6, &[[1.0; 3]]);
        let loud = field(&fluid, [64, 40], 1.6, &[[1.0; 3]]);
        let covered = |image: &ColorImage| image.pixels().iter().filter(|p| p.a() > 100).count();
        assert!(covered(&loud) > covered(&still) * 2);
    }
}
