//! Pure-std 192x192 RGB egocentric sight-frame encoder for embodied agents.
//!
//! Deterministic CPU rendering (<1 ms, zero GPU, zero external crates) of a
//! compact tactical frame rotated into the agent's egocentric heading:
//! - Top 24px HUD strip: integrity bar, mode indicator, alert badge.
//! - Main 192x154 egocentric viewport centered on the agent: terrain gradient,
//!   10m/20m/30m range rings, translucent forward field-of-view cone, obstacle
//!   feeler contacts, entity markers by class, learned hazard/safe overlays.
//! - Bottom 14px activity strip + alert viewport border.
//!
//! The output is a plain RGB buffer with derived hex/PNG/SHA-256 views so any
//! downstream vision encoder (e.g. a SigLIP-class image tower) can consume it.

use crate::json::JsonValue;
use crate::security::{hex_encode, sha256_bytes};
use crate::spatial_map::{SpatialMap, HAZARD_THRESHOLD, HIGH_HAZARD_THRESHOLD};

pub const VISION_SIDE: usize = 192;
pub const FRAME_RGB_BYTES: usize = VISION_SIDE * VISION_SIDE * 3;
pub const FRAME_HEX_LEN: usize = FRAME_RGB_BYTES * 2;
pub const MAX_ENTITIES: usize = 32;

const SIDE: i32 = VISION_SIDE as i32;
const HUD_TOP: i32 = 24;
const HUD_BOTTOM: i32 = 178;
const CENTER_X: i32 = 96;
const CENTER_Y: i32 = 112;
const PX_PER_M: f64 = 2.5;

#[derive(Debug, Clone)]
pub struct RenderedScene {
    pub rgb: Vec<u8>,
    pub frame_hex: String,
    pub png: Vec<u8>,
    pub sha256: String,
    pub scene_text: String,
    pub entities_near: usize,
    pub obstacles_near: usize,
    pub tick: i64,
}

#[inline]
fn set_px(rgb: &mut [u8], x: i32, y: i32, c: [u8; 3]) {
    if (0..SIDE).contains(&x) && (0..SIDE).contains(&y) {
        let idx = ((y as usize) * VISION_SIDE + (x as usize)) * 3;
        rgb[idx] = c[0];
        rgb[idx + 1] = c[1];
        rgb[idx + 2] = c[2];
    }
}

#[inline]
fn blend_px(rgb: &mut [u8], x: i32, y: i32, c: [u8; 3], num: u16, den: u16) {
    if (0..SIDE).contains(&x) && (0..SIDE).contains(&y) && den > 0 {
        let idx = ((y as usize) * VISION_SIDE + (x as usize)) * 3;
        let inv = den.saturating_sub(num);
        for k in 0..3 {
            let cur = u16::from(rgb[idx + k]);
            let dst = u16::from(c[k]);
            rgb[idx + k] = ((cur * inv + dst * num) / den).min(255) as u8;
        }
    }
}

fn draw_rect(rgb: &mut [u8], x0: i32, y0: i32, x1: i32, y1: i32, c: [u8; 3]) {
    let lx = x0.clamp(0, SIDE);
    let rx = x1.clamp(0, SIDE);
    let ty = y0.clamp(0, SIDE);
    let by = y1.clamp(0, SIDE);
    for y in ty..by {
        for x in lx..rx {
            set_px(rgb, x, y, c);
        }
    }
}

fn draw_rect_outline(rgb: &mut [u8], x0: i32, y0: i32, x1: i32, y1: i32, c: [u8; 3]) {
    for x in x0..=x1 {
        set_px(rgb, x, y0, c);
        set_px(rgb, x, y1, c);
    }
    for y in y0..=y1 {
        set_px(rgb, x0, y, c);
        set_px(rgb, x1, y, c);
    }
}

fn draw_disc(rgb: &mut [u8], cx: i32, cy: i32, r: i32, c: [u8; 3]) {
    let r2 = r * r;
    for dy in -r..=r {
        for dx in -r..=r {
            if dx * dx + dy * dy <= r2 {
                let py = cy + dy;
                if (HUD_TOP..HUD_BOTTOM).contains(&py) {
                    set_px(rgb, cx + dx, py, c);
                }
            }
        }
    }
}

fn draw_diamond(rgb: &mut [u8], cx: i32, cy: i32, r: i32, c: [u8; 3]) {
    for dy in -r..=r {
        for dx in -r..=r {
            if dx.abs() + dy.abs() <= r {
                let py = cy + dy;
                if (HUD_TOP..HUD_BOTTOM).contains(&py) {
                    set_px(rgb, cx + dx, py, c);
                }
            }
        }
    }
}

fn draw_ring(rgb: &mut [u8], cx: i32, cy: i32, r: i32, c: [u8; 3]) {
    let outer = (r + 1) * (r + 1);
    let inner = (r - 1).max(0) * (r - 1).max(0);
    for dy in -r..=r {
        let py = cy + dy;
        if !(HUD_TOP..HUD_BOTTOM).contains(&py) {
            continue;
        }
        for dx in -r..=r {
            let d2 = dx * dx + dy * dy;
            if d2 <= outer && d2 >= inner {
                blend_px(rgb, cx + dx, py, c, 2, 5);
            }
        }
    }
}

fn draw_line_viewport(
    rgb: &mut [u8],
    x0: i32,
    y0: i32,
    x1: i32,
    y1: i32,
    c: [u8; 3],
    alpha_num: u16,
    alpha_den: u16,
) {
    let dx = (x1 - x0).abs();
    let dy = -(y1 - y0).abs();
    let sx = if x0 < x1 { 1 } else { -1 };
    let sy = if y0 < y1 { 1 } else { -1 };
    let mut err = dx + dy;
    let mut x = x0;
    let mut y = y0;
    for _ in 0..384 {
        if (HUD_TOP..HUD_BOTTOM).contains(&y) {
            blend_px(rgb, x, y, c, alpha_num, alpha_den);
        }
        if x == x1 && y == y1 {
            break;
        }
        let e2 = 2 * err;
        if e2 >= dy {
            err += dy;
            x += sx;
        }
        if e2 <= dx {
            err += dx;
            y += sy;
        }
    }
}

fn opt_vec3(v: Option<&JsonValue>) -> Option<[f64; 3]> {
    let arr = v?.as_array()?;
    if arr.len() != 3 {
        return None;
    }
    let x = arr[0].get_f64("x").or_else(|| number_of(&arr[0]))?;
    let y = arr[1].get_f64("y").or_else(|| number_of(&arr[1]))?;
    let z = arr[2].get_f64("z").or_else(|| number_of(&arr[2]))?;
    if x.is_finite() && y.is_finite() && z.is_finite() {
        Some([x, y, z])
    } else {
        None
    }
}

/// Numeric view of a bare JSON number element (arrays hold numbers, not maps).
fn number_of(v: &JsonValue) -> Option<f64> {
    match v {
        JsonValue::Int(i) => Some(*i as f64),
        JsonValue::Float(f) => Some(*f),
        _ => None,
    }
}

fn relative_sector(right_m: f64, fwd_m: f64) -> &'static str {
    let ang = right_m.atan2(fwd_m).to_degrees();
    if (-25.0..=25.0).contains(&ang) {
        "ahead"
    } else if (25.0..70.0).contains(&ang) {
        "ahead-right"
    } else if (-70.0..-25.0).contains(&ang) {
        "ahead-left"
    } else if (70.0..=115.0).contains(&ang) {
        "right"
    } else if (-115.0..=-70.0).contains(&ang) {
        "left"
    } else if ang > 115.0 {
        "behind-right"
    } else {
        "behind-left"
    }
}

fn sanitize_ascii_label(raw: &str, max_len: usize) -> String {
    raw.chars()
        .filter(|c| c.is_ascii() && !c.is_ascii_control())
        .take(max_len)
        .collect()
}

/// Render the egocentric frame from a world-state JSON document.
///
/// Expected world-state shape (all fields optional; defaults keep the render
/// deterministic):
/// ```json
/// {
///   "tick": 1234,
///   "world": "my_world", "zone": "plaza",
///   "self": {"pos": [x, y, z], "yaw": radians, "integrity": 0..100,
///             "vertical_thrust": {"active": bool, "meter": 0..1}},
///   "owner": {"pos": [x, y, z]},
///   "entities": [{"id": "...", "kind": "obstacle|npc|hostile|owner|player",
///                 "pos": [x, y, z], "alive": true, "hostile": false}]
/// }
/// ```
pub fn render_world_scene_192(world: &JsonValue, mode: &str, escaping: bool) -> RenderedScene {
    render_world_scene_192_with_map(world, mode, escaping, None)
}

/// As [`render_world_scene_192`], overlaying nearby learned hazard/safe cells
/// from a [`SpatialMap`] so the agent's brain sees its own learned map.
pub fn render_world_scene_192_with_map(
    world: &JsonValue,
    mode: &str,
    escaping: bool,
    spatial_map: Option<&SpatialMap>,
) -> RenderedScene {
    let mut rgb = vec![0u8; FRAME_RGB_BYTES];

    let tick = world.get_i64("tick").unwrap_or(0);
    let world_name = sanitize_ascii_label(world.get_str("world").unwrap_or("default"), 20);
    let zone = sanitize_ascii_label(world.get_str("zone").unwrap_or("default"), 24);
    let myself = world.get("self");
    let my_pos = opt_vec3(myself.and_then(|m| m.get("pos"))).unwrap_or([0.0, 0.0, 0.0]);
    let raw_yaw = myself.and_then(|m| m.get_f64("yaw")).unwrap_or(0.0);
    let yaw = if raw_yaw.is_finite() { raw_yaw } else { 0.0 };
    let raw_integrity = myself.and_then(|m| m.get_f64("integrity")).unwrap_or(100.0);
    let integrity = if raw_integrity.is_finite() {
        raw_integrity.clamp(0.0, 100.0)
    } else {
        100.0
    };
    let vt_active = myself
        .and_then(|m| m.get("vertical_thrust"))
        .and_then(|v| v.get_bool("active"))
        .unwrap_or(false);
    let vt_meter = myself
        .and_then(|m| m.get("vertical_thrust"))
        .and_then(|v| v.get_f64("meter"))
        .filter(|v| v.is_finite())
        .map(|v| v.clamp(0.0, 1.0))
        .unwrap_or(0.0);

    let cos_y = yaw.cos();
    let sin_y = yaw.sin();
    // Standard 3D-heading convention: forward = (-sin yaw, -cos yaw) on the XZ
    // plane, +X right when viewed from above. -Z is the global "north".
    let to_ego = |dx: f64, dz: f64| -> (f64, f64) {
        let right_m = dx * cos_y - dz * sin_y;
        let fwd_m = -dx * sin_y - dz * cos_y;
        (right_m, fwd_m)
    };
    let to_screen = |right_m: f64, fwd_m: f64| -> (i32, i32) {
        let sx = (f64::from(CENTER_X) + right_m * PX_PER_M).round() as i32;
        let sy = (f64::from(CENTER_Y) - fwd_m * PX_PER_M).round() as i32;
        (sx, sy)
    };

    // 1. Viewport terrain & horizon gradient.
    for y in HUD_TOP..HUD_BOTTOM {
        let t = (y - HUD_TOP) as u16;
        let (r, g, b) = if y < HUD_TOP + 18 {
            (26u8 + (t as u8) / 2, 34u8 + (t as u8) / 2, 52u8)
        } else {
            let d = (y - (HUD_TOP + 18)) as u16;
            let rr = (60u16.saturating_sub(d / 8)).min(255) as u8;
            let gg = (46u16.saturating_sub(d / 10)).min(255) as u8;
            let bb = (30u16.saturating_sub(d / 12)).min(255) as u8;
            (rr, gg, bb)
        };
        for x in 0..SIDE {
            set_px(&mut rgb, x, y, [r, g, b]);
        }
    }

    // 2. Forward FOV cone (+/- 42 deg) + range rings (10m, 20m, 30m).
    for y in HUD_TOP..CENTER_Y {
        let dy = CENTER_Y - y;
        let half_w = ((dy as f64) * 0.90) as i32;
        for x in (CENTER_X - half_w).max(0)..=(CENTER_X + half_w).min(SIDE - 1) {
            blend_px(&mut rgb, x, y, [56, 170, 220], 1, 7);
        }
    }
    draw_ring(&mut rgb, CENTER_X, CENTER_Y, 25, [120, 96, 60]);
    draw_ring(&mut rgb, CENTER_X, CENTER_Y, 50, [110, 88, 56]);
    draw_ring(&mut rgb, CENTER_X, CENTER_Y, 75, [96, 78, 48]);

    // 3. Global north (-Z) compass indicator on the outer ring.
    let (nr, nf) = to_ego(0.0, -30.0);
    let (nx, ny) = to_screen(nr, nf);
    let ncx = nx.clamp(6, SIDE - 7);
    let ncy = ny.clamp(HUD_TOP + 6, HUD_BOTTOM - 7);
    draw_diamond(&mut rgb, ncx, ncy, 4, [240, 224, 150]);
    set_px(&mut rgb, ncx, ncy, [255, 255, 255]);

    // 3b. Learned hazard/safe overlay so the agent sees its own spatial map.
    let mut learned_summary: Option<(usize, usize, u64)> = None;
    if let Some(smap) = spatial_map {
        let zkey = SpatialMap::zone_key(&world_name, &zone);
        let (haz_cnt, safe_cnt, _) = smap.zone_counts(&zkey);
        if haz_cnt > 0 || safe_cnt > 0 {
            learned_summary = Some((haz_cnt, safe_cnt, smap.total_avoidances()));
        }
        for ([cx, cz], eff_haz, is_safe) in smap.nearby_cells_for_vision(&zkey, my_pos, 32.0) {
            let (rm, fm) = to_ego(cx - my_pos[0], cz - my_pos[2]);
            let (sx, sy) = to_screen(rm, fm);
            if eff_haz >= HAZARD_THRESHOLD {
                let col = if eff_haz >= HIGH_HAZARD_THRESHOLD {
                    [204, 76, 30]
                } else {
                    [156, 72, 36]
                };
                for dy in -2..=2 {
                    let py = sy + dy;
                    if (HUD_TOP..HUD_BOTTOM).contains(&py) {
                        for dx in -2..=2 {
                            blend_px(&mut rgb, sx + dx, py, col, 3, 5);
                        }
                    }
                }
            } else if is_safe {
                for dy in -1..=1 {
                    let py = sy + dy;
                    if (HUD_TOP..HUD_BOTTOM).contains(&py) {
                        for dx in -1..=1 {
                            blend_px(&mut rgb, sx + dx, py, [42, 118, 98], 2, 7);
                        }
                    }
                }
            }
        }
    }

    // 4. Entities: obstacles, hostiles, neutral actors, and the owner beacon.
    let mut entities_near = 0usize;
    let mut obstacles_near = 0usize;
    let mut closest_hostile: Option<(f64, String, &'static str)> = None;
    let mut closest_obstacle: Option<(f64, &'static str)> = None;
    let mut closest_npc: Option<(f64, String, &'static str)> = None;
    let mut close_combat = false;

    if let Some(arr) = world.get("entities").and_then(|e| e.as_array()) {
        for ent in arr.iter().take(MAX_ENTITIES) {
            let Some(epos) = opt_vec3(ent.get("pos")) else {
                continue;
            };
            let dx = epos[0] - my_pos[0];
            let dz = epos[2] - my_pos[2];
            let dist = dx.hypot(dz);
            let kind = ent.get_str("kind").unwrap_or("npc");
            let eid = sanitize_ascii_label(ent.get_str("id").unwrap_or("ent"), 24);
            let alive = ent.get_bool("alive").unwrap_or(true);
            let hostile = ent.get_bool("hostile").unwrap_or(false);
            let (rm, fm) = to_ego(dx, dz);
            let (sx, sy) = to_screen(rm, fm);
            let sec = relative_sector(rm, fm);

            if matches!(kind, "obstacle" | "wall" | "pillar") {
                obstacles_near += 1;
                if closest_obstacle.is_none_or(|(cd, _)| dist < cd) {
                    closest_obstacle = Some((dist, sec));
                }
                let col = if dist < 2.8 {
                    [255, 168, 64]
                } else {
                    [168, 184, 200]
                };
                draw_line_viewport(&mut rgb, CENTER_X, CENTER_Y, sx, sy, col, 2, 5);
                draw_rect(
                    &mut rgb,
                    sx - 4,
                    (sy - 4).max(HUD_TOP),
                    sx + 5,
                    (sy + 5).min(HUD_BOTTOM),
                    col,
                );
                if dist < 2.8 {
                    set_px(&mut rgb, sx, sy.clamp(HUD_TOP, HUD_BOTTOM - 1), [255, 255, 255]);
                }
            } else if kind == "owner" || kind == "player" {
                // Drawn below via the canonical owner beacon so it stays on top.
            } else if alive && hostile {
                entities_near += 1;
                if dist < 12.0 {
                    close_combat = true;
                }
                if closest_hostile.as_ref().is_none_or(|(cd, _, _)| dist < *cd) {
                    closest_hostile = Some((dist, eid, sec));
                }
                if dist < 15.0 {
                    draw_line_viewport(&mut rgb, CENTER_X, CENTER_Y, sx, sy, [255, 48, 48], 3, 5);
                }
                let rad = if dist < 10.0 { 7 } else { 5 };
                draw_diamond(&mut rgb, sx, sy, rad, [255, 36, 36]);
                draw_diamond(&mut rgb, sx, sy, 2, [255, 236, 236]);
            } else if alive {
                entities_near += 1;
                if closest_npc.as_ref().is_none_or(|(cd, _, _)| dist < *cd) {
                    closest_npc = Some((dist, eid, sec));
                }
                draw_disc(&mut rgb, sx, sy, 4, [242, 190, 56]);
                set_px(&mut rgb, sx, sy.clamp(HUD_TOP, HUD_BOTTOM - 1), [255, 248, 210]);
            }
        }
    }

    // 5. Owner beacon (in-view) or clamped directional edge marker.
    let mut owner_dist_m: Option<f64> = None;
    let mut owner_sector: Option<&'static str> = None;
    if let Some(opos) = opt_vec3(world.get("owner").and_then(|o| o.get("pos"))) {
        let dx = opos[0] - my_pos[0];
        let dz = opos[2] - my_pos[2];
        let dist = dx.hypot(dz);
        owner_dist_m = Some((dist * 10.0).round() / 10.0);
        let (rm, fm) = to_ego(dx, dz);
        owner_sector = Some(relative_sector(rm, fm));
        let (sx, sy) = to_screen(rm, fm);
        let on_screen = (4..SIDE - 4).contains(&sx) && (HUD_TOP + 4..HUD_BOTTOM - 4).contains(&sy);
        if on_screen {
            draw_disc(&mut rgb, sx, sy, 6, [32, 248, 108]);
            draw_disc(&mut rgb, sx, sy, 2, [240, 255, 245]);
        } else {
            let ex = sx.clamp(7, SIDE - 8);
            let ey = sy.clamp(HUD_TOP + 7, HUD_BOTTOM - 8);
            draw_diamond(&mut rgb, ex, ey, 5, [32, 248, 108]);
            set_px(&mut rgb, ex, ey, [255, 255, 255]);
        }
    }

    // 6. Self chevron pointing up (heading) + status marker at center.
    draw_disc(&mut rgb, CENTER_X, CENTER_Y, 6, [44, 198, 248]);
    for k in 0..=8 {
        let half = (8 - k) / 2;
        for dx in -half..=half {
            set_px(&mut rgb, CENTER_X + dx, CENTER_Y - 3 - k, [180, 244, 255]);
        }
    }
    set_px(&mut rgb, CENTER_X, CENTER_Y - 11, [255, 255, 255]);
    draw_rect(
        &mut rgb,
        CENTER_X + 7,
        CENTER_Y - 12,
        CENTER_X + 10,
        CENTER_Y + 2,
        [64, 168, 255],
    );
    draw_rect(
        &mut rgb,
        CENTER_X + 8,
        CENTER_Y - 11,
        CENTER_X + 9,
        CENTER_Y + 1,
        [220, 246, 255],
    );

    // 7. Top 24px HUD strip (integrity bar, mode bar, alert badge).
    draw_rect(&mut rgb, 0, 0, SIDE, HUD_TOP, [14, 20, 30]);
    draw_rect(&mut rgb, 0, HUD_TOP - 1, SIDE, HUD_TOP, [56, 74, 96]);
    draw_rect(&mut rgb, 6, 6, 92, 18, [34, 42, 54]);
    let integ_w = ((integrity / 100.0) * 84.0).round() as i32;
    let integ_col = if integrity > 50.0 {
        [44, 224, 108]
    } else if integrity > 25.0 {
        [244, 188, 44]
    } else {
        [255, 48, 48]
    };
    if integ_w > 0 {
        draw_rect(&mut rgb, 7, 7, 7 + integ_w.min(84), 17, integ_col);
    }
    draw_rect_outline(&mut rgb, 6, 6, 91, 17, [120, 140, 162]);

    let mode_col = match mode {
        "roam" => [48, 214, 255],
        "follow" => [48, 232, 128],
        "guard" => [244, 198, 52],
        "hold" => [248, 140, 44],
        _ => [160, 176, 192],
    };
    draw_rect(&mut rgb, 100, 6, 164, 18, mode_col);
    draw_rect_outline(&mut rgb, 100, 6, 163, 17, [220, 236, 248]);
    if vt_active || vt_meter > 0.0 {
        draw_rect(&mut rgb, 100, 20, 164, 23, [26, 36, 48]);
        let fw = (vt_meter * 64.0).round() as i32;
        let fcol = if vt_active {
            [220, 248, 255]
        } else if vt_meter >= 0.25 {
            [56, 204, 255]
        } else {
            [248, 128, 44]
        };
        if fw > 0 {
            draw_rect(&mut rgb, 100, 20, 100 + fw.min(64), 23, fcol);
        }
    }

    let alert_col = if close_combat {
        [255, 36, 36]
    } else if escaping {
        [255, 148, 32]
    } else {
        [40, 152, 196]
    };
    draw_rect(&mut rgb, 170, 6, 186, 18, alert_col);
    draw_rect_outline(&mut rgb, 170, 6, 185, 17, [230, 240, 250]);

    // 8. Bottom 14px activity strip + alert border.
    draw_rect(&mut rgb, 0, HUD_BOTTOM, SIDE, SIDE, [14, 20, 30]);
    draw_rect(&mut rgb, 0, HUD_BOTTOM, SIDE, HUD_BOTTOM + 1, [56, 74, 96]);
    let strip_col = if close_combat {
        [255, 48, 48]
    } else if escaping {
        [255, 156, 40]
    } else if entities_near > 0 {
        [216, 120, 44]
    } else {
        [48, 188, 140]
    };
    draw_rect(&mut rgb, 8, HUD_BOTTOM + 4, SIDE - 8, SIDE - 4, strip_col);
    if close_combat || escaping {
        let bcol = if close_combat {
            [255, 36, 36]
        } else {
            [255, 148, 32]
        };
        draw_rect_outline(&mut rgb, 0, HUD_TOP, SIDE - 1, HUD_BOTTOM - 1, bcol);
        draw_rect_outline(&mut rgb, 1, HUD_TOP + 1, SIDE - 2, HUD_BOTTOM - 2, bcol);
    }

    // 9. Compact structured scene description for logs and downstream encoders.
    let mut parts = Vec::new();
    parts.push(format!(
        "{}/{} pos=({:.1},{:.1}) yaw={:.2} integrity={:.0} mode={}",
        world_name, zone, my_pos[0], my_pos[2], yaw, integrity, mode
    ));
    if let Some((d, eid, sec)) = closest_hostile {
        parts.push(format!(
            "HOSTILE {} {:.1}m {} (total={})",
            eid, d, sec, entities_near
        ));
    } else {
        parts.push("hostiles=0".to_string());
    }
    if let Some((d, sec)) = closest_obstacle {
        parts.push(format!("obstacle {:.1}m {} (walls={})", d, sec, obstacles_near));
    }
    if let Some((d, eid, sec)) = closest_npc {
        parts.push(format!("npc {} {:.1}m {}", eid, d, sec));
    }
    if let (Some(od), Some(osec)) = (owner_dist_m, owner_sector) {
        parts.push(format!("owner {:.1}m {}", od, osec));
    }
    if escaping {
        parts.push("ESCAPING".to_string());
    }
    if vt_active {
        parts.push(format!("VERTICAL_THRUST {:.0}%", vt_meter * 100.0));
    }
    if let Some((hc, sc, av)) = learned_summary {
        parts.push(format!("map=H{}/S{} av={}", hc, sc, av));
    }
    let scene_text: String = parts.join(" | ").chars().take(300).collect();

    let frame_hex = hex_encode(&rgb);
    let sha256 = sha256_bytes(&rgb);
    let png = encode_png_rgb(VISION_SIDE as u32, VISION_SIDE as u32, &rgb).unwrap_or_default();

    RenderedScene {
        rgb,
        frame_hex,
        png,
        sha256,
        scene_text,
        entities_near,
        obstacles_near,
        tick,
    }
}

/// Encode a raw RGB buffer as a minimal valid PNG (truecolor, no filtering),
/// with pure std CRC32 and Adler-32. Returns None on size mismatch.
pub fn encode_png_rgb(width: u32, height: u32, rgb: &[u8]) -> Option<Vec<u8>> {
    if rgb.len() != (width as usize) * (height as usize) * 3 {
        return None;
    }
    let mut raw = Vec::with_capacity((width as usize + 1) * height as usize);
    for y in 0..height as usize {
        raw.push(0u8); // filter type 0 (None)
        let row = &rgb[y * width as usize * 3..(y + 1) * width as usize * 3];
        raw.extend_from_slice(row);
    }

    fn crc32(data: &[u8]) -> u32 {
        let mut crc = 0xFFFF_FFFFu32;
        for &b in data {
            crc ^= b as u32;
            for _ in 0..8 {
                let mask = (crc & 1).wrapping_neg();
                crc = (crc >> 1) ^ (0xEDB8_8320 & mask);
            }
        }
        !crc
    }

    fn chunk(tag: &[u8; 4], data: &[u8]) -> Vec<u8> {
        let mut out = Vec::with_capacity(data.len() + 12);
        out.extend_from_slice(&(data.len() as u32).to_be_bytes());
        out.extend_from_slice(tag);
        out.extend_from_slice(data);
        let mut crc_input = Vec::with_capacity(tag.len() + data.len());
        crc_input.extend_from_slice(tag);
        crc_input.extend_from_slice(data);
        out.extend_from_slice(&crc32(&crc_input).to_be_bytes());
        out
    }

    let mut png = Vec::with_capacity(raw.len() + 128);
    png.extend_from_slice(&[0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A]);
    let mut ihdr = Vec::with_capacity(13);
    ihdr.extend_from_slice(&width.to_be_bytes());
    ihdr.extend_from_slice(&height.to_be_bytes());
    ihdr.push(8); // bit depth
    ihdr.push(2); // color type truecolor
    ihdr.push(0); // compression
    ihdr.push(0); // filter
    ihdr.push(0); // interlace
    png.extend_from_slice(&chunk(b"IHDR", &ihdr));

    // Stored (uncompressed) DEFLATE blocks for the scanlines.
    let mut idat = Vec::with_capacity(raw.len() + 16);
    idat.push(0x78);
    idat.push(0x01);
    let mut offset = 0usize;
    while offset < raw.len() {
        let take = (raw.len() - offset).min(65535);
        let last = offset + take >= raw.len();
        idat.push(if last { 1 } else { 0 });
        idat.extend_from_slice(&(take as u16).to_le_bytes());
        idat.extend_from_slice(&(!(take as u16)).to_le_bytes());
        idat.extend_from_slice(&raw[offset..offset + take]);
        offset += take;
    }
    let mut adler_a: u32 = 1;
    let mut adler_b: u32 = 0;
    for &b in &raw {
        adler_a = (adler_a + b as u32) % 65521;
        adler_b = (adler_b + adler_a) % 65521;
    }
    idat.extend_from_slice(&((adler_b << 16) | adler_a).to_be_bytes());
    png.extend_from_slice(&chunk(b"IDAT", &idat));
    png.extend_from_slice(&chunk(b"IEND", &[]));
    Some(png)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::json::strict_parse;

    fn sample_world() -> JsonValue {
        strict_parse(
            r#"{
              "tick": 42,
              "world": "demo", "zone": "plaza",
              "self": {"pos": [0.0, 0.0, 0.0], "yaw": 0.0, "integrity": 88.0,
                        "vertical_thrust": {"active": true, "meter": 0.5}},
              "owner": {"pos": [3.0, 0.0, 3.0]},
              "entities": [
                {"id": "wall_a", "kind": "obstacle", "pos": [0.0, 0.0, -4.0]},
                {"id": "drone1", "kind": "npc", "hostile": true, "pos": [5.0, 0.0, -8.0], "alive": true},
                {"id": "bot2", "kind": "npc", "pos": [-6.0, 0.0, -3.0], "alive": true}
              ]
            }"#,
        )
        .unwrap()
    }

    #[test]
    fn frame_dimensions_and_hex_len() {
        let scene = render_world_scene_192(&sample_world(), "roam", false);
        assert_eq!(scene.rgb.len(), FRAME_RGB_BYTES);
        assert_eq!(scene.frame_hex.len(), FRAME_HEX_LEN);
        assert_eq!(scene.sha256.len(), 64);
        assert_eq!(scene.tick, 42);
        assert_eq!(scene.obstacles_near, 1);
        assert_eq!(scene.entities_near, 2);
        assert!(scene.scene_text.contains("VERTICAL_THRUST"));
    }

    #[test]
    fn png_magic_and_size() {
        let scene = render_world_scene_192(&sample_world(), "follow", true);
        assert!(scene.png.len() > 100);
        assert_eq!(&scene.png[..8], &[0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A]);
    }

    #[test]
    fn deterministic_render() {
        let w = sample_world();
        let a = render_world_scene_192(&w, "roam", false);
        let b = render_world_scene_192(&w, "roam", false);
        assert_eq!(a.sha256, b.sha256);
        assert_eq!(a.frame_hex, b.frame_hex);
    }

    #[test]
    fn alert_border_on_escape() {
        // Escaping changes the alert chrome only when no hostile is in close
        // combat; use the no-entity world to isolate the escape visuals.
        let mut w = sample_world();
        if let JsonValue::Obj(ref mut m) = w {
            m.remove("entities");
        }
        let calm = render_world_scene_192(&w, "roam", false);
        let alert = render_world_scene_192(&w, "roam", true);
        assert_ne!(calm.sha256, alert.sha256);
    }

    #[test]
    fn vertical_thrust_visibility_toggles_frame() {
        let mut w = sample_world();
        if let JsonValue::Obj(ref mut m) = w {
            let mut self_v = m.get_mut("self").cloned().unwrap();
            if let JsonValue::Obj(ref mut sv) = self_v {
                sv.insert(
                    "vertical_thrust".to_string(),
                    strict_parse(r#"{"active": false, "meter": 0.0}"#).unwrap(),
                );
            }
            m.insert("self".to_string(), self_v);
        }
        let with_vt = render_world_scene_192(&sample_world(), "roam", false);
        let without_vt = render_world_scene_192(&w, "roam", false);
        assert_ne!(with_vt.sha256, without_vt.sha256);
        assert!(with_vt.scene_text.contains("VERTICAL_THRUST"));
        assert!(!without_vt.scene_text.contains("VERTICAL_THRUST"));
    }

    #[test]
    fn scene_text_is_pure_ascii() {
        let scene = render_world_scene_192(&sample_world(), "guard", false);
        assert!(scene.scene_text.is_ascii());
    }

    #[test]
    fn map_overlay_changes_frame() {
        let mut m = SpatialMap::new();
        let zk = SpatialMap::zone_key("demo", "plaza");
        for _ in 0..3 {
            m.observe_obstacle_hit(&zk, 0.0, -4.0);
        }
        let w = sample_world();
        let plain = render_world_scene_192(&w, "roam", false);
        let overlaid = render_world_scene_192_with_map(&w, "roam", false, Some(&m));
        assert_ne!(plain.sha256, overlaid.sha256);
        assert!(overlaid.scene_text.contains("map=H"));
    }
}
