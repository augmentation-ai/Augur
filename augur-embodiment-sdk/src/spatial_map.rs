//! Generic 2m x 2m XZ-grid spatial hazard & safe-corridor learning map.
//!
//! Pure-std re-implementation of the embodiment-daemon spatial-learning design:
//! a bounded grid per `world/zone` learned from three deterministic signals:
//! 1. Static obstacle feeler contacts (`observe_obstacle_hit`).
//! 2. Stall / blocked-pocket escapes (`observe_stuck`), which mark the blocked
//!    cell directly ahead of the intended movement heading.
//! 3. Clean traversal (`observe_safe_traverse`), which reinforces walkable
//!    corridors and gradually heals stale one-off bumps.
//!
//! Persists atomically (`0600`) under strict zone/cell caps so memory and disk
//! stay small and deterministic. Contains nothing simulation-specific: callers
//! supply their own world and zone names.

use std::collections::BTreeMap;
use std::path::Path;

use crate::json::{strict_parse, JsonValue};
use crate::security::{
    atomic_write_json_0600, read_regular_nofollow, validate_state_dir, Result,
};

/// Grid cell edge length in meters.
pub const CELL_SIZE_M: f64 = 2.0;
/// Maximum zones retained (LRU by newest step).
pub const MAX_ZONES: usize = 16;
/// Maximum cells retained per zone (hazards evicted last).
pub const MAX_CELLS_PER_ZONE: usize = 512;
/// Absolute coordinate bound (meters) accepted from callers.
pub const MAX_COORD_M: f64 = 100_000.0;
/// Effective hazard score at which a cell counts as hazardous.
pub const HAZARD_THRESHOLD: f64 = 1.2;
/// Effective hazard score at which a cell counts as high-hazard.
pub const HIGH_HAZARD_THRESHOLD: f64 = 2.0;
const MAX_PERSIST_BYTES: usize = 1024 * 1024;
pub const SPATIAL_MAP_FILENAME: &str = "augur_embodiment_spatial_map.json";
pub const SPATIAL_MAP_SCHEMA: &str = "augur.embodiment-spatial-map/1";

#[derive(Debug, Clone)]
pub struct SpatialCell {
    pub hazard: f64,
    pub safe: f64,
    pub obstacle_hits: u32,
    pub stuck_hits: u32,
    pub visits: u32,
    pub last_step: u64,
}

impl Default for SpatialCell {
    fn default() -> Self {
        Self {
            hazard: 0.0,
            safe: 0.0,
            obstacle_hits: 0,
            stuck_hits: 0,
            visits: 0,
            last_step: 0,
        }
    }
}

impl SpatialCell {
    /// Hazard minus the safe-corridor discount, floored at zero.
    pub fn effective_hazard(&self) -> f64 {
        if !self.hazard.is_finite() || !self.safe.is_finite() {
            return 0.0;
        }
        (self.hazard - 0.35 * self.safe).max(0.0)
    }

    pub fn is_hazard(&self) -> bool {
        self.effective_hazard() >= HAZARD_THRESHOLD
    }

    pub fn is_safe(&self) -> bool {
        self.safe >= 1.0 && self.effective_hazard() < 0.6
    }
}

#[derive(Debug, Clone, Default)]
pub struct SpatialMap {
    zones: BTreeMap<String, BTreeMap<(i32, i32), SpatialCell>>,
    total_obstacle_hits: u64,
    total_stuck_events: u64,
    total_avoidances: u64,
    total_safe_steps: u64,
    step_counter: u64,
    dirty: bool,
}

fn round3(v: f64) -> f64 {
    if v.is_finite() {
        (v * 1000.0).round() / 1000.0
    } else {
        0.0
    }
}

impl SpatialMap {
    pub fn new() -> Self {
        Self::default()
    }

    /// Canonical zone key `<world>/<zone>` from two free-form names. Sanitized
    /// to ASCII alphanumeric plus '_' and '-', 22 chars each; defaults are
    /// caller-agnostic ("default/default") rather than any specific world.
    pub fn zone_key(world: &str, zone: &str) -> String {
        let clean = |raw: &str, fallback: &str| -> String {
            let s: String = raw
                .trim()
                .to_ascii_lowercase()
                .chars()
                .filter(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '-'))
                .take(22)
                .collect();
            if s.is_empty() {
                fallback.to_string()
            } else {
                s
            }
        };
        format!("{}/{}", clean(world, "default"), clean(zone, "default"))
    }

    pub fn world_to_cell(x: f64, z: f64) -> Option<(i32, i32)> {
        if !x.is_finite() || !z.is_finite() || x.abs() > MAX_COORD_M || z.abs() > MAX_COORD_M {
            return None;
        }
        Some(((x / CELL_SIZE_M).floor() as i32, (z / CELL_SIZE_M).floor() as i32))
    }

    pub fn cell_center(ix: i32, iz: i32) -> [f64; 2] {
        [
            (f64::from(ix) + 0.5) * CELL_SIZE_M,
            (f64::from(iz) + 0.5) * CELL_SIZE_M,
        ]
    }

    pub fn is_dirty(&self) -> bool {
        self.dirty
    }

    pub fn total_avoidances(&self) -> u64 {
        self.total_avoidances
    }

    /// (hazard_cells, safe_cells, total_cells) for one zone key.
    pub fn zone_counts(&self, zone_key: &str) -> (usize, usize, usize) {
        let Some(cells) = self.zones.get(zone_key) else {
            return (0, 0, 0);
        };
        let mut haz = 0usize;
        let mut safe = 0usize;
        for c in cells.values() {
            if c.is_hazard() {
                haz += 1;
            } else if c.is_safe() {
                safe += 1;
            }
        }
        (haz, safe, cells.len())
    }

    fn touch_cell(&mut self, zone_key: &str, key: (i32, i32)) -> &mut SpatialCell {
        self.step_counter = self.step_counter.wrapping_add(1);
        let step_now = self.step_counter;
        if !self.zones.contains_key(zone_key) && self.zones.len() >= MAX_ZONES {
            let oldest = self
                .zones
                .iter()
                .min_by_key(|(_, m)| m.values().map(|c| c.last_step).max().unwrap_or(0))
                .map(|(k, _)| k.clone());
            if let Some(evict_z) = oldest {
                self.zones.remove(&evict_z);
            }
        }
        let zmap = self.zones.entry(zone_key.to_string()).or_default();
        if !zmap.contains_key(&key) && zmap.len() >= MAX_CELLS_PER_ZONE {
            // Preserve learned hazard cells over casual safe cells when evicting.
            let victim = zmap
                .iter()
                .min_by_key(|(_, c)| {
                    let haz_tier = (c.effective_hazard() * 100.0).clamp(0.0, 10_000.0) as u64;
                    (haz_tier, c.last_step)
                })
                .map(|(k, _)| *k);
            if let Some(vk) = victim {
                zmap.remove(&vk);
            }
        }
        let cell = zmap.entry(key).or_default();
        cell.last_step = step_now;
        cell
    }

    pub fn hazard_at(&self, zone_key: &str, x: f64, z: f64) -> f64 {
        let Some(key) = Self::world_to_cell(x, z) else {
            return 0.0;
        };
        self.zones
            .get(zone_key)
            .and_then(|m| m.get(&key))
            .map(SpatialCell::effective_hazard)
            .unwrap_or(0.0)
    }

    pub fn visits_at(&self, zone_key: &str, x: f64, z: f64) -> u32 {
        let Some(key) = Self::world_to_cell(x, z) else {
            return 0;
        };
        self.zones
            .get(zone_key)
            .and_then(|m| m.get(&key))
            .map(|c| c.visits)
            .unwrap_or(0)
    }

    /// Record a caller-reported static obstacle feeler contact at a world point.
    pub fn observe_obstacle_hit(&mut self, zone_key: &str, wx: f64, wz: f64) {
        let Some(key) = Self::world_to_cell(wx, wz) else {
            return;
        };
        let cell = self.touch_cell(zone_key, key);
        cell.hazard = (cell.hazard + 1.2).clamp(0.0, 10.0);
        cell.obstacle_hits = cell.obstacle_hits.saturating_add(1);
        self.total_obstacle_hits = self.total_obstacle_hits.wrapping_add(1);
        self.dirty = true;
    }

    /// Record a stall or blocked-pocket escape: marks the blocked cell directly
    /// ahead of the intended heading (1.6 m far mark, 0.7 m near mark).
    pub fn observe_stuck(
        &mut self,
        zone_key: &str,
        my_pos: [f64; 3],
        dir_x: f64,
        dir_z: f64,
        severe: bool,
    ) {
        if !my_pos[0].is_finite()
            || !my_pos[2].is_finite()
            || !dir_x.is_finite()
            || !dir_z.is_finite()
        {
            return;
        }
        let mag = dir_x.hypot(dir_z);
        if mag <= 0.05 {
            return;
        }
        let ux = dir_x / mag;
        let uz = dir_z / mag;
        let far_x = my_pos[0] + ux * 1.6;
        let far_z = my_pos[2] + uz * 1.6;
        let primary_delta = if severe { 2.5 } else { 1.6 };
        let far_key = Self::world_to_cell(far_x, far_z);
        if let Some(k) = far_key {
            let cell = self.touch_cell(zone_key, k);
            cell.hazard = (cell.hazard + primary_delta).clamp(0.0, 10.0);
            cell.stuck_hits = cell.stuck_hits.saturating_add(1);
        }
        let near_x = my_pos[0] + ux * 0.7;
        let near_z = my_pos[2] + uz * 0.7;
        if let Some(nk) = Self::world_to_cell(near_x, near_z) {
            if Some(nk) != far_key {
                let near_delta = if severe { 1.0 } else { 0.6 };
                let cell = self.touch_cell(zone_key, nk);
                cell.hazard = (cell.hazard + near_delta).clamp(0.0, 10.0);
                cell.stuck_hits = cell.stuck_hits.saturating_add(1);
            }
        }
        self.total_stuck_events = self.total_stuck_events.wrapping_add(1);
        self.dirty = true;
    }

    /// Record clean, unobstructed movement across a cell; reinforces walkable
    /// corridors and gradually clears stale one-off transient hazards.
    pub fn observe_safe_traverse(&mut self, zone_key: &str, my_pos: [f64; 3]) {
        let Some(key) = Self::world_to_cell(my_pos[0], my_pos[2]) else {
            return;
        };
        let existed = self.zones.get(zone_key).is_some_and(|m| m.contains_key(&key));
        let cell = self.touch_cell(zone_key, key);
        let prev_haz = cell.hazard;
        cell.safe = (cell.safe + 0.35).clamp(0.0, 10.0);
        cell.hazard = (cell.hazard - 0.20).clamp(0.0, 10.0);
        cell.visits = cell.visits.saturating_add(1);
        let mark_dirty = !existed || (prev_haz > 0.0 && cell.hazard == 0.0) || (cell.visits % 6 == 0);
        self.total_safe_steps = self.total_safe_steps.wrapping_add(1);
        if mark_dirty {
            self.dirty = true;
        }
    }

    /// Compute proactive steering repulsion + forward lookahead deflection
    /// around learned hazard cells BEFORE the agent makes contact again.
    /// Returns `(steer_xz, applied)`; `applied == false` means "keep desired
    /// heading" (including an exact zero-vector result when no hazard is near).
    pub fn repulsion_and_lookahead(
        &mut self,
        zone_key: &str,
        my_pos: [f64; 3],
        desired_x: f64,
        desired_z: f64,
    ) -> ([f64; 2], bool) {
        let Some((cx0, cz0)) = Self::world_to_cell(my_pos[0], my_pos[2]) else {
            return ([0.0, 0.0], false);
        };
        if !desired_x.is_finite() || !desired_z.is_finite() {
            return ([0.0, 0.0], false);
        }
        let mut rx = 0.0;
        let mut rz = 0.0;

        if let Some(cells) = self.zones.get(zone_key) {
            for dz in -2..=2 {
                for dx in -2..=2 {
                    let Some(ix) = cx0.checked_add(dx) else {
                        continue;
                    };
                    let Some(iz) = cz0.checked_add(dz) else {
                        continue;
                    };
                    let Some(cell) = cells.get(&(ix, iz)) else {
                        continue;
                    };
                    let eff = cell.effective_hazard();
                    if eff < HAZARD_THRESHOLD {
                        continue;
                    }
                    let [ccx, ccz] = Self::cell_center(ix, iz);
                    let vx = my_pos[0] - ccx;
                    let vz = my_pos[2] - ccz;
                    let d = vx.hypot(vz);
                    if d > 0.05 && d < 3.6 {
                        let strength = ((3.6 - d) / 3.6) * (eff / 3.5).min(1.4);
                        rx += (vx / d) * strength;
                        rz += (vz / d) * strength;
                    }
                }
            }
        }

        // Proactive forward corridor lookahead: if 2.0 m - 3.0 m straight ahead
        // is a learned hazard, bend smoothly toward the clearer +/-60 deg side
        // BEFORE contact.
        let dmag = desired_x.hypot(desired_z);
        if dmag > 0.20 {
            let ux = desired_x / dmag;
            let uz = desired_z / dmag;
            let h_near = self.hazard_at(zone_key, my_pos[0] + ux * 2.0, my_pos[2] + uz * 2.0);
            let h_far = self.hazard_at(zone_key, my_pos[0] + ux * 3.0, my_pos[2] + uz * 3.0) * 0.7;
            let fwd_haz = h_near.max(h_far);
            if fwd_haz >= 1.5 {
                let cos60 = 0.5_f64;
                let sin60 = 0.866_025_403_784_438_6_f64;
                let lx = ux * cos60 - uz * sin60;
                let lz = ux * sin60 + uz * cos60;
                let rx_side = ux * cos60 + uz * sin60;
                let rz_side = -ux * sin60 + uz * cos60;
                let left_haz = self.hazard_at(zone_key, my_pos[0] + lx * 2.4, my_pos[2] + lz * 2.4);
                let right_haz =
                    self.hazard_at(zone_key, my_pos[0] + rx_side * 2.4, my_pos[2] + rz_side * 2.4);
                let choose_left = if (left_haz - right_haz).abs() > 0.15 {
                    left_haz < right_haz
                } else {
                    ((cx0 ^ cz0) & 1) == 0
                };
                let (sx, sz) = if choose_left { (lx, lz) } else { (rx_side, rz_side) };
                rx += sx * 0.90;
                rz += sz * 0.90;
                if fwd_haz >= 2.5 {
                    rx -= ux * 0.45;
                    rz -= uz * 0.45;
                }
            }
        }

        let rmag = rx.hypot(rz);
        if !rmag.is_finite() || rmag <= 0.12 {
            return ([0.0, 0.0], false);
        }
        if rmag > 1.35 {
            let scale = 1.35 / rmag;
            rx *= scale;
            rz *= scale;
        }
        self.total_avoidances = self.total_avoidances.wrapping_add(1);
        ([rx, rz], true)
    }

    /// Score a straight-line candidate corridor from `(ax, az)` to `(bx, bz)`
    /// against learned hazards; returns `(hazard_score, destination_visits)`.
    pub fn path_hazard_score(
        &self,
        zone_key: &str,
        ax: f64,
        az: f64,
        bx: f64,
        bz: f64,
    ) -> (f64, u32) {
        if !ax.is_finite() || !az.is_finite() || !bx.is_finite() || !bz.is_finite() {
            return (100.0, 0);
        }
        let mut total_haz = 0.0;
        for i in 1..=8 {
            let t = i as f64 / 8.0;
            let px = ax + (bx - ax) * t;
            let pz = az + (bz - az) * t;
            let h = self.hazard_at(zone_key, px, pz);
            if h >= HIGH_HAZARD_THRESHOLD {
                total_haz += h * 2.0;
            } else if h >= HAZARD_THRESHOLD {
                total_haz += h;
            }
        }
        let end_h = self.hazard_at(zone_key, bx, bz);
        if end_h >= HAZARD_THRESHOLD {
            total_haz += end_h * 2.0;
        }
        (total_haz, self.visits_at(zone_key, bx, bz))
    }

    /// Up to 96 nearby learned cells `(center_xz, effective_hazard, is_safe)`
    /// sorted nearest-first for egocentric frame overlays.
    pub fn nearby_cells_for_vision(
        &self,
        zone_key: &str,
        my_pos: [f64; 3],
        max_dist_m: f64,
    ) -> Vec<([f64; 2], f64, bool)> {
        if !my_pos[0].is_finite() || !my_pos[2].is_finite() || !max_dist_m.is_finite() || max_dist_m <= 0.0
        {
            return Vec::new();
        }
        let Some(cells) = self.zones.get(zone_key) else {
            return Vec::new();
        };
        let mut out: Vec<(f64, [f64; 2], f64, bool)> = Vec::new();
        for (&(ix, iz), cell) in cells {
            let eff = cell.effective_hazard();
            let safe = cell.is_safe();
            if eff < HAZARD_THRESHOLD && !safe {
                continue;
            }
            let center = Self::cell_center(ix, iz);
            let d = (center[0] - my_pos[0]).hypot(center[1] - my_pos[2]);
            if d <= max_dist_m {
                out.push((d, center, eff, safe));
            }
        }
        out.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
        out.truncate(96);
        out.into_iter().map(|(_, c, eff, safe)| (c, eff, safe)).collect()
    }

    pub fn stats_json(&self, zone_key: &str) -> JsonValue {
        let (hazard_cells, safe_cells, total_cells) = self.zone_counts(zone_key);
        JsonValue::obj(vec![
            ("zone", JsonValue::Str(zone_key.to_string())),
            ("cell_size_m", JsonValue::Float(CELL_SIZE_M)),
            ("hazard_cells", JsonValue::Int(hazard_cells as i64)),
            ("safe_cells", JsonValue::Int(safe_cells as i64)),
            ("total_cells", JsonValue::Int(total_cells as i64)),
            ("zones_mapped", JsonValue::Int(self.zones.len() as i64)),
            ("obstacle_hits", JsonValue::Int(self.total_obstacle_hits as i64)),
            ("stuck_events", JsonValue::Int(self.total_stuck_events as i64)),
            ("avoidances", JsonValue::Int(self.total_avoidances as i64)),
            ("safe_steps", JsonValue::Int(self.total_safe_steps as i64)),
        ])
    }

    pub fn to_json(&self) -> JsonValue {
        let mut z_pairs = BTreeMap::new();
        for (zname, cells) in &self.zones {
            let mut arr = Vec::with_capacity(cells.len().min(MAX_CELLS_PER_ZONE));
            for (&(ix, iz), c) in cells.iter().take(MAX_CELLS_PER_ZONE) {
                arr.push(JsonValue::obj(vec![
                    ("x", JsonValue::Int(i64::from(ix))),
                    ("z", JsonValue::Int(i64::from(iz))),
                    ("h", JsonValue::Float(round3(c.hazard))),
                    ("s", JsonValue::Float(round3(c.safe))),
                    ("w", JsonValue::Int(i64::from(c.obstacle_hits))),
                    ("k", JsonValue::Int(i64::from(c.stuck_hits))),
                    ("v", JsonValue::Int(i64::from(c.visits))),
                ]));
            }
            z_pairs.insert(zname.clone(), JsonValue::Array(arr));
        }
        JsonValue::obj(vec![
            ("schema", JsonValue::Str(SPATIAL_MAP_SCHEMA.to_string())),
            ("updated_utc", JsonValue::Str(crate::security::utc_now_iso8601())),
            ("cell_size_m", JsonValue::Float(CELL_SIZE_M)),
            ("obstacle_hits", JsonValue::Int(self.total_obstacle_hits as i64)),
            ("stuck_events", JsonValue::Int(self.total_stuck_events as i64)),
            ("avoidances", JsonValue::Int(self.total_avoidances as i64)),
            ("safe_steps", JsonValue::Int(self.total_safe_steps as i64)),
            ("zones", JsonValue::Obj(z_pairs)),
        ])
    }

    /// Strict, bounded deserialization. Unknown keys ignored; every numeric
    /// field clamped into its legal range; anything malformed becomes a
    /// per-entry skip (never a panic).
    pub fn from_json(val: &JsonValue) -> Self {
        let mut map = Self::new();
        map.total_obstacle_hits = val.get_i64("obstacle_hits").unwrap_or(0).max(0) as u64;
        map.total_stuck_events = val.get_i64("stuck_events").unwrap_or(0).max(0) as u64;
        map.total_avoidances = val.get_i64("avoidances").unwrap_or(0).max(0) as u64;
        map.total_safe_steps = val.get_i64("safe_steps").unwrap_or(0).max(0) as u64;
        if let Some(zones_obj) = val.get("zones").and_then(|z| z.as_obj()) {
            for (raw_z, cells_v) in zones_obj.iter().take(MAX_ZONES) {
                let mut parts = raw_z.splitn(2, '/');
                let w = parts.next().unwrap_or("default");
                let z = parts.next().unwrap_or("default");
                let zkey = Self::zone_key(w, z);
                let Some(arr) = cells_v.as_array() else {
                    continue;
                };
                let mut cell_map = BTreeMap::new();
                for item in arr.iter().take(MAX_CELLS_PER_ZONE) {
                    let Some(ix_i64) = item.get_i64("x") else {
                        continue;
                    };
                    let Some(iz_i64) = item.get_i64("z") else {
                        continue;
                    };
                    if ix_i64.abs() > 60_000 || iz_i64.abs() > 60_000 {
                        continue;
                    }
                    let h = item
                        .get_f64("h")
                        .filter(|v| v.is_finite())
                        .unwrap_or(0.0)
                        .clamp(0.0, 10.0);
                    let s = item
                        .get_f64("s")
                        .filter(|v| v.is_finite())
                        .unwrap_or(0.0)
                        .clamp(0.0, 10.0);
                    let w = item.get_i64("w").unwrap_or(0).clamp(0, i64::from(u32::MAX)) as u32;
                    let k = item.get_i64("k").unwrap_or(0).clamp(0, i64::from(u32::MAX)) as u32;
                    let v = item.get_i64("v").unwrap_or(0).clamp(0, i64::from(u32::MAX)) as u32;
                    map.step_counter = map.step_counter.wrapping_add(1);
                    cell_map.insert(
                        (ix_i64 as i32, iz_i64 as i32),
                        SpatialCell {
                            hazard: h,
                            safe: s,
                            obstacle_hits: w,
                            stuck_hits: k,
                            visits: v,
                            last_step: map.step_counter,
                        },
                    );
                }
                if !cell_map.is_empty() {
                    map.zones.insert(zkey, cell_map);
                }
            }
        }
        map.dirty = false;
        map
    }

    /// Persist atomically (0600) to `<state_dir>/augur_embodiment_spatial_map.json`.
    pub fn save(&mut self, state_dir: &Path) -> Result<String> {
        let dir = validate_state_dir(state_dir)?;
        let target = dir.join(SPATIAL_MAP_FILENAME);
        let json = self.to_json().to_compact_string();
        let sha = atomic_write_json_0600(&target, &json)?;
        self.dirty = false;
        Ok(sha)
    }

    /// Load from `<state_dir>`, returning an empty map on any absence or
    /// corruption (fail-open for startup, fail-closed for writes).
    pub fn load(state_dir: &Path) -> Self {
        let target = state_dir.join(SPATIAL_MAP_FILENAME);
        let Ok(meta) = std::fs::symlink_metadata(&target) else {
            return Self::new();
        };
        if meta.file_type().is_symlink() || meta.len() as usize > MAX_PERSIST_BYTES {
            return Self::new();
        }
        let Ok(bytes) = read_regular_nofollow(&target) else {
            return Self::new();
        };
        let Ok(text) = std::str::from_utf8(&bytes) else {
            return Self::new();
        };
        let Ok(parsed) = strict_parse(text) else {
            return Self::new();
        };
        Self::from_json(&parsed)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn zone_key_sanitizes() {
        assert_eq!(SpatialMap::zone_key("World One", "Zone/2"), "worldone/zone2");
        assert_eq!(SpatialMap::zone_key("", ""), "default/default");
    }

    #[test]
    fn obstacle_learning_and_repulsion() {
        let mut m = SpatialMap::new();
        let zk = SpatialMap::zone_key("testworld", "plaza");
        // Repeated obstacle feeler hits at a fixed point make a hazard cell.
        for _ in 0..3 {
            m.observe_obstacle_hit(&zk, 10.0, 10.0);
        }
        let (haz, _safe, total) = m.zone_counts(&zk);
        assert!(haz >= 1 && total >= 1);

        // Agent one cell away heading straight into the hazard is deflected.
        let pos = [8.0, 0.0, 10.0];
        let ([sx, sz], applied) = m.repulsion_and_lookahead(&zk, pos, 1.0, 0.0);
        assert!(applied, "expected proactive deflection");
        assert!(sx < 0.0, "repulsion must push away from hazard (+x side)");
        let _ = sz;
    }

    #[test]
    fn stuck_marks_blocked_cell_ahead() {
        let mut m = SpatialMap::new();
        let zk = SpatialMap::zone_key("w", "z");
        m.observe_stuck(&zk, [0.0, 0.0, 0.0], 1.0, 0.0, false);
        let (haz, _, _) = m.zone_counts(&zk);
        assert!(haz >= 1, "blocked cell ahead must be marked hazardous");
    }

    #[test]
    fn safe_traverse_heals_and_reinforces() {
        let mut m = SpatialMap::new();
        let zk = SpatialMap::zone_key("w", "z");
        for _ in 0..4 {
            m.observe_safe_traverse(&zk, [4.0, 0.0, 4.0]);
        }
        let (_haz, safe, _) = m.zone_counts(&zk);
        assert!(safe >= 1, "repeated clean traversal must mark a safe cell");
    }

    #[test]
    fn path_scoring_prefers_clear_corridors() {
        let mut m = SpatialMap::new();
        let zk = SpatialMap::zone_key("w", "z");
        for _ in 0..4 {
            m.observe_obstacle_hit(&zk, 10.0, 10.0);
        }
        let (blocked, _) = m.path_hazard_score(&zk, 0.0, 0.0, 12.0, 12.0);
        let (clear, _) = m.path_hazard_score(&zk, 0.0, 0.0, 0.0, 12.0);
        assert!(blocked > clear, "corridor through hazard must score worse");
    }

    #[test]
    fn persistence_roundtrip() {
        let dir = std::env::temp_dir().join(format!(
            "augur-sdk-smap-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .subsec_nanos()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let mut m = SpatialMap::new();
        let zk = SpatialMap::zone_key("w", "z");
        m.observe_obstacle_hit(&zk, 6.0, 6.0);
        // 4 traversals raise safe to 1.4 (> 1.0) and drive effective hazard to
        // 0, so the cell registers as safe as well as hazard-marked.
        for _ in 0..4 {
            m.observe_safe_traverse(&zk, [20.0, 0.0, 20.0]);
        }
        m.save(&dir).unwrap();
        let back = SpatialMap::load(&dir);
        let (haz, safe, _) = back.zone_counts(&zk);
        assert_eq!((haz, safe), (1, 1));
        assert!(!back.is_dirty());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn hold_equivalent_heading_is_exact_zero() {
        // With NO learned hazards near the agent, a zero desired heading must
        // return the exact zero vector with applied=false (bounded-hold
        // guarantee; repulsion never invents steering without a hazard).
        let mut m = SpatialMap::new();
        let zk = SpatialMap::zone_key("w", "z");
        for _ in 0..3 {
            m.observe_obstacle_hit(&zk, 400.0, 400.0);
        }
        let (v, applied) = m.repulsion_and_lookahead(&zk, [0.0, 0.0, 0.0], 0.0, 0.0);
        assert!(!applied);
        assert_eq!(v, [0.0, 0.0]);
    }

    #[test]
    fn finite_garbage_is_refused() {
        let mut m = SpatialMap::new();
        let zk = SpatialMap::zone_key("w", "z");
        m.observe_obstacle_hit(&zk, f64::NAN, 1.0);
        m.observe_stuck(&zk, [f64::INFINITY, 0.0, 0.0], 1.0, 0.0, true);
        assert_eq!(m.zone_counts(&zk).2, 0);
    }
}
