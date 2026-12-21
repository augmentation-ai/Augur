// Copyright 2026 Augmentation AI
// SPDX-License-Identifier: Apache-2.0

// Bounded spatial workspace. Only numeric observations and a canvas digest reach the model.
use crate::security::{JsonValue as J, Sha256};
use crate::{MonolithError, Result};
use std::cell::RefCell;
use std::collections::{BTreeMap, BTreeSet};
type Map = BTreeMap<String, J>;
fn invalid() -> MonolithError {
    MonolithError::policy_blocked("invalid visual workspace")
}
fn text<'a>(m: &'a Map, k: &str) -> Result<&'a str> {
    m.get(k)
        .and_then(J::as_str)
        .filter(|s| {
            !s.is_empty()
                && s.len() <= 64
                && s.bytes()
                    .all(|b| b.is_ascii_alphanumeric() || b"_-.".contains(&b))
        })
        .ok_or_else(invalid)
}
fn keys(m: &Map, names: &[&str]) -> Result<()> {
    if m.keys().any(|k| !names.contains(&k.as_str())) {
        return Err(invalid());
    }
    Ok(())
}
fn scalar(v: &J) -> Result<f64> {
    v.as_f64()
        .filter(|a| a.is_finite() && a.abs() <= 1e5)
        .ok_or_else(invalid)
}
fn vector(m: &Map, name: &str, d: usize) -> Result<Vec<f64>> {
    m.get(name)
        .and_then(J::as_array)
        .filter(|a| a.len() == d)
        .ok_or_else(invalid)?
        .iter()
        .map(scalar)
        .collect()
}
fn array(a: &[f64]) -> J {
    J::Array(
        a.iter()
            .map(|x| J::Float((x * 1e6).round_ties_even() / 1e6))
            .collect(),
    )
}
fn obj<const N: usize>(pairs: [(&str, J); N]) -> J {
    J::Object(pairs.into_iter().map(|(k, v)| (k.to_owned(), v)).collect())
}
pub struct SceneEntity {
    id: String,
    kind: String,
    pose: Vec<f64>,
    velocity: Vec<f64>,
    bounds: Option<(Vec<f64>, Vec<f64>)>,
    force: Option<Vec<f64>>,
}
impl SceneEntity {
    fn json(&self) -> J {
        let mut m = Map::from([
            ("id".into(), J::Str(self.id.clone())),
            ("kind".into(), J::Str(self.kind.clone())),
            ("pose".into(), array(&self.pose)),
            ("velocity".into(), array(&self.velocity)),
        ]);
        if let Some((lo, hi)) = &self.bounds {
            m.insert(
                "bounding_box".into(),
                obj([("min", array(lo)), ("max", array(hi))]),
            );
        }
        if let Some(f) = &self.force {
            m.insert("force".into(), array(f));
        }
        J::Object(m)
    }
}
pub fn ray_hits_aabb(a: &[f64], b: &[f64], lo: &[f64], hi: &[f64]) -> bool {
    if !(2..=3).contains(&a.len())
        || [a, b, lo, hi]
            .iter()
            .any(|v| v.len() != a.len() || v.iter().any(|x| !x.is_finite()))
    {
        return false;
    }
    let (mut near, mut far) = (0f64, 1f64);
    for i in 0..a.len() {
        if lo[i] > hi[i] {
            return false;
        }
        let delta = b[i] - a[i];
        if delta.abs() < 1e-12 {
            if a[i] < lo[i] - 1e-6 || a[i] > hi[i] + 1e-6 {
                return false;
            }
        } else {
            let u = (lo[i] - a[i]) / delta;
            let v = (hi[i] - a[i]) / delta;
            near = near.max(u.min(v));
            far = far.min(u.max(v));
            if near > far + 1e-6 {
                return false;
            }
        }
    }
    far > 1e-4 && near <= 1.
}
fn pixel(x: f64) -> usize {
    (((x + 6.) / 12.) * 63.).clamp(0., 63.) as usize
}
fn footprint(e: &SceneEntity) -> (usize, usize, usize, usize, u8) {
    let tone = match e.kind.as_str() {
        "occluder" => 220,
        "agent" => 180,
        _ => 140,
    };
    if let Some((a, b)) = &e.bounds {
        (pixel(a[0]), pixel(b[0]), pixel(a[1]), pixel(b[1]), tone)
    } else {
        let x = pixel(e.pose[0]);
        let y = pixel(e.pose[1]);
        (
            x.saturating_sub(1),
            (x + 1).min(63),
            y.saturating_sub(1),
            (y + 1).min(63),
            tone,
        )
    }
}
pub fn render(scene: &[SceneEntity]) -> [u8; 4096] {
    let mut canvas = [0u8; 4096];
    for e in scene {
        let (x0, x1, y0, y1, tone) = footprint(e);
        for y in y0..=y1 {
            for x in x0..=x1 {
                let v = &mut canvas[y * 64 + x];
                *v = (*v).max(tone)
            }
        }
    }
    canvas
}
// Independently project the graph at each sample. Reusing the renderer's
// footprint or palette here would let the same error pass both paths.
fn verify_canvas(scene: &[SceneEntity], canvas: &[u8; 4096]) -> bool {
    if scene.is_empty() || !canvas.contains(&0) || canvas.iter().all(|&v| v == 0) {
        return false;
    }
    let project = |coord: f64| (((coord + 6.) / 12.) * 63.).clamp(0., 63.) as usize;
    canvas.iter().enumerate().all(|(index, &value)| {
        let coords = [index % 64, index / 64];
        let mut expected = 0;
        for entity in scene {
            let covered = coords.iter().enumerate().all(|(axis, &sample)| {
                if let Some((lo, hi)) = &entity.bounds {
                    (project(lo[axis])..=project(hi[axis])).contains(&sample)
                } else {
                    sample.abs_diff(project(entity.pose[axis])) <= 1
                }
            });
            if covered {
                expected = expected.max(match entity.kind.as_str() {
                    "agent" => 180,
                    "occluder" => 220,
                    _ => 140,
                });
            }
        }
        value == expected
    })
}

pub struct Observation {
    pub snapshot: J,
    pub checks: J,
    pub pixels: Option<[u8; 4096]>,
}
pub fn simulate(m: &Map) -> Result<Observation> {
    keys(
        m,
        &[
            "scene_id",
            "dimensions",
            "entities",
            "relations",
            "constraints",
            "active",
            "canvas_enabled",
            "counterfactual",
            "dt",
            "step_index",
            "counterfactual_checks",
        ],
    )?;
    let id = text(m, "scene_id")?;
    let d = m
        .get("dimensions")
        .and_then(J::as_i64)
        .filter(|n| (2..=3).contains(n))
        .ok_or_else(invalid)? as usize;
    let dt = m.get("dt").map_or(Ok(0.1), scalar)?;
    if !(0. < dt && dt <= 10.) {
        return Err(invalid());
    }
    let flag = |name| {
        m.get(name)
            .map_or(Ok(true), |v| v.as_bool().ok_or_else(invalid))
    };
    let active = flag("active")?;
    let canvas_enabled = flag("canvas_enabled")?;
    let mut scene = Vec::new();
    let mut ids = BTreeSet::new();
    let mut old = None;
    let raw = m
        .get("entities")
        .and_then(J::as_array)
        .filter(|a| a.len() <= 32)
        .ok_or_else(invalid)?;
    let cf = m
        .get("counterfactual")
        .map(|v| v.as_obj().ok_or_else(invalid))
        .transpose()?;
    if let Some(c) = cf {
        keys(
            c,
            &[
                "entity_id",
                "delta_force",
                "teleport_entity",
                "teleport_pose",
            ],
        )?;
        if c.is_empty()
            || c.contains_key("entity_id") != c.contains_key("delta_force")
            || c.contains_key("teleport_entity") != c.contains_key("teleport_pose")
        {
            return Err(invalid());
        }
    }
    for value in raw {
        let e = value.as_obj().ok_or_else(invalid)?;
        keys(
            e,
            &[
                "id",
                "kind",
                "pose",
                "velocity",
                "force",
                "bounding_box",
                "mass",
            ],
        )?;
        let name = text(e, "id")?;
        if !ids.insert(name) {
            return Err(invalid());
        }
        let kind = text(e, "kind")?.to_owned();
        let base = vector(e, "pose", d)?;
        if name == "agent" {
            old = Some(base.clone())
        }
        let mut pose = base.clone();
        let mut velocity = vector(e, "velocity", d)?;
        let mut force = if e.contains_key("force") {
            vector(e, "force", d)?
        } else {
            vec![0.; d]
        };
        let mass = e.get("mass").map_or(Ok(1.), scalar)?;
        if mass < 1e-6 {
            return Err(invalid());
        }
        if let Some(c) = cf.filter(|c| c.get("entity_id").and_then(J::as_str) == Some(name)) {
            for (f, v) in force.iter_mut().zip(vector(c, "delta_force", d)?) {
                *f += v
            }
        }
        for i in 0..d {
            velocity[i] += force[i] / mass * dt;
            pose[i] += velocity[i] * dt
        }
        if let Some(c) = cf.filter(|c| c.get("teleport_entity").and_then(J::as_str) == Some(name)) {
            pose = vector(c, "teleport_pose", d)?;
        }
        let bounds = if let Some(value) = e.get("bounding_box") {
            let b = value.as_obj().ok_or_else(invalid)?;
            keys(b, &["min", "max"])?;
            let (mut a, mut b) = (vector(b, "min", d)?, vector(b, "max", d)?);
            for i in 0..d {
                if a[i] > b[i] {
                    return Err(invalid());
                }
                a[i] += pose[i] - base[i];
                b[i] += pose[i] - base[i];
            }
            Some((a, b))
        } else {
            None
        };
        let force = (e.contains_key("force") || force.iter().any(|v| *v != 0.)).then_some(force);
        scene.push(SceneEntity {
            id: name.into(),
            kind,
            pose,
            velocity,
            bounds,
            force,
        })
    }
    if let Some(c) = cf {
        for k in ["entity_id", "teleport_entity"] {
            if c.contains_key(k) && !ids.contains(text(c, k)?) {
                return Err(invalid());
            }
        }
    }
    let list = |k| {
        m.get(k).map_or(Ok(&[][..]), |v| {
            v.as_array().filter(|a| a.len() <= 64).ok_or_else(invalid)
        })
    };
    let relations = list("relations")?;
    for r in relations {
        let r = r.as_obj().ok_or_else(invalid)?;
        keys(r, &["kind", "source_id", "target_id"])?;
        text(r, "kind")?;
        for key in ["source_id", "target_id"] {
            if !ids.contains(text(r, key)?) {
                return Err(invalid());
            }
        }
    }
    let constraints = list("constraints")?;
    if constraints.iter().any(|c| {
        !c.as_str()
            .is_some_and(|s| !s.trim().is_empty() && s.len() <= 128)
    }) {
        return Err(invalid());
    }
    let find = |id: &str| scene.iter().find(|e| e.id == id);
    let blocked = |a: &[f64], b: &[f64]| {
        scene.iter().any(|e| {
            e.kind == "occluder"
                && e.bounds
                    .as_ref()
                    .is_some_and(|(lo, hi)| ray_hits_aabb(a, b, lo, hi))
        })
    };
    let mut count = 0i64;
    let occluded = find("agent").zip(find("target")).is_some_and(|(a, t)| {
        count += 1;
        blocked(&a.pose, &t.pose)
    });
    let stable = find("block")
        .zip(find("pedestal").and_then(|e| e.bounds.as_ref()))
        .is_none_or(|(e, (lo, hi))| {
            count += 1;
            (lo[0]..=hi[0]).contains(&e.pose[0])
        });
    let collision = old.zip(find("agent")).is_some_and(|(a, e)| {
        count += 1;
        blocked(&a, &e.pose)
    });
    let pixels = (active && canvas_enabled).then(|| render(&scene));
    let ok = pixels
        .as_ref()
        .is_some_and(|canvas| verify_canvas(&scene, canvas));
    let error = if active && !ok {
        1.
    } else {
        (i64::from(!stable) + i64::from(collision)) as f64 / count.max(1) as f64
    };
    let buffer = pixels.as_ref().map_or(J::Null, |buf| {
        obj([
            ("width", J::Int(64)),
            ("height", J::Int(64)),
            ("format", J::Str("gray8_cpu".into())),
            ("sha256", J::Str(Sha256::digest_hex(buf))),
        ])
    });
    let graph = obj([
        ("dimensions", J::Int(d as i64)),
        (
            "entities",
            J::Array(scene.iter().map(SceneEntity::json).collect()),
        ),
        ("relations", J::Array(relations.to_vec())),
        ("constraints", J::Array(constraints.to_vec())),
    ]);
    let counter = |k| {
        m.get(k).map_or(Ok(0), |v| {
            v.as_i64()
                .filter(|n| (0..1_000_000_000).contains(n))
                .ok_or_else(invalid)
        })
    };
    let snapshot = obj([
        ("schema_version", J::Str("augur.minds-eye/1".into())),
        ("scene_id", J::Str(id.into())),
        ("active", J::Bool(active && canvas_enabled)),
        ("scene_graph", graph),
        ("canvas_buffer", buffer),
        ("step_index", J::Int(counter("step_index")? + 1)),
        (
            "spatial_error",
            J::Float((error * 1e6).round_ties_even() / 1e6),
        ),
        (
            "counterfactual_checks",
            J::Int(counter("counterfactual_checks")? + count + i64::from(cf.is_some())),
        ),
    ]);
    let checks = obj([
        ("occluded", J::Bool(occluded)),
        ("path_collision", J::Bool(collision)),
        ("stable_support", J::Bool(stable)),
        ("canvas_ok", J::Bool(ok)),
        ("spatial_error", J::Float(error)),
    ]);
    Ok(Observation {
        snapshot,
        checks,
        pixels,
    })
}

thread_local! {static RGB:RefCell<Option<String>>=const{RefCell::new(None)};}
thread_local! { static CONFIRMED: std::cell::Cell<bool> = const {std::cell::Cell::new(false)}; }
pub(crate) fn confirm_stream() {
    CONFIRMED.set(true);
}
pub(crate) fn confirmed() -> bool {
    CONFIRMED.get()
}
pub(crate) struct Scope(Option<String>, bool);
impl Drop for Scope {
    fn drop(&mut self) {
        CONFIRMED.set(self.1);
        RGB.set(self.0.take())
    }
}
pub(crate) fn scope(m: &Map) -> Result<Scope> {
    let image = m
        .get("image_rgb")
        .map(|v| {
            v.as_str()
                .filter(|s| s.len() == 221184 && s.bytes().all(|b| b.is_ascii_hexdigit()))
                .map(str::to_owned)
                .ok_or_else(invalid)
        })
        .transpose()?;
    Ok(Scope(RGB.replace(image), CONFIRMED.replace(false)))
}
pub(crate) fn attach(m: &mut Map) -> bool {
    RGB.with_borrow(|v| {
        if let Some(s) = v {
            m.insert("image_rgb".into(), J::Str(s.clone()));
            true
        } else {
            false
        }
    })
}
pub(crate) fn require_ack(sent: bool, reply: &J) -> Result<()> {
    if sent && reply.get("image_processed").and_then(J::as_bool) != Some(true) {
        return Err(invalid());
    }
    if sent {
        CONFIRMED.set(true);
    }
    Ok(())
}
