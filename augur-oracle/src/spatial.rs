// Copyright 2026 Augmentation AI
// SPDX-License-Identifier: Apache-2.0

//! Geometry and an independent 64 by 64 CPU projection must agree.
use std::collections::VecDeque;
type Canvas = [[u8; 64]; 64];
fn ray(origin: [f64; 2], target: [f64; 2], lo: [f64; 2], hi: [f64; 2]) -> bool {
    let (mut begin, mut end) = (0.0_f64, 1.0_f64);
    for j in 0..2 {
        let d = target[j] - origin[j];
        if d.abs() < 1e-12 {
            if origin[j] < lo[j] || origin[j] > hi[j] {
                return false;
            }
        } else {
            let a = (lo[j] - origin[j]) / d;
            let b = (hi[j] - origin[j]) / d;
            begin = begin.max(a.min(b));
            end = end.min(a.max(b));
            if begin > end {
                return false;
            }
        }
    }
    begin > 0.0 && begin <= 1.0
}
fn path(blocked: impl Fn(usize, usize) -> bool) -> bool {
    let mut seen = [[false; 6]; 6];
    let mut queue = VecDeque::from([(0usize, 0usize)]);
    while let Some((x, y)) = queue.pop_front() {
        if x >= 6 || y >= 6 || seen[y][x] || blocked(x, y) {
            continue;
        }
        if (x, y) == (5, 0) {
            return true;
        }
        seen[y][x] = true;
        queue.extend([
            (x + 1, y),
            (x.wrapping_sub(1), y),
            (x, y + 1),
            (x, y.wrapping_sub(1)),
        ]);
    }
    false
}
fn project(fill: impl Fn(f64, f64) -> u8) -> Canvas {
    std::array::from_fn(|y| std::array::from_fn(|x| fill(x as f64 / 6.0, y as f64 / 6.0)))
}
fn consistent(c: &Canvas, graph: bool, image: bool, truth: bool) -> bool {
    graph == truth
        && image == graph
        && c.iter().flatten().any(|&v| v != 0)
        && c.iter().flatten().any(|&v| v == 0)
}
pub fn solve(i: usize) -> (&'static str, bool, bool) {
    let truth = i.is_multiple_of(2);
    let text = ((i / 3) % 5 < 2) == truth;
    let (family, ok) = match i % 3 {
        0 => {
            let y = if truth { 4.0 } else { 7.5 };
            let graph = ray([0.0, 5.0], [10.0, 5.0], [4.0, y], [6.0, y + 2.0]);
            let c =
                project(|x, v| u8::from((4.0..=6.0).contains(&x) && (y..=y + 2.0).contains(&v)));
            (
                "occlusion_ray",
                consistent(&c, graph, c[30][..=60].contains(&1), truth),
            )
        }
        1 => {
            let center = if truth { 5.6 } else { 7.5 };
            let graph = (3.5..=6.5).contains(&center);
            let c = project(|x, y| {
                if y <= 1.0 && (3.5..=6.5).contains(&x) {
                    1
                } else if y > 1.0 && y <= 2.0 && (x - center).abs() <= 1.0 {
                    2
                } else {
                    0
                }
            });
            let cols: Vec<_> = (0..64).filter(|&x| c[9][x] == 2).collect();
            let image = !cols.is_empty() && c[3][cols.iter().sum::<usize>() / cols.len()] == 1;
            ("stability_stack", consistent(&c, graph, image, truth))
        }
        _ => {
            let height = if truth { 5 } else { 6 };
            let graph = path(|x, y| x == 2 && y < height);
            let mut c = [[0; 64]; 64];
            for row in &mut c[..height * 10] {
                row[20..30].fill(1);
            }
            let image = path(|x, y| c[10 * y + 5][10 * x + 5] != 0);
            ("path_counterfactual", consistent(&c, graph, image, truth))
        }
    };
    (family, text, ok)
}
#[test]
fn dual() {
    for i in 0..60 {
        assert!(solve(i).2, "scene {i}");
    }
    assert!(!ray([0.0, 5.0], [3.0, 5.0], [4.0, 4.0], [6.0, 6.0]));
    assert!(ray([10.0, 5.0], [0.0, 5.0], [4.0, 4.0], [6.0, 6.0]));
    for v in [0, 1] {
        assert!(!consistent(&[[v; 64]; 64], true, true, true));
    }
    let mut c = [[0; 64]; 64];
    c[0][0] = 1;
    assert!(!consistent(&c, true, false, true));
    assert!(!consistent(&c, false, false, true));
}
