// Copyright 2026 Augmentation AI
// SPDX-License-Identifier: Apache-2.0

//! Rows: novelty, threat, bond, frustration, mastery, play, rest.
//! Columns: seeking fear panic care rage lust play | cortisol dopamine
//! serotonin norepinephrine melatonin ghrelin. Deltas are in hundredths.
use crate::round;
type State = [f64; 13];
type Matrix = [[i8; 13]; 7];
const DELTAS: Matrix = [
    [25, 0, 0, 0, 0, 0, 15, 0, 20, 0, 12, -10, 15],
    [0, 30, 25, 15, 0, 0, -15, 30, 0, -14, 22, 0, 0],
    [0, 0, -18, 28, -15, 0, 0, -18, 0, 24, 0, 0, 0],
    [14, 0, 0, 0, 24, -14, 0, 18, -12, 0, 16, 0, 0],
    [20, -15, 0, 0, -15, 22, 0, -16, 28, 18, 0, 0, -14],
    [18, -12, 0, 0, 0, 16, 30, -12, 22, 15, 0, 0, 0],
    [-22, -14, -14, 0, -14, -14, -18, -18, 0, 16, -20, 32, -20],
];
// Independent expectations, never derived from the transition model.
const SIGNS: Matrix = [
    [1, 0, 0, 0, 0, 0, 1, 0, 1, 0, 1, -1, 1],
    [0, 1, 1, 1, 0, 0, -1, 1, 0, -1, 1, 0, 0],
    [0, 0, -1, 1, -1, 0, 0, -1, 0, 1, 0, 0, 0],
    [1, 0, 0, 0, 1, -1, 0, 1, -1, 0, 1, 0, 0],
    [1, -1, 0, 0, -1, 1, 0, -1, 1, 1, 0, 0, -1],
    [1, -1, 0, 0, 0, 1, 1, -1, 1, 1, 0, 0, 0],
    [-1, -1, -1, 0, -1, -1, -1, -1, 0, 1, -1, 1, -1],
];
const DIRECTIONS: [[i8; 4]; 7] = [
    [1, -1, 1, 0],
    [-1, 1, -1, 1],
    [0, -1, 0, 0],
    [0, 1, 0, 1],
    [1, -1, 1, 0],
    [1, -1, 1, 0],
    [-1, -1, -1, 0],
];
const BASE: State = [0.5; 13];
fn apply(mut x: State, d: [i8; 13], intensity: f64) -> Option<State> {
    if !x.iter().all(|v| (0.0..=2.0).contains(v)) || !(intensity > 0.0 && intensity <= 1.0) {
        return None;
    }
    for (v, change) in x.iter_mut().zip(d) {
        *v = round(
            (*v + f64::from(change) / 100.0 * intensity).clamp(0.0, 2.0),
            4,
        );
    }
    Some(x)
}
fn policy(x: State) -> ([f64; 3], bool) {
    let [
        seek,
        fear,
        panic,
        _,
        rage,
        _,
        play,
        cort,
        dopa,
        _,
        _,
        mel,
        _,
    ] = x;
    let budget = ((seek + play - 1.0) * 6.0 + (dopa - mel) * 4.0)
        .round_ties_even()
        .clamp(-4.0, 32.0);
    let scale = |v: f64| round(v.clamp(0.05, 0.95), 4);
    let abstain = scale(0.5 + 0.35 * (fear + panic + cort - 1.5) - 0.15 * (dopa - 0.5));
    let explore = scale(0.5 + 0.35 * (seek + play + dopa - 1.5) - 0.25 * (fear + mel - 1.0));
    (
        [budget, abstain, explore],
        fear > 0.65 || rage > 0.65 || cort > 0.65,
    )
}
fn assess(table: Matrix) -> (bool, usize, usize, usize) {
    let mut moved = [false; 13];
    let mut valid = true;
    let mut diffs = 0;
    let base = policy(BASE);
    for (i, d) in table.into_iter().enumerate() {
        let x = apply(BASE, d, 0.8).unwrap();
        for (j, &sign) in SIGNS[i].iter().enumerate() {
            if sign != 0 {
                let correct = (x[j] - BASE[j]) * f64::from(sign) > 0.0;
                valid &= correct;
                moved[j] |= correct;
            }
        }
        let p = policy(x);
        diffs += usize::from(p != base);
        let expected = DIRECTIONS[i];
        valid &= p.1 == (expected[3] == 1);
        for (j, &s) in expected[..3].iter().enumerate() {
            valid &= s == 0 || (p.0[j] - base.0[j]) * f64::from(s) > 0.0;
        }
    }
    let count = |v: &[bool]| v.iter().filter(|&&b| b).count();
    let (a, b) = (count(&moved[..7]), count(&moved[7..]));
    (valid && a == 7 && b == 6 && diffs == 7, a, b, diffs)
}
pub fn evaluate(positive: bool) -> (bool, usize, usize, usize) {
    if positive {
        return assess(DELTAS);
    }
    let (passed, _, h, d) = assess([[0; 13]; 7]);
    // Historical negative receipt reports four reachable drives, even with no transitions.
    (passed, 4, h, d)
}
#[test]
fn stimuli() {
    assert_eq!(assess(DELTAS), (true, 7, 6, 7));
    assert_eq!(assess([[0; 13]; 7]), (false, 0, 0, 0));
    for j in 0..13 {
        let mut t = DELTAS;
        for row in &mut t {
            row[j] = 0;
        }
        assert!(!assess(t).0);
        for i in 0..7 {
            let mut t = DELTAS;
            if t[i][j] != 0 {
                t[i][j] *= -1;
                assert!(!assess(t).0);
            }
        }
    }
    let mut t = DELTAS;
    t[3][4] = 1;
    assert!(!assess(t).0);
    assert!(apply(BASE, DELTAS[0], 0.0).is_none());
    assert!(apply([f64::NAN; 13], DELTAS[0], 0.8).is_none());
    assert_eq!(
        policy(apply(BASE, DELTAS[0], 0.8).unwrap()),
        ([3.0, 0.476, 0.688], false)
    );
}
