// Copyright 2026 Augmentation AI
// SPDX-License-Identifier: Apache-2.0

//! Symmetric, per-token per-head KV storage. No dequantized history buffers.
#![forbid(unsafe_code)]

use super::{packed::LANES, softmax_inplace};
use std::ops::Range;

#[derive(Clone, Default)]
struct Rows {
    codes: Vec<i8>,
    scales: Vec<f32>,
}

fn finite(x: f32) -> f32 {
    if x.is_finite() {
        x
    } else {
        0.0
    }
}

impl Rows {
    fn write(&mut self, row: usize, input: &[f32]) {
        let peak = input.iter().fold(0.0_f32, |m, &x| m.max(finite(x).abs()));
        let mut scale = peak / 127.;
        if peak > 0. && scale == 0. {
            scale = f32::from_bits(1);
        }
        // Avoid infinity on reconstructing the largest finite f32.
        if (scale * 127.).is_infinite() {
            scale = scale.next_down();
        }
        let start = row * input.len();
        if row == self.scales.len() {
            self.scales.push(scale);
            self.codes.resize(start + input.len(), 0);
        } else {
            self.scales[row] = scale;
        }
        for (code, &x) in self.codes[start..start + input.len()].iter_mut().zip(input) {
            *code = if scale == 0. {
                0
            } else {
                (finite(x) / scale).round().clamp(-127., 127.) as i8
            };
        }
    }

    #[inline]
    fn head(&self, row: usize, width: usize) -> (&[i8], f32) {
        let start = row * width;
        (&self.codes[start..start + width], self.scales[row])
    }

    fn dequantize(&self, row: usize, width: usize) -> Vec<f32> {
        let (codes, scale) = self.head(row, width);
        codes.iter().map(|&x| x as f32 * scale).collect()
    }
}

// Independent accumulators allow vectorization without changing the query precision.
#[inline]
fn dot(q: &[f32], k: &[i8]) -> f32 {
    let (a, tail) = q.as_chunks::<16>();
    let (b, rest) = k.as_chunks::<16>();
    let mut lanes = [0.; 16];
    for (x, y) in a.iter().zip(b) {
        for i in 0..16 {
            lanes[i] += x[i] * y[i] as f32;
        }
    }
    lanes.iter().sum::<f32>()
        + tail
            .iter()
            .zip(rest)
            .map(|(x, &y)| x * y as f32)
            .sum::<f32>()
}

#[derive(Clone)]
pub(super) struct Layer {
    k: Rows,
    v: Rows,
    heads: usize,
    width: usize,
    pub(super) len: usize,
    pub(super) prefix: usize,
    ring: Option<usize>,
}

impl Layer {
    pub(super) fn new(heads: usize, width: usize, prefix: usize, window: Option<usize>) -> Self {
        Self {
            k: Rows::default(),
            v: Rows::default(),
            heads,
            width,
            len: 0,
            prefix,
            // A whole speculative batch can be written before the first query
            // runs. Retain the previous window even if every lane rolls back.
            ring: window.and_then(|w| w.checked_add(LANES)),
        }
    }

    #[inline]
    fn slot(&self, t: usize) -> usize {
        match self.ring {
            Some(n) if t >= self.prefix => self.prefix + (t - self.prefix) % n,
            _ => t,
        }
    }

    pub(super) fn matches(&self, heads: usize, width: usize) -> bool {
        self.heads == heads && self.width == width
    }

    pub(super) fn unpack(&self, t: usize, head: usize) -> Option<(Vec<f32>, Vec<f32>)> {
        if head >= self.heads || t >= self.len || self.ring.is_some() {
            return None;
        }
        let row = t * self.heads + head;
        Some((
            self.k.dequantize(row, self.width),
            self.v.dequantize(row, self.width),
        ))
    }

    pub(super) fn push(&mut self, k: &[f32], v: &[f32]) {
        let first = self.slot(self.len) * self.heads;
        for (i, (key, value)) in k
            .chunks_exact(self.width)
            .zip(v.chunks_exact(self.width))
            .enumerate()
        {
            self.k.write(first + i, key);
            self.v.write(first + i, value);
        }
        self.len += 1;
    }

    // Only prefix snapshots (which have never wrapped) or a suffix of the
    // current batch can be rewound. Slot mapping is stable across a rewind.
    pub(super) fn truncate(&mut self, len: usize) {
        self.len = self.len.min(len);
        for rows in [&mut self.k, &mut self.v] {
            rows.scales.truncate(self.len * self.heads);
            rows.codes.truncate(self.len * self.heads * self.width);
        }
    }

    pub(super) fn attend(
        &self,
        times: Range<usize>,
        head: usize,
        q: &[f32],
        out: &mut [f32],
        scores: &mut Vec<f32>,
    ) {
        scores.clear();
        for t in times.clone() {
            let (k, scale) = self.k.head(self.slot(t) * self.heads + head, self.width);
            scores.push(dot(q, k) * scale);
        }
        softmax_inplace(scores);
        for (t, &weight) in times.zip(scores.iter()) {
            let (v, scale) = self.v.head(self.slot(t) * self.heads + head, self.width);
            let alpha = weight * scale;
            for (dst, &x) in out.iter_mut().zip(v) {
                *dst += alpha * x as f32;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::{hint::black_box, time::Instant};

    fn cosine(a: &[f32], b: &[f32]) -> f32 {
        let inner = |a: &[f32], b: &[f32]| a.iter().zip(b).map(|(x, y)| x * y).sum::<f32>();
        inner(a, b) / (inner(a, a) * inner(b, b)).sqrt()
    }

    #[test]
    fn quant_boundaries() {
        let mut r = Rows::default();
        r.write(0, &[0., -0., f32::NAN, f32::INFINITY, f32::NEG_INFINITY]);
        assert_eq!(r.dequantize(0, 5), [0.; 5]);
        r.write(0, &[-127., -0.5, 0.5, 127., f32::NAN]);
        assert_eq!(r.codes, [-127, -1, 1, 127, 0]);
        assert_eq!(r.scales, [1.]);
        for x in [
            f32::from_bits(1),
            f32::MIN_POSITIVE,
            0.125,
            1.,
            1234.,
            f32::MAX,
        ] {
            r.write(0, &[x, -x, 0., 0., 0.]);
            let y = r.dequantize(0, 5);
            assert!(y[0].is_finite() && y[0] > 0. && y[0] == -y[1]);
            assert!((x - y[0]).abs() <= x * 1e-6);
        }
    }

    #[test]
    fn per_token_per_head() {
        let mut l = Layer::new(2, 33, 0, None);
        for t in 0..40 {
            let k: Vec<_> = (0..66)
                .map(|i| ((i + t * 11) as f32).sin() * if i < 33 { 0.003 } else { 200. })
                .collect();
            let v: Vec<_> = k.iter().rev().copied().collect();
            l.push(&k, &v);
            for (rows, data) in [(&l.k, k), (&l.v, v)] {
                for (j, h) in data.chunks(33).enumerate() {
                    let row = 2 * t + j;
                    let restored = rows.dequantize(row, 33);
                    assert!(cosine(h, &restored) >= 0.999);
                    let mut again = Rows::default();
                    again.write(0, &restored);
                    assert_eq!(again.codes, rows.head(row, 33).0);
                }
            }
        }
    }

    #[test]
    fn sliding_prefix_and_speculative_rollback() {
        let mut l = Layer::new(1, 3, 5, Some(4));
        let push = |l: &mut Layer, t: usize| l.push(&[t as f32; 3], &[-(t as f32); 3]);
        for t in 0..250 {
            if t > 10 {
                for i in 0..LANES {
                    push(&mut l, 999 + i);
                }
                l.truncate(t);
            }
            push(&mut l, t);
            for i in (0..=t.min(4)).chain(t.saturating_sub(3)..=t) {
                let row = l.slot(i);
                assert!((l.k.dequantize(row, 3)[0] - i as f32).abs() < 0.001);
                assert!((l.v.dequantize(row, 3)[0] + i as f32).abs() < 0.001);
            }
            assert!(l.k.codes.len() <= (5 + 4 + LANES) * 3);
        }
    }

    #[test]
    fn wrapped_batch_matches_unbounded_attention() {
        let mut compact = Layer::new(2, 19, 7, Some(4));
        let mut full = Layer::new(2, 19, 0, None);
        let mut scores = Vec::new();
        for start in (0..180).step_by(LANES) {
            for t in start..start + LANES {
                let k: Vec<_> = (0..38).map(|d| ((t * 13 + d) as f32).sin()).collect();
                let v: Vec<_> = k.iter().rev().copied().collect();
                compact.push(&k, &v);
                full.push(&k, &v);
            }
            for end in start + 1..=start + LANES {
                for h in 0..2 {
                    let mut a = [0.; 19];
                    let mut b = [0.; 19];
                    let times = end.saturating_sub(4)..end;
                    compact.attend(times.clone(), h, &[0.25; 19], &mut a, &mut scores);
                    full.attend(times, h, &[0.25; 19], &mut b, &mut scores);
                    assert_eq!(a, b);
                }
            }
        }
    }

    // Decode one head using the same two-pass attention and softmax as E4B.
    fn reference(k: &[f32], v: &[f32], q: &[f32], out: &mut [f32], scores: &mut Vec<f32>) {
        scores.clear();
        for row in k.chunks_exact(q.len()) {
            scores.push(q.iter().zip(row).map(|(x, y)| x * y).sum());
        }
        softmax_inplace(scores);
        for (&w, row) in scores.iter().zip(v.chunks_exact(q.len())) {
            for (dst, &x) in out.iter_mut().zip(row) {
                *dst += w * x;
            }
        }
    }

    #[test]
    fn long_context_decode() {
        const D: usize = 256;
        let n = if cfg!(debug_assertions) { 1024 } else { 16384 };
        let mut seed = 42_u32;
        let mut sample = || {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            seed as i32 as f32 / 2147483648.
        };
        let k: Vec<_> = (0..n * D).map(|_| sample()).collect();
        let v: Vec<_> = (0..n * D).map(|_| sample()).collect();
        let q: Vec<_> = (0..D).map(|_| sample() * 0.25).collect();
        let mut l = Layer::new(1, D, 0, None);
        for (a, b) in k.chunks(D).zip(v.chunks(D)) {
            l.push(a, b);
        }
        let bytes = [&l.k, &l.v]
            .iter()
            .map(|r| r.codes.capacity() + 4 * r.scales.capacity())
            .sum::<usize>();
        let fp32 = 4 * (k.capacity() + v.capacity());
        assert_eq!(bytes, 2 * n * (D + 4));
        assert!(bytes * 19 <= (fp32 / 2) * 10);
        let mut scores = Vec::with_capacity(n);
        let mut a = [0.; D];
        let mut b = [0.; D];
        reference(&k, &v, &q, &mut a, &mut scores);
        l.attend(0..n, 0, &q, &mut b, &mut scores);
        let similarity = cosine(&a, &b);
        assert!(similarity >= 0.999, "cosine={similarity}");
        let mut elapsed = [std::time::Duration::ZERO; 2];
        let runs = if cfg!(debug_assertions) { 1 } else { 32 };
        for r in 0..runs {
            for j in [r % 2, 1 - r % 2] {
                let mut out = [0.; D];
                let start = Instant::now();
                if j == 0 {
                    reference(&k, &v, black_box(&q), &mut out, &mut scores);
                } else {
                    l.attend(0..n, 0, black_box(&q), &mut out, &mut scores);
                }
                black_box(out);
                elapsed[j] += start.elapsed();
            }
        }
        println!("DECODE tokens={n} width={D} runs={runs} cosine={similarity:.7} bytes_f32={fp32} bytes_f16_equiv={} bytes_q8={bytes} f32_us={} q8_us={}",fp32/2,(elapsed[0]/runs as u32).as_micros(),(elapsed[1]/runs as u32).as_micros());
    }
}
