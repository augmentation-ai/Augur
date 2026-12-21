// Copyright 2026 Augmentation AI
// SPDX-License-Identifier: Apache-2.0

//! Single-word integer seed, MT19937 and cached Box-Muller draws in reference order.
pub struct Random {
    s: [u32; 624],
    i: usize,
    spare: Option<f64>,
}
impl Random {
    pub fn new(seed: u32) -> Self {
        let mut s = [0u32; 624];
        s[0] = 19650218;
        for i in 1..624 {
            let p = s[i - 1];
            s[i] = 1812433253u32
                .wrapping_mul(p ^ (p >> 30))
                .wrapping_add(i as u32);
        }
        let mut i = 1;
        for (n, mul) in [(624, 1664525u32), (623, 1566083941)] {
            for _ in 0..n {
                let p = s[i - 1];
                s[i] ^= mul.wrapping_mul(p ^ (p >> 30));
                s[i] = if n == 624 {
                    s[i].wrapping_add(seed)
                } else {
                    s[i].wrapping_sub(i as u32)
                };
                i += 1;
                if i == 624 {
                    s[0] = s[623];
                    i = 1;
                }
            }
        }
        s[0] = 1 << 31;
        Self {
            s,
            i: 624,
            spare: None,
        }
    }
    fn word(&mut self) -> u32 {
        if self.i == 624 {
            for j in 0..624 {
                let x = (self.s[j] & 0x80000000) | (self.s[(j + 1) % 624] & 0x7fffffff);
                self.s[j] =
                    self.s[(j + 397) % 624] ^ (x >> 1) ^ if x & 1 == 1 { 0x9908b0df } else { 0 };
            }
            self.i = 0;
        }
        let mut y = self.s[self.i];
        self.i += 1;
        y ^= y >> 11;
        y ^= (y << 7) & 0x9d2c5680;
        y ^= (y << 15) & 0xefc60000;
        y ^ (y >> 18)
    }
    pub fn draw(&mut self) -> f64 {
        (f64::from(self.word() >> 5) * 67108864.0 + f64::from(self.word() >> 6))
            / 9007199254740992.0
    }
    pub fn index(&mut self, n: usize) -> usize {
        let shift = (n as u32).leading_zeros();
        loop {
            let v = (self.word() >> shift) as usize;
            if v < n {
                return v;
            }
        }
    }
    pub fn normal(&mut self) -> f64 {
        if let Some(z) = self.spare.take() {
            return z;
        }
        let theta = self.draw() * std::f64::consts::TAU;
        let r = (-2.0 * (1.0 - self.draw()).ln()).sqrt();
        self.spare = Some(theta.sin() * r);
        theta.cos() * r
    }
}
#[test]
fn sequence() {
    let mut r = Random::new(42);
    assert_eq!(r.draw(), 0.6394267984578837);
    assert_eq!(r.draw(), 0.025010755222666936);
}
