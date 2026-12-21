// Copyright 2026 Augmentation AI
// SPDX-License-Identifier: Apache-2.0

use crate::security::encode_hex;
use crate::{MeshBusError, Result};

pub fn sha256_bytes(data: &[u8]) -> [u8; 32] {
    const K: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4,
        0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe,
        0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f,
        0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7,
        0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc,
        0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b,
        0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116,
        0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7,
        0xc67178f2,
    ];
    let mut h: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
        0x5be0cd19,
    ];
    let bit_len = (data.len() as u64).wrapping_mul(8);
    let mut padded = data.to_vec();
    padded.push(0x80);
    while padded.len() % 64 != 56 {
        padded.push(0);
    }
    padded.extend_from_slice(&bit_len.to_be_bytes());
    for block in padded.as_chunks::<64>().0 {
        let mut w = [0u32; 64];
        for i in 0..16 {
            w[i] = u32::from_be_bytes(block[i * 4..i * 4 + 4].try_into().unwrap());
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = h;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let temp1 = hh
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let temp2 = s0.wrapping_add(maj);
            hh = g;
            g = f;
            f = e;
            e = d.wrapping_add(temp1);
            d = c;
            c = b;
            b = a;
            a = temp1.wrapping_add(temp2);
        }
        for (slot, delta) in h.iter_mut().zip([a, b, c, d, e, f, g, hh]) {
            *slot = slot.wrapping_add(delta);
        }
    }
    let mut out = [0u8; 32];
    for (idx, word) in h.iter().enumerate() {
        out[idx * 4..idx * 4 + 4].copy_from_slice(&word.to_be_bytes());
    }
    out
}

pub fn sha256_hex(data: &[u8]) -> String {
    encode_hex(&sha256_bytes(data))
}

pub fn sha512_bytes(data: &[u8]) -> [u8; 64] {
    const K: [u64; 80] = [
        0x428a2f98d728ae22, 0x7137449123ef65cd, 0xb5c0fbcfec4d3b2f, 0xe9b5dba58189dbbc,
        0x3956c25bf348b538, 0x59f111f1b605d019, 0x923f82a4af194f9b, 0xab1c5ed5da6d8118,
        0xd807aa98a3030242, 0x12835b0145706fbe, 0x243185be4ee4b28c, 0x550c7dc3d5ffb4e2,
        0x72be5d74f27b896f, 0x80deb1fe3b1696b1, 0x9bdc06a725c71235, 0xc19bf174cf692694,
        0xe49b69c19ef14ad2, 0xefbe4786384f25e3, 0x0fc19dc68b8cd5b5, 0x240ca1cc77ac9c65,
        0x2de92c6f592b0275, 0x4a7484aa6ea6e483, 0x5cb0a9dcbd41fbd4, 0x76f988da831153b5,
        0x983e5152ee66dfab, 0xa831c66d2db43210, 0xb00327c898fb213f, 0xbf597fc7beef0ee4,
        0xc6e00bf33da88fc2, 0xd5a79147930aa725, 0x06ca6351e003826f, 0x142929670a0e6e70,
        0x27b70a8546d22ffc, 0x2e1b21385c26c926, 0x4d2c6dfc5ac42aed, 0x53380d139d95b3df,
        0x650a73548baf63de, 0x766a0abb3c77b2a8, 0x81c2c92e47edaee6, 0x92722c851482353b,
        0xa2bfe8a14cf10364, 0xa81a664bbc423001, 0xc24b8b70d0f89791, 0xc76c51a30654be30,
        0xd192e819d6ef5218, 0xd69906245565a910, 0xf40e35855771202a, 0x106aa07032bbd1b8,
        0x19a4c116b8d2d0c8, 0x1e376c085141ab53, 0x2748774cdf8eeb99, 0x34b0bcb5e19b48a8,
        0x391c0cb3c5c95a63, 0x4ed8aa4ae3418acb, 0x5b9cca4f7763e373, 0x682e6ff3d6b2b8a3,
        0x748f82ee5defb2fc, 0x78a5636f43172f60, 0x84c87814a1f0ab72, 0x8cc702081a6439ec,
        0x90befffa23631e28, 0xa4506cebde82bde9, 0xbef9a3f7b2c67915, 0xc67178f2e372532b,
        0xca273eceea26619c, 0xd186b8c721c0c207, 0xeada7dd6cde0eb1e, 0xf57d4f7fee6ed178,
        0x06f067aa72176fba, 0x0a637dc5a2c898a6, 0x113f9804bef90dae, 0x1b710b35131c471b,
        0x28db77f523047d84, 0x32caab7b40c72493, 0x3c9ebe0a15c9bebc, 0x431d67c49c100d4c,
        0x4cc5d4becb3e42b6, 0x597f299cfc657e2a, 0x5fcb6fab3ad6faec, 0x6c44198c4a475817,
    ];
    let mut h: [u64; 8] = [
        0x6a09e667f3bcc908, 0xbb67ae8584caa73b, 0x3c6ef372fe94f82b, 0xa54ff53a5f1d36f1,
        0x510e527fade682d1, 0x9b05688c2b3e6c1f, 0x1f83d9abfb41bd6b, 0x5be0cd19137e2179,
    ];
    let bit_len = (data.len() as u128).wrapping_mul(8);
    let mut padded = data.to_vec();
    padded.push(0x80);
    while padded.len() % 128 != 112 {
        padded.push(0);
    }
    padded.extend_from_slice(&bit_len.to_be_bytes());
    for block in padded.as_chunks::<128>().0 {
        let mut w = [0u64; 80];
        for i in 0..16 {
            w[i] = u64::from_be_bytes(block[i * 8..i * 8 + 8].try_into().unwrap());
        }
        for i in 16..80 {
            let s0 = w[i - 15].rotate_right(1) ^ w[i - 15].rotate_right(8) ^ (w[i - 15] >> 7);
            let s1 = w[i - 2].rotate_right(19) ^ w[i - 2].rotate_right(61) ^ (w[i - 2] >> 6);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = h;
        for i in 0..80 {
            let s1 = e.rotate_right(14) ^ e.rotate_right(18) ^ e.rotate_right(41);
            let ch = (e & f) ^ ((!e) & g);
            let temp1 = hh
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(28) ^ a.rotate_right(34) ^ a.rotate_right(39);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let temp2 = s0.wrapping_add(maj);
            hh = g;
            g = f;
            f = e;
            e = d.wrapping_add(temp1);
            d = c;
            c = b;
            b = a;
            a = temp1.wrapping_add(temp2);
        }
        for (slot, delta) in h.iter_mut().zip([a, b, c, d, e, f, g, hh]) {
            *slot = slot.wrapping_add(delta);
        }
        clear(&mut w);
    }
    clear(&mut padded);
    let mut out = [0u8; 64];
    for (idx, word) in h.iter().enumerate() {
        out[idx * 8..idx * 8 + 8].copy_from_slice(&word.to_be_bytes());
    }
    clear(&mut h);
    out
}

const SPKI_ED25519_PREFIX: [u8; 12] = [
    0x30, 0x2a, 0x30, 0x05, 0x06, 0x03, 0x2b, 0x65, 0x70, 0x03, 0x21, 0x00,
];

// Field prime p = 2^255 - 19 in little-endian bytes.
const P_LE: [u8; 32] = [
    0xed, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff,
    0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff,
    0xff, 0x7f,
];

// Group order L = 2^252 + 27742317777372353535851937790883648493 in little-endian bytes.
pub const ED25519_L_LE: [u8; 32] = [
    0xed, 0xd3, 0xf5, 0x5c, 0x1a, 0x63, 0x12, 0x58, 0xd6, 0x9c, 0xf7, 0xa2, 0xde, 0xf9, 0xde,
    0x14, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x10,
];

const MASK51: u64 = (1u64 << 51) - 1;

#[derive(Clone, Copy, Debug, Default)]
struct Fe([u64; 5]);

impl Fe {
    const ZERO: Fe = Fe([0, 0, 0, 0, 0]);
    const ONE: Fe = Fe([1, 0, 0, 0, 0]);

    fn from_bytes_canonical(bytes: &[u8; 32]) -> Result<Self> {
        let mut norm = *bytes;
        norm[31] &= 0x7f;
        for i in (0..32).rev() {
            if norm[i] < P_LE[i] {
                break;
            }
            if norm[i] > P_LE[i] || i == 0 {
                return Err(MeshBusError::Validation(
                    "non-canonical Ed25519 field element".to_string(),
                ));
            }
        }
        Ok(Self::from_bytes_unchecked(&norm))
    }

    fn from_bytes_unchecked(b: &[u8; 32]) -> Self {
        let load64 =
            |off: usize| -> u64 { u64::from_le_bytes(b[off..off + 8].try_into().unwrap()) };
        let t0 = load64(0) & MASK51;
        let t1 = (load64(6) >> 3) & MASK51;
        let t2 = (load64(12) >> 6) & MASK51;
        let t3 = (load64(19) >> 1) & MASK51;
        let t4 = (load64(24) >> 12) & MASK51;
        Fe([t0, t1, t2, t3, t4])
    }

    fn reduce_canonical(self) -> [u64; 5] {
        let mut t = self.0;
        for _ in 0..2 {
            let mut c = t[0] >> 51;
            t[0] &= MASK51;
            t[1] += c;
            c = t[1] >> 51;
            t[1] &= MASK51;
            t[2] += c;
            c = t[2] >> 51;
            t[2] &= MASK51;
            t[3] += c;
            c = t[3] >> 51;
            t[3] &= MASK51;
            t[4] += c;
            c = t[4] >> 51;
            t[4] &= MASK51;
            t[0] += c * 19;
        }
        let mut q = (t[0] + 19) >> 51;
        q = (t[1] + q) >> 51;
        q = (t[2] + q) >> 51;
        q = (t[3] + q) >> 51;
        q = (t[4] + q) >> 51;
        t[0] += 19 * q;
        let mut c = t[0] >> 51;
        t[0] &= MASK51;
        t[1] += c;
        c = t[1] >> 51;
        t[1] &= MASK51;
        t[2] += c;
        c = t[2] >> 51;
        t[2] &= MASK51;
        t[3] += c;
        c = t[3] >> 51;
        t[3] &= MASK51;
        t[4] += c;
        t[4] &= MASK51;
        t
    }

    fn to_bytes(self) -> [u8; 32] {
        let t = self.reduce_canonical();
        let mut s = [0u8; 32];
        let lo = (t[0] as u128) | ((t[1] as u128) << 51) | ((t[2] as u128) << 102);
        let hi = ((t[2] >> 26) as u128) | ((t[3] as u128) << 25) | ((t[4] as u128) << 76);
        s[0..16].copy_from_slice(&lo.to_le_bytes());
        s[16..32].copy_from_slice(&hi.to_le_bytes());
        s
    }

    fn is_zero(self) -> bool {
        self.to_bytes() == [0u8; 32]
    }

    fn is_negative(self) -> bool {
        (self.to_bytes()[0] & 1) == 1
    }

    fn eq_field(self, rhs: Self) -> bool {
        self.to_bytes() == rhs.to_bytes()
    }

    fn add(self, rhs: Self) -> Self {
        Fe([
            self.0[0] + rhs.0[0],
            self.0[1] + rhs.0[1],
            self.0[2] + rhs.0[2],
            self.0[3] + rhs.0[3],
            self.0[4] + rhs.0[4],
        ])
    }

    fn sub(self, rhs: Self) -> Self {
        let r = rhs.reduce_canonical();
        let p0 = 4 * (MASK51 - 18);
        let pm = 4 * MASK51;
        let out = Fe([
            self.0[0] + p0 - r[0],
            self.0[1] + pm - r[1],
            self.0[2] + pm - r[2],
            self.0[3] + pm - r[3],
            self.0[4] + pm - r[4],
        ]);
        Fe(out.reduce_canonical())
    }

    fn neg(self) -> Self {
        Self::ZERO.sub(self)
    }

    fn mul(self, rhs: Self) -> Self {
        let a = self.reduce_canonical();
        let b = rhs.reduce_canonical();
        let (a0, a1, a2, a3, a4) = (
            a[0] as u128,
            a[1] as u128,
            a[2] as u128,
            a[3] as u128,
            a[4] as u128,
        );
        let (b0, b1, b2, b3, b4) = (
            b[0] as u128,
            b[1] as u128,
            b[2] as u128,
            b[3] as u128,
            b[4] as u128,
        );
        let (b1_19, b2_19, b3_19, b4_19) = (b1 * 19, b2 * 19, b3 * 19, b4 * 19);

        let mut r0 = a0 * b0 + a1 * b4_19 + a2 * b3_19 + a3 * b2_19 + a4 * b1_19;
        let mut r1 = a0 * b1 + a1 * b0 + a2 * b4_19 + a3 * b3_19 + a4 * b2_19;
        let mut r2 = a0 * b2 + a1 * b1 + a2 * b0 + a3 * b4_19 + a4 * b3_19;
        let mut r3 = a0 * b3 + a1 * b2 + a2 * b1 + a3 * b0 + a4 * b4_19;
        let mut r4 = a0 * b4 + a1 * b3 + a2 * b2 + a3 * b1 + a4 * b0;

        let mask = MASK51 as u128;
        let mut c = r0 >> 51;
        r0 &= mask;
        r1 += c;
        c = r1 >> 51;
        r1 &= mask;
        r2 += c;
        c = r2 >> 51;
        r2 &= mask;
        r3 += c;
        c = r3 >> 51;
        r3 &= mask;
        r4 += c;
        c = r4 >> 51;
        r4 &= mask;
        r0 += c * 19;
        c = r0 >> 51;
        r0 &= mask;
        r1 += c;

        Fe([r0 as u64, r1 as u64, r2 as u64, r3 as u64, r4 as u64])
    }

    fn sq(self) -> Self {
        self.mul(self)
    }

    fn pow_bits_be(self, exp: &[u8; 32]) -> Self {
        let mut acc = Self::ONE;
        for &byte in exp {
            for bit in (0..8).rev() {
                acc = acc.sq();
                if ((byte >> bit) & 1) == 1 {
                    acc = acc.mul(self);
                }
            }
        }
        acc
    }

    fn invert(self) -> Self {
        let mut exp = [0xffu8; 32];
        exp[0] = 0x7f;
        exp[31] = 0xeb;
        self.pow_bits_be(&exp)
    }

    fn pow_p_minus_5_over_8(self) -> Self {
        let mut exp = [0xffu8; 32];
        exp[0] = 0x0f;
        exp[31] = 0xfd;
        self.pow_bits_be(&exp)
    }
}

fn edwards_d() -> Fe {
    // Public curve constant, shared by every addition.
    static D: std::sync::LazyLock<Fe> = std::sync::LazyLock::new(|| {
        let num = Fe([121665, 0, 0, 0, 0]).neg();
        let den = Fe([121666, 0, 0, 0, 0]).invert();
        num.mul(den)
    });
    *D
}

fn sqrt_m1() -> Fe {
    let mut exp = [0xffu8; 32];
    exp[0] = 0x1f;
    exp[31] = 0xfb;
    Fe([2, 0, 0, 0, 0]).pow_bits_be(&exp)
}

#[derive(Clone, Copy, Debug)]
struct ExtendedPoint {
    x: Fe,
    y: Fe,
    z: Fe,
    t: Fe,
}

// Hide the all-zero/all-one range from optimizations that could turn a
// bitwise blend back into a branch. Both candidates are always computed.
fn selection_mask(bit: u64) -> u64 {
    #[cfg(test)]
    SELECTIONS.with(|n| n.set(n.get() + 1));
    std::hint::black_box(0u64.wrapping_sub(bit))
}

fn select_limbs(a: [u64; 5], b: [u64; 5], mask: u64) -> [u64; 5] {
    std::array::from_fn(|i| (a[i] & !mask) | (b[i] & mask))
}

#[cfg(test)]
std::thread_local! {
    static SELECTIONS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

impl ExtendedPoint {
    fn select(a: Self, b: Self, mask: u64) -> Self {
        Self {
            x: Fe(select_limbs(a.x.0, b.x.0, mask)),
            y: Fe(select_limbs(a.y.0, b.y.0, mask)),
            z: Fe(select_limbs(a.z.0, b.z.0, mask)),
            t: Fe(select_limbs(a.t.0, b.t.0, mask)),
        }
    }

    const IDENTITY: Self = Self {
        x: Fe::ZERO,
        y: Fe::ONE,
        z: Fe::ONE,
        t: Fe::ZERO,
    };

    fn basepoint() -> Self {
        let four = Fe([4, 0, 0, 0, 0]);
        let five_inv = Fe([5, 0, 0, 0, 0]).invert();
        let by = four.mul(five_inv);
        let y_bytes = by.to_bytes();
        Self::decompress(&y_bytes).expect("Ed25519 basepoint must decompress cleanly")
    }

    fn compress(self) -> [u8; 32] {
        let recip_z = self.z.invert();
        let x = self.x.mul(recip_z);
        let y = self.y.mul(recip_z);
        let mut s = y.to_bytes();
        s[31] = (s[31] & 0x7f) | ((x.to_bytes()[0] & 1) << 7);
        s
    }

    fn decompress(bytes: &[u8; 32]) -> Result<Self> {
        let sign_bit = (bytes[31] >> 7) & 1;
        let y = Fe::from_bytes_canonical(bytes)?;
        let y2 = y.sq();
        let u = y2.sub(Fe::ONE);
        let v = edwards_d().mul(y2).add(Fe::ONE);
        let v3 = v.sq().mul(v);
        let v7 = v3.sq().mul(v);
        let mut x = u.mul(v3).mul(u.mul(v7).pow_p_minus_5_over_8());
        let check = v.mul(x.sq());
        if !check.eq_field(u) {
            if check.eq_field(u.neg()) {
                x = x.mul(sqrt_m1());
            } else {
                return Err(MeshBusError::Validation(
                    "point not on Ed25519 curve".to_string(),
                ));
            }
        }
        if x.is_zero() && sign_bit == 1 {
            return Err(MeshBusError::Validation(
                "invalid negative zero x coordinate".to_string(),
            ));
        }
        if (x.is_negative() as u8) != sign_bit {
            x = x.neg();
        }
        Ok(Self {
            x,
            y,
            z: Fe::ONE,
            t: x.mul(y),
        })
    }

    fn double(self) -> Self {
        let a = self.x.sq();
        let b = self.y.sq();
        let c = self.z.sq().add(self.z.sq());
        let h = a.add(b);
        let e = h.sub(self.x.add(self.y).sq());
        let g = a.sub(b);
        let f = c.add(g);
        Self {
            x: e.mul(f),
            y: g.mul(h),
            z: f.mul(g),
            t: e.mul(h),
        }
    }

    fn add(self, other: Self) -> Self {
        let k = edwards_d().add(edwards_d());
        let a = self.y.sub(self.x).mul(other.y.sub(other.x));
        let b = self.y.add(self.x).mul(other.y.add(other.x));
        let c = self.t.mul(k).mul(other.t);
        let dd = self.z.mul(other.z).add(self.z.mul(other.z));
        let e = b.sub(a);
        let f = dd.sub(c);
        let g = dd.add(c);
        let h = b.add(a);
        Self {
            x: e.mul(f),
            y: g.mul(h),
            z: f.mul(g),
            t: e.mul(h),
        }
    }

    fn scalar_mul_le(self, scalar: &[u8; 32]) -> Self {
        let mut acc = Self::IDENTITY;
        let base = self;
        for byte_idx in (0..32).rev() {
            for bit in (0..8).rev() {
                let doubled = acc.double();
                let added = doubled.add(base);
                let mask = selection_mask(u64::from((scalar[byte_idx] >> bit) & 1));
                acc = Self::select(doubled, added, mask);
            }
        }
        acc
    }

    fn eq_point(self, other: Self) -> bool {
        let x_eq = self.x.mul(other.z).eq_field(other.x.mul(self.z));
        let y_eq = self.y.mul(other.z).eq_field(other.y.mul(self.z));
        x_eq && y_eq
    }

    fn is_identity(self) -> bool {
        self.eq_point(Self::IDENTITY)
    }

    fn is_small_order(self) -> bool {
        let p2 = self.double();
        let p4 = p2.double();
        let p8 = p4.double();
        p8.is_identity()
    }
}

pub fn decode_ed25519_public_key_bytes(raw: &[u8]) -> Result<[u8; 32]> {
    let mut out = [0u8; 32];
    if raw.len() == 32 {
        out.copy_from_slice(raw);
    } else if raw.len() == 44 && raw[..12] == SPKI_ED25519_PREFIX {
        out.copy_from_slice(&raw[12..44]);
    } else {
        return Err(MeshBusError::Validation(
            "public key must be 32-byte raw Ed25519 or 44-byte SPKI DER".to_string(),
        ));
    }
    let pt = ExtendedPoint::decompress(&out)?;
    if pt.is_small_order() {
        return Err(MeshBusError::Validation(
            "small-order or identity Ed25519 public key rejected".to_string(),
        ));
    }
    Ok(out)
}

fn scalar_is_canonical(s: &[u8; 32]) -> bool {
    for i in (0..32).rev() {
        if s[i] < ED25519_L_LE[i] {
            return true;
        }
        if s[i] > ED25519_L_LE[i] {
            return false;
        }
    }
    false
}

fn reduce_64bytes_mod_l(digest: &[u8; 64]) -> [u8; 32] {
    let mut l_limbs = [0u64; 5];
    for i in 0..4 {
        l_limbs[i] = u64::from_le_bytes(ED25519_L_LE[i * 8..i * 8 + 8].try_into().unwrap());
    }
    let mut rem = [0u64; 5];
    for byte_idx in (0..64).rev() {
        for bit in (0..8).rev() {
            let mut carry = ((digest[byte_idx] >> bit) & 1) as u64;
            for slot in &mut rem {
                let next_carry = *slot >> 63;
                *slot = (*slot << 1) | carry;
                carry = next_carry;
            }
            // The previous remainder was below L, so one trial subtraction
            // suffices. Underflow sets bit 127 of the widened difference.
            let mut trial = [0u64; 5];
            let mut borrow = 0u128;
            for i in 0..5 {
                let diff = u128::from(rem[i]).wrapping_sub(u128::from(l_limbs[i]) + borrow);
                trial[i] = diff as u64;
                borrow = diff >> 127;
            }
            rem = select_limbs(trial, rem, selection_mask(borrow as u64));
        }
    }
    let mut out = [0u8; 32];
    for i in 0..4 {
        out[i * 8..i * 8 + 8].copy_from_slice(&rem[i].to_le_bytes());
    }
    clear(&mut rem);
    out
}

fn scalar_mul_add_mod_l(r: &[u8; 32], k: &[u8; 32], a: &[u8; 32]) -> [u8; 32] {
    let mut acc = [0u64; 64];
    for (i, &ri) in r.iter().enumerate() {
        acc[i] = u64::from(ri);
    }
    for (i, &ki) in k.iter().enumerate() {
        for (j, &aj) in a.iter().enumerate() {
            acc[i + j] += u64::from(ki) * u64::from(aj);
        }
    }
    let mut wide = [0u8; 64];
    let mut carry: u64 = 0;
    for i in 0..64 {
        let sum = acc[i] + carry;
        wide[i] = (sum & 0xff) as u8;
        carry = sum >> 8;
    }
    clear(&mut acc);
    let result = reduce_64bytes_mod_l(&wide);
    clear(&mut wide);
    result
}

// Best-effort clearing of explicit working buffers in safe Rust.
fn clear<T: Default + Copy>(buf: &mut [T]) {
    buf.fill(T::default());
    std::hint::black_box(buf);
}

fn expand_seed(seed: &[u8; 32]) -> ([u8; 32], [u8; 32]) {
    let mut h = sha512_bytes(seed);
    let mut a = [0u8; 32];
    a.copy_from_slice(&h[..32]);
    a[0] &= 248;
    a[31] &= 127;
    a[31] |= 64;
    let mut prefix = [0u8; 32];
    prefix.copy_from_slice(&h[32..64]);
    clear(&mut h);
    (a, prefix)
}

pub fn ed25519_public_key_from_seed(seed: &[u8; 32]) -> [u8; 32] {
    let (mut a, mut prefix) = expand_seed(seed);
    clear(&mut prefix);
    let public = ExtendedPoint::basepoint().scalar_mul_le(&a).compress();
    clear(&mut a);
    public
}

pub fn sign_ed25519(seed: &[u8; 32], message: &[u8]) -> [u8; 64] {
    let (mut a, mut prefix) = expand_seed(seed);
    let b_point = ExtendedPoint::basepoint();
    let pub_raw = b_point.scalar_mul_le(&a).compress();

    let mut r_in = Vec::with_capacity(32 + message.len());
    r_in.extend_from_slice(&prefix);
    r_in.extend_from_slice(message);
    clear(&mut prefix);
    let mut digest = sha512_bytes(&r_in);
    clear(&mut r_in);
    let mut r_scalar = reduce_64bytes_mod_l(&digest);
    clear(&mut digest);
    let r_bytes = b_point.scalar_mul_le(&r_scalar).compress();

    let mut k_in = Vec::with_capacity(64 + message.len());
    k_in.extend_from_slice(&r_bytes);
    k_in.extend_from_slice(&pub_raw);
    k_in.extend_from_slice(message);
    let k_scalar = reduce_64bytes_mod_l(&sha512_bytes(&k_in));

    let s_bytes = scalar_mul_add_mod_l(&r_scalar, &k_scalar, &a);
    clear(&mut r_scalar);
    clear(&mut a);
    let mut sig = [0u8; 64];
    sig[..32].copy_from_slice(&r_bytes);
    sig[32..64].copy_from_slice(&s_bytes);
    sig
}

pub fn verify_ed25519(pubkey_raw_or_spki: &[u8], message: &[u8], signature: &[u8]) -> Result<()> {
    let pub_raw = decode_ed25519_public_key_bytes(pubkey_raw_or_spki)?;
    if signature.len() != 64 {
        return Err(MeshBusError::Validation(
            "Ed25519 signature must be exactly 64 bytes".to_string(),
        ));
    }
    let mut r_bytes = [0u8; 32];
    let mut s_bytes = [0u8; 32];
    r_bytes.copy_from_slice(&signature[..32]);
    s_bytes.copy_from_slice(&signature[32..64]);

    if !scalar_is_canonical(&s_bytes) {
        return Err(MeshBusError::Validation(
            "non-canonical Ed25519 signature scalar S >= L".to_string(),
        ));
    }

    let a_point = ExtendedPoint::decompress(&pub_raw)?;
    let r_point = ExtendedPoint::decompress(&r_bytes)?;

    let mut hash_input = Vec::with_capacity(64 + message.len());
    hash_input.extend_from_slice(&r_bytes);
    hash_input.extend_from_slice(&pub_raw);
    hash_input.extend_from_slice(message);
    let h_digest = sha512_bytes(&hash_input);
    let k_scalar = reduce_64bytes_mod_l(&h_digest);

    let b_point = ExtendedPoint::basepoint();
    let lhs = b_point.scalar_mul_le(&s_bytes);
    let rhs = r_point.add(a_point.scalar_mul_le(&k_scalar));
    if !lhs.eq_point(rhs) {
        return Err(MeshBusError::Validation(
            "Ed25519 equation [S]B == R + [k]A failed".to_string(),
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::security::encode_hex;

    #[test]
    fn w6_fixed_selection_schedule() {
        let base = ExtendedPoint::basepoint();
        for byte in [0x00, 0x01, 0x55, 0xff] {
            SELECTIONS.with(|n| n.set(0));
            let _ = base.scalar_mul_le(&[byte; 32]);
            assert_eq!(SELECTIONS.with(|n| n.replace(0)), 256);
            let _ = reduce_64bytes_mod_l(&[byte; 64]);
            assert_eq!(SELECTIONS.with(|n| n.replace(0)), 512);
            let _ = sign_ed25519(&[byte; 32], b"schedule");
            assert_eq!(SELECTIONS.with(|n| n.replace(0)), 2 * 256 + 3 * 512);
        }
    }

    #[test]
    fn w6_masked_selection_and_reduction_boundaries() {
        let a = [0x55aa55aa55aa55aa; 5];
        let b = [0xaa55aa55aa55aa55; 5];
        assert_eq!(select_limbs(a, b, selection_mask(0)), a);
        assert_eq!(select_limbs(a, b, selection_mask(1)), b);
        let mut wide = [0u8; 64];
        wide[..32].copy_from_slice(&ED25519_L_LE);
        assert_eq!(reduce_64bytes_mod_l(&wide), [0; 32]);
        wide[0] -= 1;
        assert_eq!(reduce_64bytes_mod_l(&wide), wide[..32]);
        wide[0] += 2;
        let mut one = [0; 32];
        one[0] = 1;
        assert_eq!(reduce_64bytes_mod_l(&wide), one);
        assert!(base_times(&one).eq_point(ExtendedPoint::basepoint()));
        assert!(base_times(&[0; 32]).is_identity());
    }

    fn base_times(scalar: &[u8; 32]) -> ExtendedPoint {
        ExtendedPoint::basepoint().scalar_mul_le(scalar)
    }

    #[test]
    fn unit_sha256_sha512_kats_and_noncanonical_point_rejected() {
        assert_eq!(
            encode_hex(&sha256_bytes(b"abc")),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
        assert_eq!(
            encode_hex(&sha512_bytes(b"abc")),
            "ddaf35a193617abacc417349ae20413112e6fa4e89a97ea20a9eeee64b55d39a\
             2192992a274fc1a836ba3c23a3feebbd454d4423643ce80e2a9ac94fa54ca49f"
        );
        // Non-canonical y = p (= 2^255 - 19) must fail closed rc=65
        let err = decode_ed25519_public_key_bytes(&P_LE).unwrap_err();
        assert_eq!(err.exit_code(), 65);
    }
}
