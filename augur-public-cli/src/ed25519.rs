// Copyright 2026 Augmentation AI
// SPDX-License-Identifier: Apache-2.0
// Modified for the public distribution.
// Copyright 2026 Augmentation AI
// SPDX-License-Identifier: Apache-2.0

use crate::security::sha512_bytes;
use crate::PublicRuntimeError;

const SPKI_ED25519_PREFIX: [u8; 12] = [
    0x30, 0x2a, 0x30, 0x05, 0x06, 0x03, 0x2b, 0x65, 0x70, 0x03, 0x21, 0x00,
];

// Field prime p = 2^255 - 19 in little-endian bytes.
const P_LE: [u8; 32] = [
    0xed, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff,
    0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0x7f,
];

// Group order L = 2^252 + 27742317777372353535851937790883648493 in little-endian bytes.
const L_LE: [u8; 32] = [
    0xed, 0xd3, 0xf5, 0x5c, 0x1a, 0x63, 0x12, 0x58, 0xd6, 0x9c, 0xf7, 0xa2, 0xde, 0xf9, 0xde, 0x14,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x10,
];

const MASK51: u64 = (1u64 << 51) - 1;

#[derive(Clone, Copy, Debug, Default)]
struct Fe([u64; 5]);

impl Fe {
    const ZERO: Fe = Fe([0, 0, 0, 0, 0]);
    const ONE: Fe = Fe([1, 0, 0, 0, 0]);

    fn from_bytes_canonical(bytes: &[u8; 32]) -> Result<Self, PublicRuntimeError> {
        let mut norm = *bytes;
        norm[31] &= 0x7f;
        // Reject non-canonical y >= p (RFC 8032 strict decoding).
        for i in (0..32).rev() {
            if norm[i] < P_LE[i] {
                break;
            }
            if norm[i] > P_LE[i] || i == 0 {
                return Err(PublicRuntimeError::SignatureInvalid(
                    "non-canonical field element".to_string(),
                ));
            }
        }
        Ok(Self::from_bytes_unchecked(&norm))
    }

    fn from_bytes_unchecked(b: &[u8; 32]) -> Self {
        let load64 = |off: usize| -> u64 {
            u64::from_le_bytes(b[off..off + 8].try_into().unwrap())
        };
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
        // Add 4*p before subtracting so each limb stays positive; rhs limbs are < 2^52.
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
        let a0 = a[0] as u128;
        let a1 = a[1] as u128;
        let a2 = a[2] as u128;
        let a3 = a[3] as u128;
        let a4 = a[4] as u128;
        let b0 = b[0] as u128;
        let b1 = b[1] as u128;
        let b2 = b[2] as u128;
        let b3 = b[3] as u128;
        let b4 = b[4] as u128;
        let b1_19 = b1 * 19;
        let b2_19 = b2 * 19;
        let b3_19 = b3 * 19;
        let b4_19 = b4 * 19;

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
        // p - 2 = 2^255 - 21 = 0x7fff...ffeb (big endian)
        let mut exp = [0xffu8; 32];
        exp[0] = 0x7f;
        exp[31] = 0xeb;
        self.pow_bits_be(&exp)
    }

    fn pow_p_minus_5_over_8(self) -> Self {
        // (p - 5) / 8 = 2^252 - 3 = 0x0fff...fffd (big endian)
        let mut exp = [0xffu8; 32];
        exp[0] = 0x0f;
        exp[31] = 0xfd;
        self.pow_bits_be(&exp)
    }
}

fn edwards_d() -> Fe {
    let num = Fe([121665, 0, 0, 0, 0]).neg();
    let den = Fe([121666, 0, 0, 0, 0]).invert();
    num.mul(den)
}

fn sqrt_m1() -> Fe {
    // 2^((p - 1) / 4) mod p; (p - 1) / 4 = 2^253 - 5 = 0x1fff...fffb (big endian)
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

impl ExtendedPoint {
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
        // Bx is positive (even) so bit 255 in encoding is 0.
        Self::decompress(&y_bytes).expect("Ed25519 basepoint must decompress cleanly")
    }

    fn decompress(bytes: &[u8; 32]) -> Result<Self, PublicRuntimeError> {
        let sign_bit = (bytes[31] >> 7) & 1;
        let y = Fe::from_bytes_canonical(bytes)?;
        let y2 = y.sq();
        let u = y2.sub(Fe::ONE);
        let v = edwards_d().mul(y2).add(Fe::ONE);
        // x = u * v^3 * (u * v^7)^((p-5)/8)
        let v3 = v.sq().mul(v);
        let v7 = v3.sq().mul(v);
        let mut x = u.mul(v3).mul(u.mul(v7).pow_p_minus_5_over_8());
        let check = v.mul(x.sq());
        if !check.eq_field(u) {
            if check.eq_field(u.neg()) {
                x = x.mul(sqrt_m1());
            } else {
                return Err(PublicRuntimeError::SignatureInvalid(
                    "point not on Ed25519 curve".to_string(),
                ));
            }
        }
        if x.is_zero() && sign_bit == 1 {
            return Err(PublicRuntimeError::SignatureInvalid(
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
        let d2 = edwards_d().add(edwards_d());
        let a = self.x.sq();
        let b = self.y.sq();
        let c = self.z.sq().add(self.z.sq());
        let h = a.add(b);
        let e = h.sub(self.x.add(self.y).sq());
        let g = a.sub(b);
        let f = c.add(g);
        let _ = d2;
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
                acc = acc.double();
                if ((scalar[byte_idx] >> bit) & 1) == 1 {
                    acc = acc.add(base);
                }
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

pub fn decode_ed25519_public_key_bytes(raw: &[u8]) -> Result<[u8; 32], PublicRuntimeError> {
    if raw.len() == 32 {
        let mut out = [0u8; 32];
        out.copy_from_slice(raw);
        return Ok(out);
    }
    if raw.len() == 44 && raw[..12] == SPKI_ED25519_PREFIX {
        let mut out = [0u8; 32];
        out.copy_from_slice(&raw[12..44]);
        return Ok(out);
    }
    Err(PublicRuntimeError::SignatureInvalid(
        "public key must be 32-byte raw Ed25519 or 44-byte SPKI DER".to_string(),
    ))
}

fn scalar_is_canonical(s: &[u8; 32]) -> bool {
    for i in (0..32).rev() {
        if s[i] < L_LE[i] {
            return true;
        }
        if s[i] > L_LE[i] {
            return false;
        }
    }
    false
}

fn reduce_64bytes_mod_l(digest: &[u8; 64]) -> [u8; 32] {
    // Big-endian bit-by-bit shift-and-subtract over 256-bit remainder (using [u64; 5] little-endian limbs).
    let mut l_limbs = [0u64; 5];
    for i in 0..4 {
        l_limbs[i] = u64::from_le_bytes(L_LE[i * 8..i * 8 + 8].try_into().unwrap());
    }
    let mut rem = [0u64; 5];
    for byte_idx in (0..64).rev() {
        for bit in (0..8).rev() {
            // rem <<= 1
            let mut carry = ((digest[byte_idx] >> bit) & 1) as u64;
            for slot in &mut rem {
                let next_carry = *slot >> 63;
                *slot = (*slot << 1) | carry;
                carry = next_carry;
            }
            // if rem >= L { rem -= L }
            let mut ge = true;
            for i in (0..5).rev() {
                if rem[i] > l_limbs[i] {
                    ge = true;
                    break;
                }
                if rem[i] < l_limbs[i] {
                    ge = false;
                    break;
                }
            }
            if ge {
                let mut borrow: u128 = 0;
                for i in 0..5 {
                    let sub = (l_limbs[i] as u128) + borrow;
                    if (rem[i] as u128) >= sub {
                        rem[i] = ((rem[i] as u128) - sub) as u64;
                        borrow = 0;
                    } else {
                        rem[i] = (((1u128 << 64) + (rem[i] as u128)) - sub) as u64;
                        borrow = 1;
                    }
                }
            }
        }
    }
    let mut out = [0u8; 32];
    for i in 0..4 {
        out[i * 8..i * 8 + 8].copy_from_slice(&rem[i].to_le_bytes());
    }
    out
}

pub fn verify_ed25519(
    pubkey_raw_or_spki: &[u8],
    message: &[u8],
    signature: &[u8],
) -> Result<(), PublicRuntimeError> {
    let pub_raw = decode_ed25519_public_key_bytes(pubkey_raw_or_spki)?;
    if signature.len() != 64 {
        return Err(PublicRuntimeError::SignatureInvalid(
            "Ed25519 signature must be exactly 64 bytes".to_string(),
        ));
    }
    let mut r_bytes = [0u8; 32];
    let mut s_bytes = [0u8; 32];
    r_bytes.copy_from_slice(&signature[..32]);
    s_bytes.copy_from_slice(&signature[32..64]);

    if !scalar_is_canonical(&s_bytes) {
        return Err(PublicRuntimeError::SignatureInvalid(
            "non-canonical signature scalar S >= L".to_string(),
        ));
    }

    let a_point = ExtendedPoint::decompress(&pub_raw)?;
    if a_point.is_small_order() {
        return Err(PublicRuntimeError::SignatureInvalid(
            "small-order or identity Ed25519 public key rejected".to_string(),
        ));
    }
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
        return Err(PublicRuntimeError::SignatureInvalid(
            "Ed25519 equation [S]B == R + [k]A failed".to_string(),
        ));
    }
    Ok(())
}
