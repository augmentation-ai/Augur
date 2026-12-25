// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026 Augmentation AI

//! Zero-dependency IEEE-754 binary16 (f16) converter (round-to-nearest-even).

#[inline]
pub fn f32_to_f16(v: f32) -> u16 {
    let bits = v.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32;
    let mant = bits & 0x7fffff;

    if exp == 255 {
        if mant == 0 {
            return sign | 0x7c00;
        }
        return sign | 0x7e00 | ((mant >> 13) as u16).max(1);
    }
    let exp16 = exp - 127 + 15;
    if exp16 >= 31 {
        return sign | 0x7c00;
    }
    if exp16 <= 0 {
        if exp16 < -10 {
            return sign;
        }
        let m = (mant | 0x800000) >> (1 - exp16);
        let rounded = (m + 0x1000) >> 13;
        return sign | (rounded as u16);
    }
    let mut h = sign | ((exp16 as u16) << 10) | ((mant >> 13) as u16);
    if (mant & 0x1fff) > 0x1000 || ((mant & 0x1fff) == 0x1000 && (h & 1) == 1) {
        h = h.wrapping_add(1);
    }
    h
}

#[inline]
pub fn f16_to_f32(h: u16) -> f32 {
    let sign = ((h as u32) & 0x8000) << 16;
    let exp = (h >> 10) & 0x1f;
    let mant = (h & 0x03ff) as u32;
    if exp == 0 {
        if mant == 0 {
            return f32::from_bits(sign);
        }
        let mut m = mant;
        let mut e = -14i32;
        while (m & 0x0400) == 0 {
            m <<= 1;
            e -= 1;
        }
        m &= 0x03ff;
        let bits = sign | (((e + 127) as u32) << 23) | (m << 13);
        return f32::from_bits(bits);
    }
    if exp == 31 {
        let bits = sign | 0x7f80_0000 | (mant << 13);
        return f32::from_bits(bits);
    }
    let bits = sign | (((exp as u32) + (127 - 15)) << 23) | (mant << 13);
    f32::from_bits(bits)
}
