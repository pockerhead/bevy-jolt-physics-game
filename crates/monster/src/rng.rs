//! Seeded substreams. `fnv1a64`, `stream` and `range_f32` mirror `citygen::rng` on purpose (citygen keeps
//! them crate-private): one seed hierarchy rule across the generators.

use rand_chacha::{
    ChaCha8Rng,
    rand_core::{Rng, SeedableRng},
};

pub(crate) const BODY: u64 = 1;
pub(crate) const LEGS: u64 = 2;

// FNV-1a is fixed here so RNG substreams are independent of Rust's hasher.
pub(crate) fn fnv1a64(bytes: &[u8]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325_u64;
    for &byte in bytes {
        h = (h ^ u64::from(byte)).wrapping_mul(0x100_0000_01b3);
    }
    h
}

pub(crate) fn stream(seed: u64, tag: u64, cell: u64) -> ChaCha8Rng {
    let mut bytes = [0_u8; 24];
    bytes[..8].copy_from_slice(&seed.to_le_bytes());
    bytes[8..16].copy_from_slice(&tag.to_le_bytes());
    bytes[16..].copy_from_slice(&cell.to_le_bytes());
    ChaCha8Rng::seed_from_u64(fnv1a64(&bytes))
}

fn unit_f32(rng: &mut impl Rng) -> f32 {
    (rng.next_u32() >> 8) as f32 * (1.0 / 16_777_216.0)
}

pub(crate) fn range_f32(rng: &mut impl Rng, lo: f32, hi: f32) -> f32 {
    lo + (hi - lo) * unit_f32(rng)
}
