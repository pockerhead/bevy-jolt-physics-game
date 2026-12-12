//! Stable rig hash for the goldens.

use crate::rng::fnv1a64;
use crate::spider::{Side, SpiderRig};
use glam::Vec3;

// Bumped on any change of the canonical encoding below.
const HASH_SCHEMA_VERSION: u32 = 1;
// Lengths are hashed at 1 mm, angles at 1e-6 rad, so sub-quantum noise does not count as a rig change.
const QUANTUM_PER_METRE: f32 = 1000.0;
const QUANTUM_PER_RADIAN: f32 = 1_000_000.0;

#[derive(Default)]
struct Writer(Vec<u8>);

impl Writer {
    fn u32(&mut self, v: u32) {
        self.0.extend_from_slice(&v.to_le_bytes());
    }
    fn u64(&mut self, v: u64) {
        self.0.extend_from_slice(&v.to_le_bytes());
    }
    fn quantized(&mut self, v: f32, quantum: f32) {
        self.0
            .extend_from_slice(&((v * quantum).round() as i64).to_le_bytes());
    }
    fn metres(&mut self, v: f32) {
        self.quantized(v, QUANTUM_PER_METRE);
    }
    fn vec3(&mut self, v: Vec3) {
        self.metres(v.x);
        self.metres(v.y);
        self.metres(v.z);
    }
}

/// FNV-1a 64 over the canonical rig encoding (lengths at 1 mm, angles at 1e-6 rad).
pub fn rig_hash(rig: &SpiderRig) -> u64 {
    let mut w = Writer::default();
    w.u32(HASH_SCHEMA_VERSION);
    w.u64(rig.seed);
    w.metres(rig.ride_height);
    w.u32(rig.body.len() as u32);
    for segment in &rig.body {
        w.vec3(segment.center);
        w.vec3(segment.half_extents);
    }
    w.u32(rig.legs.len() as u32);
    for leg in &rig.legs {
        w.u32(match leg.side {
            Side::Left => 0,
            Side::Right => 1,
        });
        w.u32(leg.pair);
        w.vec3(leg.hip);
        w.quantized(leg.rest_yaw, QUANTUM_PER_RADIAN);
        w.u32(leg.lengths.len() as u32);
        leg.lengths.iter().for_each(|&l| w.metres(l));
        w.u32(leg.radii.len() as u32);
        leg.radii.iter().for_each(|&r| w.metres(r));
        w.vec3(leg.rest_foot);
    }
    fnv1a64(&w.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fnv_vectors() {
        assert_eq!(fnv1a64(b""), 0xcbf29ce484222325);
        assert_eq!(fnv1a64(b"foobar"), 0x85944171f73967e8);
    }
}
