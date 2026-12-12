//! Quantized structure hash for committed goldens: FNV-1a 64 over a canonical little-endian
//! encoding. Every list is prefixed with its length; floats are rounded to the quanta below, so
//! sub-quantum noise does not count as a change.

use crate::bonds::{BondEnd, BondKind};
use crate::layout::BlockKind;
use crate::{Material, Structure};
use glam::{Quat, Vec2, Vec3};

/// Bumped on any change of the encoding below.
const HASH_SCHEMA_VERSION: u32 = 1;
/// Distance quantum: 1 mm, in quanta per metre.
const DISTANCE_PER_M: f64 = 1e3;
/// Quaternion component quantum: 1e-6.
const QUAT_PER_UNIT: f64 = 1e6;
/// Mass quantum: 1 g, in quanta per kg.
const MASS_PER_KG: f64 = 1e3;
/// Area quantum: 1e-6 m², in quanta per m².
const AREA_PER_M2: f64 = 1e6;
/// Load and force quantum: 1 N.
const FORCE_PER_N: f64 = 1.0;
/// Torque quantum: 1 N·m.
const TORQUE_PER_NM: f64 = 1.0;

/// Byte sink of the canonical encoding.
#[derive(Clone, Debug, Default)]
pub struct Writer(Vec<u8>);

impl Writer {
    /// FNV-1a 64 of everything written so far.
    pub fn finish(&self) -> u64 {
        let mut h = 0xcbf2_9ce4_8422_2325_u64;
        for &byte in &self.0 {
            h = (h ^ u64::from(byte)).wrapping_mul(0x100_0000_01b3);
        }
        h
    }

    fn u8(&mut self, v: u8) {
        self.0.push(v);
    }

    fn u32(&mut self, v: u32) {
        self.0.extend_from_slice(&v.to_le_bytes());
    }

    fn u64(&mut self, v: u64) {
        self.0.extend_from_slice(&v.to_le_bytes());
    }

    fn len(&mut self, n: usize) {
        self.u32(u32::try_from(n).expect("list length exceeds u32"));
    }

    fn quantized(&mut self, v: f32, per_unit: f64) {
        let scaled = f64::from(v) * per_unit;
        assert!(
            scaled.is_finite() && scaled.abs() < 9.0e18,
            "cannot quantize {v} × {per_unit}"
        );
        self.0
            .extend_from_slice(&(scaled.round() as i64).to_le_bytes());
    }

    fn vec2(&mut self, v: Vec2, per_unit: f64) {
        self.quantized(v.x, per_unit);
        self.quantized(v.y, per_unit);
    }

    fn vec3(&mut self, v: Vec3, per_unit: f64) {
        self.quantized(v.x, per_unit);
        self.quantized(v.y, per_unit);
        self.quantized(v.z, per_unit);
    }

    fn quat(&mut self, q: Quat) {
        for c in q.to_array() {
            self.quantized(c, QUAT_PER_UNIT);
        }
    }
}

fn block_kind(kind: BlockKind) -> u8 {
    match kind {
        BlockKind::Column => 0,
        BlockKind::Slab => 1,
        BlockKind::WallPanel => 2,
        BlockKind::Window => 3,
    }
}

fn material(m: Material) -> u8 {
    match m {
        Material::Concrete => 0,
        Material::Steel => 1,
        Material::Glass => 2,
    }
}

fn bond_kind(kind: BondKind) -> u8 {
    match kind {
        BondKind::Ground => 0,
        BondKind::Vertical => 1,
        BondKind::Lateral => 2,
        BondKind::Attachment => 3,
    }
}

/// Writes the canonical encoding of one building's structure: its index, frame, blocks and bonds.
pub fn structure_hash(building_index: u32, s: &Structure, w: &mut Writer) {
    w.u32(building_index);
    w.vec3(s.frame().translation, DISTANCE_PER_M);
    w.quat(s.frame().rotation);
    w.len(s.blocks().len());
    for b in s.blocks() {
        w.u8(block_kind(b.kind));
        w.u32(b.level);
        w.u8(material(b.material));
        w.u32(b.host.unwrap_or(u32::MAX));
        w.vec3(b.center, DISTANCE_PER_M);
        w.vec3(b.half_extents, DISTANCE_PER_M);
        w.quantized(b.mass, MASS_PER_KG);
    }
    w.len(s.bonds().len());
    for b in s.bonds() {
        w.u32(b.a);
        w.u32(match b.b {
            BondEnd::Ground => u32::MAX,
            BondEnd::Block(i) => i,
        });
        w.u8(bond_kind(b.kind));
        w.u8(b.contact.normal_axis);
        w.vec2(b.contact.size, DISTANCE_PER_M);
        w.quantized(b.contact.area, AREA_PER_M2);
        w.vec3(b.contact.anchor, DISTANCE_PER_M);
        w.quantized(b.static_load, FORCE_PER_N);
        w.quantized(b.max_force, FORCE_PER_N);
        w.quantized(b.max_torque, TORQUE_PER_NM);
    }
}

/// Hash of the structures of every building of one city seed, in building order.
pub fn corpus_hash(seed: u64, structures: &[Structure]) -> u64 {
    let mut w = Writer::default();
    w.u32(HASH_SCHEMA_VERSION);
    w.u64(seed);
    w.len(structures.len());
    for (i, s) in structures.iter().enumerate() {
        structure_hash(
            u32::try_from(i).expect("building count exceeds u32"),
            s,
            &mut w,
        );
    }
    w.finish()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fnv_and_quantum_vectors() {
        assert_eq!(Writer::default().finish(), 0xcbf29ce484222325);
        let mut w = Writer::default();
        w.u8(b'a');
        assert_eq!(w.finish(), 0xaf63dc4c8601ec8c);
        // 1.2345 m → 1235 mm, matching citygen's quantum vector.
        let mut w = Writer::default();
        w.quantized(1.2345, DISTANCE_PER_M);
        assert_eq!(w.finish(), 0x08ce64bd5cc50a22);
    }

    #[test]
    #[should_panic(expected = "cannot quantize")]
    fn non_finite_panics() {
        Writer::default().quantized(f32::NAN, DISTANCE_PER_M);
    }
}
