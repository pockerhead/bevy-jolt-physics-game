//! Same building and config give a bit-identical structure: raw-bit digest over every public field
//! of every block and bond, from two separate city generations.

mod common;

use common::{SEEDS, shipped_config, shipped_params, structures_of};
use structure::{BlockKind, BondEnd, BondKind, Material, Structure, Vec2, Vec3};

#[derive(Default)]
struct Digest(u64, usize);

impl Digest {
    fn bytes(&mut self, bytes: &[u8]) {
        if self.1 == 0 {
            self.0 = 0xcbf2_9ce4_8422_2325;
        }
        for &b in bytes {
            self.0 = (self.0 ^ u64::from(b)).wrapping_mul(0x100_0000_01b3);
        }
        self.1 += bytes.len();
    }
    fn u32(&mut self, v: u32) {
        self.bytes(&v.to_le_bytes());
    }
    fn f32(&mut self, v: f32) {
        self.u32(v.to_bits());
    }
    fn vec2(&mut self, v: Vec2) {
        self.f32(v.x);
        self.f32(v.y);
    }
    fn vec3(&mut self, v: Vec3) {
        self.f32(v.x);
        self.f32(v.y);
        self.f32(v.z);
    }
}

fn digest(structures: &[Structure]) -> (u64, usize) {
    let mut d = Digest::default();
    for s in structures {
        d.vec3(s.frame().translation);
        for c in s.frame().rotation.to_array() {
            d.f32(c);
        }
        d.bytes(&s.total_mass().to_bits().to_le_bytes());
        d.u32(s.blocks().len() as u32);
        for b in s.blocks() {
            d.u32(match b.kind {
                BlockKind::Column => 0,
                BlockKind::Slab => 1,
                BlockKind::WallPanel => 2,
                BlockKind::Window => 3,
            });
            d.u32(b.level);
            d.u32(match b.material {
                Material::Concrete => 0,
                Material::Steel => 1,
                Material::Glass => 2,
            });
            d.vec3(b.center);
            d.vec3(b.half_extents);
            d.f32(b.mass);
            d.u32(b.host.unwrap_or(u32::MAX));
        }
        d.u32(s.bonds().len() as u32);
        for b in s.bonds() {
            d.u32(b.a);
            d.u32(match b.b {
                BondEnd::Ground => u32::MAX,
                BondEnd::Block(x) => x,
            });
            d.u32(match b.kind {
                BondKind::Ground => 0,
                BondKind::Vertical => 1,
                BondKind::Lateral => 2,
                BondKind::Attachment => 3,
            });
            d.u32(u32::from(b.contact.normal_axis));
            d.vec2(b.contact.size);
            d.f32(b.contact.area);
            d.vec3(b.contact.anchor);
            d.f32(b.static_load);
            d.f32(b.max_force);
            d.f32(b.max_torque);
        }
    }
    (d.0, d.1)
}

#[test]
fn same_seed_gives_bit_identical_structures() {
    let cfg = shipped_config();
    for seed in SEEDS {
        let first: Vec<Structure> = structures_of(seed, &shipped_params(), &cfg)
            .into_iter()
            .map(|e| e.structure)
            .collect();
        let second: Vec<Structure> = structures_of(seed, &shipped_params(), &cfg)
            .into_iter()
            .map(|e| e.structure)
            .collect();
        let (a, b) = (digest(&first), digest(&second));
        assert!(a.1 > 0, "GATE BROKEN: seed {seed}: empty digest");
        assert_eq!(a, b, "seed {seed}");
    }
}
