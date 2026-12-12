//! Bond stresses from a solved bond value, the elastic/fatal limits per mode, and Blast's damage
//! rule.
//!
//! A bond's contact is a rectangle with unit normal `n` (from `a` to `b`) and in-plane axes
//! `e_1`, `e_2` (the two other structure axes, ascending), sides `s_1`, `s_2`, area `A = s_1 s_2`.
//! With the bond's force `l` and moment `t` about the centroid (both as applied to node `a`):
//! - `f_n = l·n` (positive: the bond pulls `a` towards `b`, tension), `f_s = |l - f_n n|`;
//! - bending `M_k = t·e_k`, `σ_b = 6|M_1| / (A s_2) + 6|M_2| / (A s_1)` (rectangle section moduli:
//!   bending about `e_1` varies the stress along `e_2`);
//! - `σ_t = f_n / A + σ_b`, `σ_c = -f_n / A + σ_b`: the extreme fibre in tension and in compression;
//! - torsion `T = |t·n|`, `τ = f_s / A + T (min(s_1, s_2) / 2) / J_p`, `J_p = A (s_1² + s_2²) / 12`.
//!
//! Stresses act on the remaining area (`σ / health`); health never changes the solver's operator.

use crate::AngLin6;
use crate::graph::GraphBond;
use glam::DVec3;
use serde::Deserialize;

/// Extreme-fibre stresses of one bond, Pa. Compression and tension both carry the bending stress,
/// so both can be positive; either can be negative under pure axial load of the other sign.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct BondStress {
    pub compression: f64,
    pub tension: f64,
    pub shear: f64,
}

impl BondStress {
    /// The stresses on the remaining area of a bond with `health` (1.0 intact).
    pub fn on_remaining(self, health: f64) -> Self {
        Self {
            compression: self.compression / health,
            tension: self.tension / health,
            shear: self.shear / health,
        }
    }

    pub fn get(self, mode: Mode) -> f64 {
        match mode {
            Mode::Compression => self.compression,
            Mode::Tension => self.tension,
            Mode::Shear => self.shear,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Mode {
    Compression,
    Tension,
    Shear,
}

impl Mode {
    pub const ALL: [Mode; 3] = [Mode::Compression, Mode::Tension, Mode::Shear];
}

fn in_plane_axes(normal_axis: u8) -> [usize; 2] {
    match normal_axis {
        0 => [1, 2],
        1 => [0, 2],
        _ => [0, 1],
    }
}

/// Stresses of `bond` under force `lin` and moment `ang` (about the centroid, applied to `a`), at
/// full area.
pub fn bond_stress(bond: &GraphBond, ang: DVec3, lin: DVec3) -> BondStress {
    let (s1, s2) = (bond.size.x, bond.size.y);
    let area = bond.area;
    let n = bond.normal;
    let f_n = lin.dot(n);
    let f_s = (lin - f_n * n).length();
    let [e1, e2] = in_plane_axes(bond.normal_axis);
    let (m1, m2) = (ang[e1], ang[e2]);
    let bending = 6.0 * m1.abs() / (area * s2) + 6.0 * m2.abs() / (area * s1);
    let torsion = ang.dot(n).abs();
    let polar = area * (s1 * s1 + s2 * s2) / 12.0;
    BondStress {
        compression: -f_n / area + bending,
        tension: f_n / area + bending,
        shear: f_s / area + torsion * (s1.min(s2) / 2.0) / polar,
    }
}

/// [`bond_stress`] of a solved value.
pub fn stress_of(bond: &GraphBond, value: &AngLin6) -> BondStress {
    bond_stress(bond, value.ang.as_dvec3(), value.lin.as_dvec3())
}

/// Blast's stresses (`NvBlastExtStressSolver.cpp` `calcSolverBondStresses`): linear pressure plus
/// `2·moment / (A · node_dist)` for bending (on the normal stress) and twist (on shear),
/// `node_dist` the distance between the two node centres of mass. A reference output only.
pub fn blast_reference(bond: &GraphBond, ang: DVec3, lin: DVec3, node_dist: f64) -> BondStress {
    let area = bond.area;
    let n = bond.normal;
    let f_n = lin.dot(n);
    let normal = f_n / area;
    let shear = (lin.length_squared() - f_n * f_n).max(0.0).sqrt() / area;
    let twist = ang.dot(n).abs() / area;
    let bend = (ang.length_squared() - (ang.dot(n)).powi(2))
        .max(0.0)
        .sqrt()
        / area;
    let normal = normal + (bend * 2.0 / node_dist).copysign(normal);
    let shear = shear + twist * 2.0 / node_dist;
    BondStress {
        compression: (-normal).max(0.0),
        tension: normal.max(0.0),
        shear,
    }
}

/// Elastic and fatal limit of one mode, Pa (`0 < elastic <= fatal`).
#[derive(Clone, Copy, Debug, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ModeLimits {
    pub elastic: f64,
    pub fatal: f64,
}

impl ModeLimits {
    /// `(σ - elastic) / (fatal - elastic)` above the elastic limit, else 0 (Blast: a zero span
    /// divides by 1).
    pub fn excess(self, stress: f64) -> f64 {
        if stress > self.elastic {
            let span = self.fatal - self.elastic;
            (stress - self.elastic) / if span > 0.0 { span } else { 1.0 }
        } else {
            0.0
        }
    }

    pub fn scaled(self, factor: f64) -> Self {
        Self {
            elastic: self.elastic * factor,
            fatal: self.fatal * factor,
        }
    }
}

/// Limits of one bond (or one bond kind).
#[derive(Clone, Copy, Debug, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BondLimits {
    pub compression: ModeLimits,
    pub tension: ModeLimits,
    pub shear: ModeLimits,
}

impl BondLimits {
    pub fn get(&self, mode: Mode) -> ModeLimits {
        match mode {
            Mode::Compression => self.compression,
            Mode::Tension => self.tension,
            Mode::Shear => self.shear,
        }
    }

    pub fn scaled(&self, factor: f64) -> Self {
        Self {
            compression: self.compression.scaled(factor),
            tension: self.tension.scaled(factor),
            shear: self.shear.scaled(factor),
        }
    }

    /// Blast's damage multiplier (`NvBlastExtStressSolver.cpp` `generateStressDamage`): the
    /// compression excess if compression is over its elastic limit, else the tension excess, plus
    /// the shear excess. A multiplier >= 1 (one mode at its fatal limit) breaks the bond at once.
    pub fn multiplier(&self, stress: &BondStress) -> f64 {
        let normal = if stress.compression > self.compression.elastic {
            self.compression.excess(stress.compression)
        } else {
            self.tension.excess(stress.tension)
        };
        normal + self.shear.excess(stress.shear)
    }

    /// Any mode over its elastic limit.
    pub fn over_elastic(&self, stress: &BondStress) -> bool {
        Mode::ALL
            .iter()
            .any(|&m| stress.get(m) > self.get(m).elastic)
    }

    /// Any mode at or over its fatal limit (the bond breaks at once).
    pub fn over_fatal(&self, stress: &BondStress) -> bool {
        Mode::ALL
            .iter()
            .any(|&m| stress.get(m) >= self.get(m).fatal)
    }

    /// Largest `σ / fatal` over the modes.
    pub fn fatal_ratio(&self, stress: &BondStress) -> f64 {
        Mode::ALL
            .iter()
            .map(|&m| stress.get(m) / self.get(m).fatal)
            .fold(f64::NEG_INFINITY, f64::max)
    }
}

/// Health after one decision: stresses taken on the remaining area, `health -= health × multiplier`
/// (Blast). The bond breaks when the result is <= 0.
pub fn damaged_health(health: f64, full_area: &BondStress, limits: &BondLimits) -> f64 {
    if health <= 0.0 {
        return health;
    }
    let multiplier = limits.multiplier(&full_area.on_remaining(health));
    health - health * multiplier
}

#[cfg(test)]
mod tests {
    use super::*;
    use glam::DVec2;
    use structure::BondKind;

    /// A contact with normal +Y and sides `s1` (X) by `s2` (Z).
    fn bond(s1: f64, s2: f64) -> GraphBond {
        GraphBond {
            id: 0,
            kind: BondKind::Vertical,
            a: 0,
            b: Some(1),
            centroid: DVec3::ZERO,
            normal_axis: 1,
            normal: DVec3::Y,
            size: DVec2::new(s1, s2),
            area: s1 * s2,
        }
    }

    fn close(a: f64, b: f64) {
        assert!((a - b).abs() <= 1e-6 * b.abs().max(1.0), "{a} vs {b}");
    }

    #[test]
    fn pure_axial() {
        let b = bond(0.4, 0.3);
        // The bond pushes a away from b: compression.
        let s = bond_stress(&b, DVec3::ZERO, DVec3::new(0.0, -1.2e5, 0.0));
        close(s.compression, 1.2e5 / 0.12);
        close(s.tension, -1.2e5 / 0.12);
        close(s.shear, 0.0);
        let s = bond_stress(&b, DVec3::ZERO, DVec3::new(3.0e4, 0.0, 4.0e4));
        close(s.shear, 5.0e4 / 0.12);
        close(s.compression, 0.0);
    }

    /// A 4.0 x 0.3 m contact: bending about X (the 4 m side) varies the stress across the 0.3 m
    /// depth (weak), bending about Z across the 4 m width (strong).
    #[test]
    fn bending_strong_and_weak() {
        let b = bond(4.0, 0.3);
        let area = 1.2;
        let moment = 1.0e4;
        // About e_1 = X: W = s1 s2² / 6 = 4 · 0.09 / 6 = 0.06.
        let weak = bond_stress(&b, DVec3::new(moment, 0.0, 0.0), DVec3::ZERO);
        close(weak.tension, moment / 0.06);
        close(weak.compression, moment / 0.06);
        close(weak.tension, 6.0 * moment / (area * 0.3));
        // About e_2 = Z: W = s2 s1² / 6 = 0.3 · 16 / 6 = 0.8.
        let strong = bond_stress(&b, DVec3::new(0.0, 0.0, moment), DVec3::ZERO);
        close(strong.tension, moment / 0.8);
        close(strong.compression, moment / 0.8);
        close(strong.shear, 0.0);
    }

    #[test]
    fn torsion() {
        let b = bond(0.4, 0.3);
        let polar = 0.12 * (0.16 + 0.09) / 12.0;
        let s = bond_stress(&b, DVec3::new(0.0, -500.0, 0.0), DVec3::ZERO);
        close(s.shear, 500.0 * 0.15 / polar);
        close(s.tension, 0.0);
    }

    #[test]
    fn remaining_area_and_blast_rule() {
        let limits = BondLimits {
            compression: ModeLimits {
                elastic: 10.0,
                fatal: 20.0,
            },
            tension: ModeLimits {
                elastic: 1.0,
                fatal: 2.0,
            },
            shear: ModeLimits {
                elastic: 4.0,
                fatal: 8.0,
            },
        };
        let s = BondStress {
            compression: 15.0,
            tension: 1.5,
            shear: 6.0,
        };
        // Compression over elastic: its excess wins over tension's; plus shear.
        close(limits.multiplier(&s), 0.5 + 0.5);
        close(damaged_health(1.0, &s, &limits), 0.0);
        let mild = BondStress {
            compression: 12.0,
            tension: 0.0,
            shear: 0.0,
        };
        close(damaged_health(1.0, &mild, &limits), 0.8);
        // At health 0.8 the same load is 15 Pa on the remaining area: multiplier 0.5.
        close(damaged_health(0.8, &mild, &limits), 0.4);
        assert!(limits.over_fatal(&BondStress {
            compression: 0.0,
            tension: 2.0,
            shear: 0.0
        }));
        assert!(!limits.over_elastic(&BondStress {
            compression: 10.0,
            tension: 1.0,
            shear: 4.0
        }));
    }
}
