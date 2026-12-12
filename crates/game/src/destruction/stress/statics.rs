//! Rigid-body statics and motion of island bodies (model D, used by `whole` and `domino`): the
//! centre of mass and inertia of a set of blocks as Jolt sees the island body, the velocity change
//! Jolt gave a body for estimated hit impulses, and the least-squares support forces that balance
//! a force and a moment on contact points.

use bevy::math::{DMat3, DVec3};
use bevy::prelude::*;
use structure::{Frame, Structure};

/// The volume-weighted centre of the blocks' boxes (Jolt's centre of mass of the island body).
pub fn box_centre(structure: &Structure, members: &[u32]) -> Vec3 {
    let (mut sum, mut volume) = (DVec3::ZERO, 0.0f64);
    for &block in members {
        let b = &structure.blocks()[block as usize];
        let v = 8.0 * f64::from(b.half_extents.x * b.half_extents.y * b.half_extents.z);
        sum += b.center.as_dvec3() * v;
        volume += v;
    }
    if volume > 0.0 {
        (sum / volume).as_vec3()
    } else {
        Vec3::ZERO
    }
}

/// The scalar inertia of a block (as a graph node): `m (w² + h² + d²) / 18`.
pub fn block_inertia(structure: &Structure, block: u32) -> f64 {
    let b = &structure.blocks()[block as usize];
    let side = 2.0 * b.half_extents.as_dvec3();
    f64::from(b.mass) * side.length_squared() / 18.0
}

/// The point forces `f_k` at `points` of least `Σ |f_k|²` with `Σ f_k = force` and
/// `Σ points_k × f_k = moment` (about the origin): `f_k = force / n + μ × q_k`, `q_k` the point
/// from the points' centroid, `μ` from `J μ = moment − centroid × force` with
/// `J = Σ (|q_k|² 1 − q_k q_kᵀ)`, solved by damped least squares `(J J + ε² 1)⁻¹ J` with
/// `ε = n span²`: points spread over much less than `span` (m) take little of the moment (a moment
/// about the line of collinear points, or any moment of one point, none), and what they leave the
/// free-body solve relieves; points spread over more take it as statics says.
pub fn support(points: &[DVec3], force: DVec3, moment: DVec3, span: f64) -> Vec<DVec3> {
    if points.is_empty() {
        return Vec::new();
    }
    let n = points.len() as f64;
    let centroid = points.iter().copied().sum::<DVec3>() / n;
    let mut j = DMat3::ZERO;
    for &p in points {
        let q = p - centroid;
        j += DMat3::IDENTITY * q.length_squared() - DMat3::from_cols(q * q.x, q * q.y, q * q.z);
    }
    let rest = moment - centroid.cross(force);
    let eps = (n * span * span).max(1e-9 * (j.x_axis.x + j.y_axis.y + j.z_axis.z));
    let damped = j * j + DMat3::IDENTITY * (eps * eps);
    let mu = if damped.determinant() > 0.0 {
        damped.inverse() * (j * rest)
    } else {
        DVec3::ZERO
    };
    points
        .iter()
        .map(|&p| force / n + mu.cross(p - centroid))
        .collect()
}

/// The velocity change (linear, angular; island frame) Jolt gave the island body of `members` for
/// the estimated impulses of `hits` (world point and impulse): its `mass` and the inertia of its boxes at one density scaled
/// to that mass about their volume-weighted centre `com` (Jolt's mass properties of the body).
pub fn hit_motion(
    structure: &Structure,
    members: &[u32],
    com: DVec3,
    mass: f64,
    frame: Frame,
    hits: &[(Vec3, Vec3)],
) -> (DVec3, DVec3) {
    let inverse = frame.rotation.conjugate();
    let (mut impulse, mut moment) = (DVec3::ZERO, DVec3::ZERO);
    for &(point, j) in hits {
        let applied = (inverse * j).as_dvec3();
        impulse += applied;
        moment += (frame.to_local(point).as_dvec3() - com).cross(applied);
    }
    if (impulse == DVec3::ZERO && moment == DVec3::ZERO) || mass <= 0.0 {
        return (DVec3::ZERO, DVec3::ZERO);
    }
    let (mut inertia, mut volume) = (DMat3::ZERO, 0.0f64);
    for &block in members {
        let b = &structure.blocks()[block as usize];
        let side = 2.0 * b.half_extents.as_dvec3();
        let v = side.x * side.y * side.z;
        let r = b.center.as_dvec3() - com;
        let own = DMat3::from_diagonal(
            DVec3::new(
                side.y * side.y + side.z * side.z,
                side.x * side.x + side.z * side.z,
                side.x * side.x + side.y * side.y,
            ) * (v / 12.0),
        );
        let shift = (DMat3::IDENTITY * r.length_squared()
            - DMat3::from_cols(r * r.x, r * r.y, r * r.z))
            * v;
        inertia += own + shift;
        volume += v;
    }
    let inertia = inertia * (mass / volume);
    let angular = if inertia.determinant().abs() > 0.0 {
        inertia.inverse() * moment
    } else {
        DVec3::ZERO
    };
    (impulse / mass, angular)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tower(floors: u32) -> Structure {
        use crate::config::tests::shipped_text;
        let cfg =
            structure::StructureConfig::from_ron_str(&shipped_text("world/structure.ron")).unwrap();
        let b = crate::proving_ground::building::tower_building(
            floors,
            (1, 1),
            3.6,
            0.0,
            cfg.bay_span,
            cfg.column.width,
            Vec2::ZERO,
        );
        structure::generate(&b, &cfg).unwrap()
    }

    /// The hit share of a step's velocity change is Jolt's for the body's mass and box inertia: a
    /// hit through the centre moves it by `J / m` without turning it, a couple turns it about its
    /// axis by `τ / I` (one box of sides `2h`: `I_x = m (h_y² + h_z²) / 3`) without moving it.
    #[test]
    fn hit_motion_is_jolts_velocity_change() {
        let s = tower(2);
        let block = 0u32;
        let b = &s.blocks()[block as usize];
        let (com, h, m) = (b.center, b.half_extents.as_dvec3(), 5.0e4f64);
        let frame = Frame {
            translation: Vec3::new(3.0, 1.0, -2.0),
            rotation: Quat::from_rotation_y(0.7),
        };
        let world = |p: Vec3| frame.to_world(p);
        let up = |v: Vec3| frame.rotation * v;
        let j = 1.0e5f32;
        let ix = m * (h.y * h.y + h.z * h.z) / 3.0;
        // The f32 pose round trip moves a point by ~1e-6 m: the angular bound is 1e-6 m x J over
        // the smallest moment of the box.
        let h2 = h * h;
        let imin = m * (h2.y + h2.z).min(h2.x + h2.z).min(h2.x + h2.y) / 3.0;
        let spin_floor = 1e-6 * f64::from(j) / imin;
        let through = [(world(com), up(Vec3::new(0.0, 0.0, j)))];
        let (dv, dw) = hit_motion(&s, &[block], com.as_dvec3(), m, frame, &through);
        assert!((dv - DVec3::new(0.0, 0.0, f64::from(j) / m)).length() < 1e-6 * dv.length());
        assert!(dw.length() < 10.0 * spin_floor, "{dw:?}");
        // A couple about x: +z at +y, -z at -y (arm 0.5 m each).
        let r = Vec3::new(0.0, 0.5, 0.0);
        let couple = [
            (world(com + r), up(Vec3::new(0.0, 0.0, j))),
            (world(com - r), up(Vec3::new(0.0, 0.0, -j))),
        ];
        let (dv, dw) = hit_motion(&s, &[block], com.as_dvec3(), m, frame, &couple);
        let torque = 2.0 * 0.5 * f64::from(j);
        assert!(dv.length() < 1e-6, "{dv:?}");
        assert!(
            (dw - DVec3::new(torque / ix, 0.0, 0.0)).length() < 1e-6 * (torque / ix),
            "{dw:?} vs {}",
            torque / ix
        );
    }

    /// The support forces balance the force and the moment on points spread far past the span
    /// (within the damping, `(ε/λ)²`: here 0.5%); one point takes the force and no moment; close
    /// points take little moment.
    #[test]
    fn support_balances_force_and_moment() {
        let points = [
            DVec3::new(-10.0, 0.0, -10.0),
            DVec3::new(10.0, 0.0, -10.0),
            DVec3::new(0.0, 0.0, 12.0),
        ];
        let force = DVec3::new(0.0, 9.81e6, 0.0);
        let at = DVec3::new(2.0, 30.0, 1.0);
        let moment = at.cross(force);
        let f = support(&points, force, moment, 2.0);
        let sum: DVec3 = f.iter().copied().sum();
        let m: DVec3 = points.iter().zip(&f).map(|(p, f)| p.cross(*f)).sum();
        assert!((sum - force).length() < 1e-6 * force.length());
        assert!(
            (m - moment).length() < 1e-2 * moment.length(),
            "{m:?} vs {moment:?}"
        );
        let one = support(&points[..1], force, moment, 2.0);
        assert!((one[0] - force).length() < 1e-9 * force.length());
        let close = [DVec3::ZERO, DVec3::new(0.05, 0.0, 0.0)];
        let f = support(&close, force, moment, 2.0);
        assert!(
            f.iter().all(|f| f.length() < 1.01 * force.length()),
            "{f:?}"
        );
    }
}
