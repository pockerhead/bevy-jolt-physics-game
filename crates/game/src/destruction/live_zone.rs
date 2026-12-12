//! Zones in which resting debris stays dynamic: a vertical cylinder around an entity's origin (the
//! hero), from `floor` m under it up, where no destruction body becomes static rubble, neither by
//! its rest (`lifetime`, `stress::fragments`) nor by the debris budget (`stress::budget`). A body
//! buried around the hero stays pushable, so the hero can always dig out; rubble merged before
//! stays. A body skipped here stays live (it counts against the caps, and the budget does not
//! remove it either) and is judged again at its next merge judgement, so it merges once the zone
//! has moved on. The zone is read at the pose of the tick, and a body is held when one zone holds
//! it, whatever the order of the zones.

use bevy::ecs::system::SystemParam;
use bevy::prelude::*;

/// A zone of live debris around this entity's `Transform` origin (module docs).
#[derive(Component, Clone, Copy, Debug, PartialEq)]
pub struct KeepDebrisLive {
    /// Radius of the cylinder around the vertical axis through the origin, m.
    pub radius: f32,
    /// Depth of the cylinder's floor under the origin, m.
    pub floor: f32,
}

impl KeepDebrisLive {
    /// Whether the zone at `origin` holds the box of half extents `half` at `pose`: the box's world
    /// bounding box reaches above the floor and lies within `radius` of the axis horizontally. The
    /// bounding box makes the test a little wider than the box itself.
    pub fn holds(&self, origin: Vec3, half: Vec3, pose: &Transform) -> bool {
        let extent = Mat3::from_quat(pose.rotation).abs() * half;
        let (min, max) = (pose.translation - extent, pose.translation + extent);
        if max.y <= origin.y - self.floor {
            return false;
        }
        let dx = (min.x - origin.x).max(origin.x - max.x).max(0.0);
        let dz = (min.z - origin.z).max(origin.z - max.z).max(0.0);
        dx * dx + dz * dz < self.radius * self.radius
    }
}

/// Every zone at its pose of the tick.
#[derive(SystemParam)]
pub struct LiveZones<'w, 's> {
    zones: Query<'w, 's, (&'static Transform, &'static KeepDebrisLive)>,
}

impl LiveZones<'_, '_> {
    /// Whether a zone holds one of `boxes` (half extents, world pose): the body they make stays
    /// live.
    pub fn hold(&self, boxes: &[(Vec3, Transform)]) -> bool {
        self.zones.iter().any(|(at, zone)| {
            boxes
                .iter()
                .any(|(half, pose)| zone.holds(at.translation, *half, pose))
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const ZONE: KeepDebrisLive = KeepDebrisLive {
        radius: 1.5,
        floor: 1.3,
    };
    const HALF: Vec3 = Vec3::splat(0.2);

    fn held(at: Vec3, rotation: Quat) -> bool {
        let origin = Vec3::new(10.0, 1.3, -4.0);
        ZONE.holds(
            origin,
            HALF,
            &Transform::from_translation(origin + at).with_rotation(rotation),
        )
    }

    /// Above the feet, at any height, inside the radius (to the box's nearest side): held; under
    /// the feet or outside the radius: not.
    #[test]
    fn the_zone_is_a_cylinder_from_the_feet_up() {
        let id = Quat::IDENTITY;
        assert!(held(Vec3::ZERO, id), "at the origin");
        assert!(held(Vec3::new(0.0, 40.0, 0.0), id), "high above");
        assert!(held(Vec3::new(0.0, -1.2, 0.0), id), "at the feet");
        assert!(!held(Vec3::new(0.0, -1.6, 0.0), id), "under the feet");
        assert!(held(Vec3::new(1.65, 0.0, 0.0), id), "its side inside");
        assert!(!held(Vec3::new(1.75, 0.0, 0.0), id), "its side outside");
        assert!(held(Vec3::new(-1.2, 0.0, 1.0), id), "diagonal inside");
        assert!(!held(Vec3::new(-1.4, 0.0, 1.2), id), "diagonal outside");
        // Turned 45 degrees about Y, the box reaches 0.2 * sqrt(2) along X.
        let turned = Quat::from_rotation_y(std::f32::consts::FRAC_PI_4);
        assert!(held(Vec3::new(1.75, 0.0, 0.0), turned), "a turned box");
    }
}
