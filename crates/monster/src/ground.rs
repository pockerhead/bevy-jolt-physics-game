//! Ground height under a foot target.

use glam::Vec2;

/// Ground height under a horizontal point `xz = (x, z)`, m (world Y).
///
/// The flat probe is replaced by the plugin's `SpatialQuery` from M11 (a `SystemParam` wrapped in a
/// `GroundProbe` impl where the game builds its probe); the raw `JoltWorld` hatch is not used because it
/// lacks the M11 contract (pending removals visible, no entity mapping, no worker-count guarantee).
/// Walking over buildings or debris is out of scope until then.
pub trait GroundProbe {
    fn height_at(&self, xz: Vec2) -> f32;
}

/// A horizontal plane at height `y`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FlatGround {
    pub y: f32,
}

impl GroundProbe for FlatGround {
    fn height_at(&self, _xz: Vec2) -> f32 {
        self.y
    }
}
