//! Procedural monsters without Bevy: the seeded spider rig, analytic leg IK, the stepping gait, the
//! ground probe boundary and the scripted path driver.
//!
//! Frame: Y up, right-handed, metres, like the game and the physics. The body frame has +X right, +Y up
//! and −Z forward, with its origin at the cephalothorax centre (the hip plane). Yaw 0 looks along −Z.
//!
//! Purity: every function is a pure function of its inputs (no clocks, no `HashMap`, f32 only, legs
//! iterated by index), so the same seed, params and command sequence give the same rig and the same walk
//! bit for bit. The gait tick order is documented in [`gait`].

pub mod gait;
pub mod ground;
mod hash;
pub mod ik;
mod params;
pub mod path;
mod rng;
pub mod spider;

pub use gait::{BodyCommand, BodyPose, Gait, LegState, Phase, TickReport, neighbours};
pub use glam::{Quat, Vec2, Vec3};
pub use ground::{FlatGround, GroundProbe};
pub use hash::rig_hash;
pub use ik::{LegPose, solve_leg};
pub use params::*;
pub use path::{LoopPath, PathFollower, yaw_of};
pub use spider::{BodySegment, LegRig, RigError, Side, SpiderRig, generate_spider};
