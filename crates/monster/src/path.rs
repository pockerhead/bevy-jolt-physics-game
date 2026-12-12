//! Scripted walk path and its open-loop follower.

use glam::Vec2;

/// Yaw of a horizontal direction `d = (x, z)`; yaw 0 looks along −Z (the game's `yaw_basis`).
pub fn yaw_of(dir: Vec2) -> f32 {
    (-dir.x).atan2(-dir.y)
}

/// A polyline in `(x, z)`, open or closed, parametrised by arc length.
#[derive(Clone, Debug, PartialEq)]
pub struct LoopPath {
    points: Vec<Vec2>,
    /// Cumulative arc length at the start of each segment, plus the total at the end.
    starts: Vec<f32>,
    closed: bool,
}

impl LoopPath {
    /// At least two finite points and no zero-length segment (including the closing one).
    pub fn new(points: &[Vec2], closed: bool) -> Result<Self, String> {
        if points.len() < 2 {
            return Err("a path needs at least two points".into());
        }
        if points.iter().any(|p| !p.is_finite()) {
            return Err("path points must be finite".into());
        }
        let count = if closed {
            points.len()
        } else {
            points.len() - 1
        };
        let mut starts = Vec::with_capacity(count + 1);
        let mut total = 0.0_f32;
        for i in 0..count {
            let len = points[i].distance(points[(i + 1) % points.len()]);
            if len <= 0.0 {
                return Err(format!("path segment {i} has zero length"));
            }
            starts.push(total);
            total += len;
        }
        starts.push(total);
        Ok(Self {
            points: points.to_vec(),
            starts,
            closed,
        })
    }

    pub fn length(&self) -> f32 {
        *self.starts.last().expect("starts is never empty")
    }

    pub fn closed(&self) -> bool {
        self.closed
    }

    /// Segment index and local parameter of arc length `s` (closed paths wrap, open paths clamp).
    fn locate(&self, s: f32) -> (usize, f32) {
        let total = self.length();
        let s = if self.closed {
            s.rem_euclid(total)
        } else {
            s.clamp(0.0, total)
        };
        let segments = self.starts.len() - 1;
        let i = self.starts[1..segments]
            .partition_point(|&start| start <= s)
            .min(segments - 1);
        (i, s - self.starts[i])
    }

    fn segment(&self, i: usize) -> (Vec2, Vec2) {
        (self.points[i], self.points[(i + 1) % self.points.len()])
    }

    pub fn point_at(&self, s: f32) -> Vec2 {
        let (i, local) = self.locate(s);
        let (a, b) = self.segment(i);
        a + (b - a).normalize() * local
    }

    /// Unit tangent at `s`.
    pub fn tangent_at(&self, s: f32) -> Vec2 {
        let (i, _) = self.locate(s);
        let (a, b) = self.segment(i);
        (b - a).normalize()
    }
}

/// Arc-length cursor along a path. The command it issues does not read the body: a body that applies
/// less than commanded stays behind, so a progress law over the summed displacement sees it.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct PathFollower {
    pub s: f32,
}

impl PathFollower {
    /// `(delta, yaw)` for one tick: `delta = point_at(s + speed · dt) − point_at(s)`,
    /// `yaw = yaw_of(tangent_at(s + speed · dt))`.
    pub fn command(&self, path: &LoopPath, speed: f32, dt: f32) -> (Vec2, f32) {
        let ahead = self.s + speed * dt;
        (
            path.point_at(ahead) - path.point_at(self.s),
            yaw_of(path.tangent_at(ahead)),
        )
    }

    /// Moves the cursor by the accepted fraction of the commanded arc length.
    pub fn advance(&mut self, accepted: f32, speed: f32, dt: f32) {
        self.s += accepted * speed * dt;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn yaw_matches_the_game_basis() {
        assert!(yaw_of(Vec2::new(0.0, -1.0)).abs() < 1e-6);
        assert!((yaw_of(Vec2::new(-1.0, 0.0)) - std::f32::consts::FRAC_PI_2).abs() < 1e-6);
        assert!((yaw_of(Vec2::new(1.0, 0.0)) + std::f32::consts::FRAC_PI_2).abs() < 1e-6);
    }

    #[test]
    fn rejects_bad_paths() {
        assert!(LoopPath::new(&[Vec2::ZERO], false).is_err());
        assert!(LoopPath::new(&[Vec2::ZERO, Vec2::ZERO], false).is_err());
        assert!(LoopPath::new(&[Vec2::ZERO, Vec2::X, Vec2::ZERO], true).is_err());
        assert!(LoopPath::new(&[Vec2::ZERO, Vec2::new(f32::NAN, 0.0)], false).is_err());
    }

    #[test]
    fn command_on_a_straight_segment_is_speed_dt_along_the_tangent() {
        let path = LoopPath::new(&[Vec2::new(0.0, 0.0), Vec2::new(100.0, 0.0)], false).unwrap();
        let follower = PathFollower { s: 10.0 };
        let (delta, yaw) = follower.command(&path, 3.0, 0.5);
        assert!((delta - Vec2::new(1.5, 0.0)).length() < 1e-5);
        assert!((yaw - yaw_of(Vec2::X)).abs() < 1e-6);
    }

    #[test]
    fn advance_scales_by_accepted() {
        let mut follower = PathFollower { s: 2.0 };
        follower.advance(0.5, 4.0, 0.25);
        assert!((follower.s - 2.5).abs() < 1e-6);
    }

    #[test]
    fn closed_paths_wrap_and_open_paths_clamp() {
        let square = [
            Vec2::new(0.0, 0.0),
            Vec2::new(10.0, 0.0),
            Vec2::new(10.0, 10.0),
            Vec2::new(0.0, 10.0),
        ];
        let closed = LoopPath::new(&square, true).unwrap();
        assert!((closed.length() - 40.0).abs() < 1e-5);
        assert!((closed.point_at(45.0) - Vec2::new(5.0, 0.0)).length() < 1e-4);
        assert!((closed.point_at(-5.0) - Vec2::new(0.0, 5.0)).length() < 1e-4);
        assert!((closed.tangent_at(35.0) - Vec2::new(0.0, -1.0)).length() < 1e-6);
        let open = LoopPath::new(&square, false).unwrap();
        assert!((open.length() - 30.0).abs() < 1e-5);
        assert!((open.point_at(100.0) - Vec2::new(0.0, 10.0)).length() < 1e-4);
        assert!((open.point_at(-1.0) - Vec2::ZERO).length() < 1e-6);
        // Past the end of an open path the command is zero: the follower stops.
        let (delta, _) = PathFollower { s: 30.0 }.command(&open, 3.0, 1.0);
        assert_eq!(delta, Vec2::ZERO);
    }
}
