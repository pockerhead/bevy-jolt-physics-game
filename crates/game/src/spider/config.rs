//! Strict loader of `assets/game/spider_walk.ron`: which spider walks and how it is driven.

use crate::config::{finite, positive};
use monster::{LoopPath, SpiderParams, Vec2};
use serde::Deserialize;

#[derive(Clone, Debug, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct SpiderWalkConfig {
    /// Rig seed passed to `monster::generate_spider`.
    pub seed: u64,
    /// Walk speed on the ground plane, m/s.
    pub speed: f32,
    pub driver: SpiderDriver,
}

/// How the body is driven (no AI in S6).
#[derive(Clone, Debug, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub enum SpiderDriver {
    /// A scripted polyline of `(x, z)` points, m. The walk starts at the first point facing along
    /// the first segment.
    Path {
        points: Vec<(f32, f32)>,
        closed: bool,
    },
    /// Starts at `start` `(x, z)` facing `heading_deg` (yaw, degrees; 0 looks along −Z) and walks
    /// toward the stand-in while it is farther than `distance`, m.
    FollowStandIn {
        start: (f32, f32),
        heading_deg: f32,
        distance: f32,
    },
}

impl SpiderDriver {
    /// The path of a `Path` driver (`None` for the follow driver).
    pub fn path(&self) -> Option<Result<LoopPath, String>> {
        match self {
            Self::Path { points, closed } => {
                let points: Vec<Vec2> = points.iter().map(|&(x, z)| Vec2::new(x, z)).collect();
                Some(LoopPath::new(&points, *closed))
            }
            Self::FollowStandIn { .. } => None,
        }
    }
}

impl SpiderWalkConfig {
    pub fn validate(&self) -> Result<(), String> {
        positive("speed", self.speed)?;
        match &self.driver {
            SpiderDriver::Path { points, .. } => {
                for (i, &(x, z)) in points.iter().enumerate() {
                    finite(&format!("driver.points[{i}].x"), x)?;
                    finite(&format!("driver.points[{i}].z"), z)?;
                }
                if let Some(Err(e)) = self.driver.path() {
                    return Err(format!("driver.points: {e}"));
                }
            }
            SpiderDriver::FollowStandIn {
                start,
                heading_deg,
                distance,
            } => {
                finite("driver.start.x", start.0)?;
                finite("driver.start.z", start.1)?;
                finite("driver.heading_deg", *heading_deg)?;
                positive("driver.distance", *distance)?;
            }
        }
        Ok(())
    }

    /// Checks against the species and the city: every path point or the follow start lies on the
    /// city ground square of edge `ground_size`, and `speed` is at most the gait's capacity speed
    /// (a necessary bound; the gait laws are proved for the named corpus only).
    pub fn validate_against(&self, params: &SpiderParams, ground_size: f32) -> Result<(), String> {
        let half = ground_size / 2.0;
        let on_ground = |field: String, (x, z): (f32, f32)| {
            if x.abs() > half || z.abs() > half {
                Err(format!(
                    "{field} ({x}, {z}) must lie on the city ground square [-{half}, {half}]²"
                ))
            } else {
                Ok(())
            }
        };
        match &self.driver {
            SpiderDriver::Path { points, .. } => {
                for (i, &p) in points.iter().enumerate() {
                    on_ground(format!("driver.points[{i}]"), p)?;
                }
            }
            SpiderDriver::FollowStandIn { start, .. } => on_ground("driver.start".into(), *start)?,
        }
        let cap = params.capacity_speed();
        if self.speed > cap {
            return Err(format!(
                "speed {} must be <= the gait's capacity speed {cap} m/s",
                self.speed
            ));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::tests::{expect_err, rejects_unknown, shipped};

    const REL: &str = "game/spider_walk.ron";

    fn base() -> SpiderWalkConfig {
        shipped(REL)
    }

    fn params() -> SpiderParams {
        shipped("monsters/spider.ron")
    }

    #[test]
    fn shipped_file_loads_and_validates() {
        let c = base();
        c.validate().unwrap();
        c.validate_against(&params(), 1400.0).unwrap();
    }

    /// The shipped loop is the pure crate's corpus loop: the 16-gon of radius 30 m around
    /// (0, −50), first point (30, −50), counter-clockwise.
    #[test]
    fn shipped_path_is_the_corpus_loop() {
        let SpiderDriver::Path { points, closed } = base().driver else {
            panic!("GATE BROKEN: the shipped driver is not a Path");
        };
        assert!(closed);
        assert_eq!(points.len(), 16);
        for (k, &(x, z)) in points.iter().enumerate() {
            let a = k as f32 * std::f32::consts::TAU / 16.0;
            let (ex, ez) = (30.0 * a.cos(), -50.0 + 30.0 * a.sin());
            assert!(
                (x - ex).abs() <= 1e-4 && (z - ez).abs() <= 1e-4,
                "point {k}: ({x}, {z}) vs ({ex}, {ez})"
            );
        }
    }

    #[test]
    fn spider_walk_validator_rules() {
        type Edit = Box<dyn Fn(&mut SpiderWalkConfig)>;
        let cases: Vec<(&str, Edit)> = vec![
            ("speed", Box::new(|c| c.speed = 0.0)),
            ("speed", Box::new(|c| c.speed = f32::NAN)),
            (
                "driver.points[3].z",
                Box::new(|c| {
                    if let SpiderDriver::Path { points, .. } = &mut c.driver {
                        points[3].1 = f32::INFINITY;
                    }
                }),
            ),
            (
                "driver.points: a path needs at least two points",
                Box::new(|c| {
                    if let SpiderDriver::Path { points, .. } = &mut c.driver {
                        points.truncate(1);
                    }
                }),
            ),
            (
                "driver.points: path segment 0 has zero length",
                Box::new(|c| {
                    if let SpiderDriver::Path { points, .. } = &mut c.driver {
                        points[1] = points[0];
                    }
                }),
            ),
            (
                "driver.distance",
                Box::new(|c| {
                    c.driver = SpiderDriver::FollowStandIn {
                        start: (0.0, 0.0),
                        heading_deg: 0.0,
                        distance: 0.0,
                    }
                }),
            ),
            (
                "driver.heading_deg",
                Box::new(|c| {
                    c.driver = SpiderDriver::FollowStandIn {
                        start: (0.0, 0.0),
                        heading_deg: f32::NAN,
                        distance: 25.0,
                    }
                }),
            ),
            (
                "driver.start.x",
                Box::new(|c| {
                    c.driver = SpiderDriver::FollowStandIn {
                        start: (f32::NAN, 0.0),
                        heading_deg: 0.0,
                        distance: 25.0,
                    }
                }),
            ),
        ];
        for (field, edit) in cases {
            let mut c = base();
            edit(&mut c);
            expect_err(c.validate(), field);
        }
    }

    #[test]
    fn walk_must_fit_the_ground_and_the_capacity_speed() {
        let p = params();
        let mut c = base();
        c.speed = p.capacity_speed() * 1.01;
        expect_err(c.validate_against(&p, 1400.0), "speed");
        c.speed = p.capacity_speed();
        c.validate_against(&p, 1400.0).unwrap();
        // The loop reaches x = 30 and z = -80: a 150 m square cuts it off.
        expect_err(c.validate_against(&p, 150.0), "driver.points[");
        c.driver = SpiderDriver::FollowStandIn {
            start: (0.0, -700.1),
            heading_deg: 0.0,
            distance: 25.0,
        };
        expect_err(c.validate_against(&p, 1400.0), "driver.start");
    }

    #[test]
    fn unknown_keys_are_rejected() {
        rejects_unknown::<SpiderWalkConfig>(REL, "\n(");
        rejects_unknown::<SpiderWalkConfig>(REL, "Path(\n");
    }
}
