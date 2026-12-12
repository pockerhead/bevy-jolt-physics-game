//! Pure boss-fight scoring: typed score events, the fight ledger, coolness and the E–SSS grade.
//! Weights, coolness shares and grade thresholds come from `assets/game/scoring.ron`, whose header
//! documents every formula. Coolness and grade are exact integer arithmetic; floats are for display.

use bevy::prelude::{Message, Resource};
use serde::Deserialize;
use std::fmt;

/// One scoring fact reported by a gameplay source (debris, collapses, hero actions).
#[derive(Message, Clone, Copy, Debug, PartialEq)]
pub enum ScoreEvent {
    /// Debris hit a monster with this impulse (N·s).
    DebrisHit { impulse: f32 },
    /// A building collapsed; the fraction of its mass that moved.
    BuildingCollapsed { mass_moved_fraction: f32 },
    /// A collapse landed on a monster; the fraction of the collapsed mass that hit it.
    CollapseCombo { mass_on_monster_fraction: f32 },
    /// One collapse set off others; `links` buildings fell in the chain (GDD §8 rewards long chains).
    Chain { links: u32 },
    /// A monster died under a collapse.
    KillByCollapse,
    /// A building was brought down while the hero was in the air (GDD §8 "снос в полёте").
    AirborneDemolition,
    /// The hero hit a monster directly.
    DirectHit,
}

/// The kind of a [`ScoreEvent`]; indexes the ledger's per-kind totals.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ScoreKind {
    DebrisHit,
    BuildingCollapsed,
    CollapseCombo,
    Chain,
    KillByCollapse,
    AirborneDemolition,
    DirectHit,
}

impl ScoreKind {
    pub const ALL: [ScoreKind; 7] = [
        ScoreKind::DebrisHit,
        ScoreKind::BuildingCollapsed,
        ScoreKind::CollapseCombo,
        ScoreKind::Chain,
        ScoreKind::KillByCollapse,
        ScoreKind::AirborneDemolition,
        ScoreKind::DirectHit,
    ];

    pub fn index(self) -> usize {
        self as usize
    }

    /// ASCII label for the results screen (the default font has no Cyrillic).
    pub fn label(self) -> &'static str {
        match self {
            ScoreKind::DebrisHit => "Debris hit",
            ScoreKind::BuildingCollapsed => "Building collapse",
            ScoreKind::CollapseCombo => "Collapse combo",
            ScoreKind::Chain => "Chain collapse",
            ScoreKind::KillByCollapse => "Kill by collapse",
            ScoreKind::AirborneDemolition => "Airborne demolition",
            ScoreKind::DirectHit => "Direct hit",
        }
    }
}

// ---- scoring.ron --------------------------------------------------------------------------------

#[derive(Deserialize, Clone, Debug)]
#[serde(deny_unknown_fields)]
pub struct DebrisHitCfg {
    pub points_per_impulse: f64,
    pub max_points: u64,
    pub cool_permille: u16,
}

#[derive(Deserialize, Clone, Debug)]
#[serde(deny_unknown_fields)]
pub struct ScaledCfg {
    pub points: f64,
    pub cool_permille: u16,
}

#[derive(Deserialize, Clone, Debug)]
#[serde(deny_unknown_fields)]
pub struct ComboCfg {
    pub points: f64,
    pub multiplier: f64,
    pub cool_permille: u16,
}

#[derive(Deserialize, Clone, Debug)]
#[serde(deny_unknown_fields)]
pub struct ChainCfg {
    pub points_per_link: f64,
    pub cool_permille: u16,
}

#[derive(Deserialize, Clone, Debug)]
#[serde(deny_unknown_fields)]
pub struct FlatCfg {
    pub points: u64,
    pub cool_permille: u16,
}

#[derive(Deserialize, Clone, Debug)]
#[serde(deny_unknown_fields)]
pub struct CoolnessCfg {
    pub min_denominator: u64,
}

/// Per-mille coolness each grade needs; strictly increasing from `d` to `sss`.
#[derive(Deserialize, Clone, Debug)]
#[serde(deny_unknown_fields)]
pub struct GradeThresholds {
    pub d: u16,
    pub c: u16,
    pub b: u16,
    pub a: u16,
    pub s: u16,
    pub ss: u16,
    pub sss: u16,
}

impl GradeThresholds {
    /// The grades above E with their thresholds, lowest first.
    pub fn steps(&self) -> [(Grade, &'static str, u16); 7] {
        [
            (Grade::D, "d", self.d),
            (Grade::C, "c", self.c),
            (Grade::B, "b", self.b),
            (Grade::A, "a", self.a),
            (Grade::S, "s", self.s),
            (Grade::SS, "ss", self.ss),
            (Grade::SSS, "sss", self.sss),
        ]
    }

    fn validate(&self) -> Result<(), String> {
        if self.d == 0 {
            return Err("grades: d must be > 0".into());
        }
        let steps = self.steps();
        for pair in steps.windows(2) {
            let ((_, lo_name, lo), (_, hi_name, hi)) = (pair[0], pair[1]);
            if lo >= hi {
                return Err(format!(
                    "grades: {lo_name} ({lo}) must be < {hi_name} ({hi})"
                ));
            }
        }
        if self.sss > 1000 {
            return Err(format!("grades: sss ({}) must be <= 1000", self.sss));
        }
        Ok(())
    }
}

#[derive(Deserialize, Clone, Debug)]
#[serde(deny_unknown_fields)]
pub struct ResultsCfg {
    pub top_moments: u8,
}

/// `assets/game/scoring.ron`.
#[derive(Resource, Deserialize, Clone, Debug)]
#[serde(deny_unknown_fields)]
pub struct ScoringConfig {
    pub debris_hit: DebrisHitCfg,
    pub building_collapsed: ScaledCfg,
    pub collapse_combo: ComboCfg,
    pub chain: ChainCfg,
    pub kill_by_collapse: FlatCfg,
    pub airborne_demolition: FlatCfg,
    pub direct_hit: FlatCfg,
    pub coolness: CoolnessCfg,
    pub grades: GradeThresholds,
    pub results: ResultsCfg,
}

fn cool(field: &str, value: u16) -> Result<(), String> {
    if value <= 1000 {
        Ok(())
    } else {
        Err(format!(
            "{field}.cool_permille must be <= 1000, got {value}"
        ))
    }
}

fn positive_weight(field: &str, value: f64) -> Result<(), String> {
    if value.is_finite() && value > 0.0 {
        Ok(())
    } else {
        Err(format!("{field} must be finite and > 0, got {value}"))
    }
}

fn at_least_one(field: &str, value: u64) -> Result<(), String> {
    if value >= 1 {
        Ok(())
    } else {
        Err(format!("{field} must be >= 1, got {value}"))
    }
}

impl ScoringConfig {
    pub fn validate(&self) -> Result<(), String> {
        let d = &self.debris_hit;
        positive_weight("debris_hit.points_per_impulse", d.points_per_impulse)?;
        at_least_one("debris_hit.max_points", d.max_points)?;
        cool("debris_hit", d.cool_permille)?;
        positive_weight("building_collapsed.points", self.building_collapsed.points)?;
        cool("building_collapsed", self.building_collapsed.cool_permille)?;
        let c = &self.collapse_combo;
        positive_weight("collapse_combo.points", c.points)?;
        positive_weight("collapse_combo.multiplier", c.multiplier)?;
        if c.multiplier < 1.0 {
            return Err(format!(
                "collapse_combo.multiplier must be >= 1, got {}",
                c.multiplier
            ));
        }
        cool("collapse_combo", c.cool_permille)?;
        positive_weight("chain.points_per_link", self.chain.points_per_link)?;
        cool("chain", self.chain.cool_permille)?;
        for (name, flat) in [
            ("kill_by_collapse", &self.kill_by_collapse),
            ("airborne_demolition", &self.airborne_demolition),
            ("direct_hit", &self.direct_hit),
        ] {
            at_least_one(&format!("{name}.points"), flat.points)?;
            cool(name, flat.cool_permille)?;
        }
        at_least_one("coolness.min_denominator", self.coolness.min_denominator)?;
        if !(1..=10).contains(&self.results.top_moments) {
            return Err(format!(
                "results.top_moments must be in 1..=10, got {}",
                self.results.top_moments
            ));
        }
        self.grades.validate()
    }

    fn cool_permille(&self, kind: ScoreKind) -> u16 {
        match kind {
            ScoreKind::DebrisHit => self.debris_hit.cool_permille,
            ScoreKind::BuildingCollapsed => self.building_collapsed.cool_permille,
            ScoreKind::CollapseCombo => self.collapse_combo.cool_permille,
            ScoreKind::Chain => self.chain.cool_permille,
            ScoreKind::KillByCollapse => self.kill_by_collapse.cool_permille,
            ScoreKind::AirborneDemolition => self.airborne_demolition.cool_permille,
            ScoreKind::DirectHit => self.direct_hit.cool_permille,
        }
    }

    /// The kind and integer points of `ev`, after checking its payload.
    pub fn points(&self, ev: ScoreEvent) -> Result<(ScoreKind, u64), ScoreEventError> {
        // `as u64` saturates and maps NaN to 0; payloads are checked first anyway.
        // Weights are `f64` from the RON text on: an `f32` 0.02 is 0.0199999995 and rounds the
        // exact `.5` products down.
        let scaled = |weight: f64, payload: f64| (weight * payload).round() as u64;
        Ok(match ev {
            ScoreEvent::DebrisHit { impulse } => {
                if !impulse.is_finite() || impulse < 0.0 {
                    return Err(ScoreEventError(format!(
                        "DebrisHit impulse must be finite and >= 0, got {impulse}"
                    )));
                }
                let d = &self.debris_hit;
                let points = scaled(d.points_per_impulse, f64::from(impulse));
                (ScoreKind::DebrisHit, points.min(d.max_points))
            }
            ScoreEvent::BuildingCollapsed {
                mass_moved_fraction: f,
            } => {
                fraction("BuildingCollapsed mass_moved_fraction", f)?;
                let points = scaled(self.building_collapsed.points, f64::from(f));
                (ScoreKind::BuildingCollapsed, points)
            }
            ScoreEvent::CollapseCombo {
                mass_on_monster_fraction: f,
            } => {
                fraction("CollapseCombo mass_on_monster_fraction", f)?;
                let c = &self.collapse_combo;
                let points = scaled(c.points, f64::from(f) * c.multiplier);
                (ScoreKind::CollapseCombo, points)
            }
            ScoreEvent::Chain { links } => {
                if links == 0 {
                    return Err(ScoreEventError("Chain links must be >= 1".into()));
                }
                let points = scaled(self.chain.points_per_link, f64::from(links));
                (ScoreKind::Chain, points)
            }
            ScoreEvent::KillByCollapse => (ScoreKind::KillByCollapse, self.kill_by_collapse.points),
            ScoreEvent::AirborneDemolition => (
                ScoreKind::AirborneDemolition,
                self.airborne_demolition.points,
            ),
            ScoreEvent::DirectHit => (ScoreKind::DirectHit, self.direct_hit.points),
        })
    }
}

fn fraction(what: &str, f: f32) -> Result<(), ScoreEventError> {
    if f.is_finite() && (0.0..=1.0).contains(&f) {
        Ok(())
    } else {
        Err(ScoreEventError(format!(
            "{what} must be in [0, 1], got {f}"
        )))
    }
}

/// A score event whose payload is out of range; it is not recorded.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ScoreEventError(pub String);

impl fmt::Display for ScoreEventError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

// ---- ledger, coolness, grade --------------------------------------------------------------------

/// One recorded event for the results screen's moment list.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Moment {
    pub kind: ScoreKind,
    pub points: u64,
    /// Arrival order within the fight.
    pub seq: u32,
}

/// The current fight's score.
#[derive(Resource, Default, Clone, Debug)]
pub struct FightLedger {
    totals: [u64; 7],
    counts: [u32; 7],
    moments: Vec<Moment>,
    seq: u32,
}

/// Coolness as an exact fraction; `num / den` is per-mille.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Coolness {
    pub num: u128,
    pub den: u128,
}

impl Coolness {
    /// For display only.
    pub fn permille_f64(self) -> f64 {
        self.num as f64 / self.den as f64
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Grade {
    E,
    D,
    C,
    B,
    A,
    S,
    SS,
    SSS,
}

impl fmt::Display for Grade {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Grade::E => "E",
            Grade::D => "D",
            Grade::C => "C",
            Grade::B => "B",
            Grade::A => "A",
            Grade::S => "S",
            Grade::SS => "SS",
            Grade::SSS => "SSS",
        })
    }
}

/// The highest grade whose threshold `c` reaches (`num >= threshold * den`), else E.
pub fn grade_for(c: Coolness, g: &GradeThresholds) -> Grade {
    g.steps()
        .into_iter()
        .rev()
        .find(|&(_, _, t)| c.num >= u128::from(t) * c.den)
        .map_or(Grade::E, |(grade, _, _)| grade)
}

/// A settled fight, shown on the results screen.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FightResult {
    pub points: u64,
    pub coolness: Coolness,
    pub grade: Grade,
    pub moments: Vec<Moment>,
}

impl FightLedger {
    /// Adds `ev`; returns its points. On error the ledger is unchanged.
    pub fn record(&mut self, ev: ScoreEvent, cfg: &ScoringConfig) -> Result<u64, ScoreEventError> {
        let (kind, points) = cfg.points(ev)?;
        let i = kind.index();
        self.totals[i] = self.totals[i].saturating_add(points);
        self.counts[i] = self.counts[i].saturating_add(1);
        // A 0-point event is no moment worth showing.
        if points > 0 {
            self.moments.push(Moment {
                kind,
                points,
                seq: self.seq,
            });
            self.moments
                .sort_by(|a, b| b.points.cmp(&a.points).then(a.seq.cmp(&b.seq)));
            self.moments.truncate(usize::from(cfg.results.top_moments));
        }
        self.seq = self.seq.saturating_add(1);
        Ok(points)
    }

    pub fn reset(&mut self) {
        *self = Self::default();
    }

    pub fn total(&self) -> u64 {
        self.totals.iter().fold(0, |acc, &p| acc.saturating_add(p))
    }

    pub fn count(&self, kind: ScoreKind) -> u32 {
        self.counts[kind.index()]
    }

    pub fn moments(&self) -> &[Moment] {
        &self.moments
    }

    pub fn coolness(&self, cfg: &ScoringConfig) -> Coolness {
        let mut num = 0u128;
        let mut sum = 0u128;
        for kind in ScoreKind::ALL {
            let p = u128::from(self.totals[kind.index()]);
            num += p * u128::from(cfg.cool_permille(kind));
            sum += p;
        }
        Coolness {
            num,
            den: sum.max(u128::from(cfg.coolness.min_denominator)),
        }
    }

    pub fn settle(&self, cfg: &ScoringConfig) -> FightResult {
        let coolness = self.coolness(cfg);
        FightResult {
            points: self.total(),
            coolness,
            grade: grade_for(coolness, &cfg.grades),
            moments: self.moments.clone(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::tests::{expect_err, rejects_unknown, shipped};

    fn cfg() -> ScoringConfig {
        shipped("game/scoring.ron")
    }

    /// Kills worth 1 cool point, direct hits worth 1 plain point, no floor, shipped grades.
    fn unit_cfg() -> ScoringConfig {
        let mut c = cfg();
        c.kill_by_collapse = FlatCfg {
            points: 1,
            cool_permille: 1000,
        };
        c.direct_hit = FlatCfg {
            points: 1,
            cool_permille: 0,
        };
        c.coolness.min_denominator = 1;
        c
    }

    fn ledger(c: &ScoringConfig, kills: u32, hits: u32) -> FightLedger {
        let mut l = FightLedger::default();
        for _ in 0..kills {
            l.record(ScoreEvent::KillByCollapse, c).unwrap();
        }
        for _ in 0..hits {
            l.record(ScoreEvent::DirectHit, c).unwrap();
        }
        l
    }

    #[test]
    fn shipped_scoring_loads_and_validates() {
        cfg().validate().unwrap();
    }

    #[test]
    fn scoring_rejects_unknown_keys() {
        rejects_unknown::<ScoringConfig>("game/scoring.ron", "\n(");
        rejects_unknown::<ScoringConfig>("game/scoring.ron", "grades: (");
        rejects_unknown::<ScoringConfig>("game/scoring.ron", "collapse_combo: (");
    }

    #[test]
    fn grades_must_be_strictly_increasing() {
        let base = cfg();
        type Case = (&'static str, fn(&mut GradeThresholds));
        let cases: [Case; 4] = [
            ("grades: s (700) must be < ss (700)", |g| g.ss = g.s),
            ("grades: s (821) must be < ss (820)", |g| g.s = g.ss + 1),
            ("grades: d must be > 0", |g| g.d = 0),
            ("grades: sss (1001) must be <= 1000", |g| g.sss = 1001),
        ];
        for (needle, edit) in cases {
            let mut c = base.clone();
            edit(&mut c.grades);
            expect_err(c.validate(), needle);
        }
    }

    #[test]
    fn scoring_validator_rules() {
        let base = cfg();
        type Case = (&'static str, fn(&mut ScoringConfig));
        let cases: [Case; 9] = [
            ("debris_hit.points_per_impulse", |c| {
                c.debris_hit.points_per_impulse = f64::NAN
            }),
            ("building_collapsed.points", |c| {
                c.building_collapsed.points = 0.0
            }),
            ("chain.points_per_link", |c| c.chain.points_per_link = -1.0),
            ("collapse_combo.multiplier", |c| {
                c.collapse_combo.multiplier = 0.5
            }),
            ("debris_hit.max_points", |c| c.debris_hit.max_points = 0),
            ("direct_hit.points", |c| c.direct_hit.points = 0),
            ("airborne_demolition.cool_permille", |c| {
                c.airborne_demolition.cool_permille = 1001
            }),
            ("coolness.min_denominator", |c| {
                c.coolness.min_denominator = 0
            }),
            ("results.top_moments", |c| c.results.top_moments = 0),
        ];
        for (field, edit) in cases {
            let mut c = base.clone();
            edit(&mut c);
            expect_err(c.validate(), field);
        }
    }

    #[test]
    fn grade_table_hits_every_boundary() {
        let c = unit_cfg();
        // Literal table, not derived from `grade_for`; checked against the config below.
        let table = [
            (100, Grade::D, Grade::E),
            (250, Grade::C, Grade::D),
            (400, Grade::B, Grade::C),
            (550, Grade::A, Grade::B),
            (700, Grade::S, Grade::A),
            (820, Grade::SS, Grade::S),
            (920, Grade::SSS, Grade::SS),
        ];
        for ((grade, _, t), (t_lit, g_lit, _)) in c.grades.steps().into_iter().zip(table) {
            assert_eq!(
                (grade, t),
                (g_lit, t_lit),
                "GATE BROKEN: shipped grades moved"
            );
        }
        for (t, at, below) in table {
            let t = u32::from(t);
            let hit = ledger(&c, t, 1000 - t).settle(&c);
            assert_eq!(hit.grade, at, "coolness {t} per-mille");
            let miss = ledger(&c, t - 1, 1001 - t).settle(&c);
            assert_eq!(miss.grade, below, "coolness just under {t} per-mille");
        }
    }

    #[test]
    fn grade_is_monotone_in_coolness() {
        let c = unit_cfg();
        let mut first_n = Vec::<(Grade, u32)>::new();
        let mut prev = Grade::E;
        let mut l = ledger(&c, 0, 1000);
        for n in 0..=1000u32 {
            if n > 0 {
                // Swap one plain point for one cool point: n kills, 1000 - n hits.
                l.totals[ScoreKind::DirectHit.index()] -= 1;
                l.record(ScoreEvent::KillByCollapse, &c).unwrap();
            }
            assert_eq!(l.total(), 1000);
            let g = l.settle(&c).grade;
            assert!(g >= prev, "grade fell at n = {n}: {prev} -> {g}");
            if first_n.last().is_none_or(|&(last, _)| last != g) {
                first_n.push((g, n));
            }
            prev = g;
        }
        let mut expected = vec![(Grade::E, 0)];
        expected.extend(c.grades.steps().map(|(g, _, t)| (g, u32::from(t))));
        assert_eq!(first_n, expected);
    }

    #[test]
    fn raw_sum_does_not_set_the_grade() {
        let mut big_hits = cfg();
        big_hits.direct_hit.points = 1_000_000;
        let l = ledger(&big_hits, 0, 1);
        assert_eq!(l.total(), 1_000_000);
        assert_eq!(l.settle(&big_hits).grade, Grade::E);

        let c = cfg();
        let mut l = FightLedger::default();
        let collapses = 3 * c.coolness.min_denominator / 1000;
        for _ in 0..collapses {
            l.record(
                ScoreEvent::BuildingCollapsed {
                    mass_moved_fraction: 1.0,
                },
                &c,
            )
            .unwrap();
        }
        assert_eq!(l.total(), 3 * c.coolness.min_denominator);
        assert_eq!(l.settle(&c).grade, Grade::SSS);

        // A mixed fight above the floor keeps its grade when every event happens ten times.
        let mix = [
            ScoreEvent::BuildingCollapsed {
                mass_moved_fraction: 1.0,
            },
            ScoreEvent::KillByCollapse,
            ScoreEvent::DebrisHit { impulse: 2000.0 },
        ];
        let mut once = FightLedger::default();
        let mut tenfold = FightLedger::default();
        for (l, times) in [(&mut once, 1), (&mut tenfold, 10)] {
            for _ in 0..times {
                for ev in mix {
                    l.record(ev, &c).unwrap();
                }
                for _ in 0..300 {
                    l.record(ScoreEvent::DirectHit, &c).unwrap();
                }
            }
        }
        assert!(once.total() > c.coolness.min_denominator);
        let g = once.settle(&c).grade;
        assert!(Grade::E < g && g < Grade::SSS, "mixed fight graded {g}");
        assert_eq!(tenfold.settle(&c).grade, g);
    }

    #[test]
    fn min_denominator_caps_tiny_fights() {
        let c = cfg();
        let mut l = FightLedger::default();
        let points = l
            .record(
                ScoreEvent::BuildingCollapsed {
                    mass_moved_fraction: 0.1,
                },
                &c,
            )
            .unwrap();
        assert_eq!(points, 100);
        let r = l.settle(&c);
        assert_eq!(r.coolness.num / r.coolness.den, 33);
        assert_eq!(r.grade, Grade::E);
    }

    #[test]
    fn event_points_follow_the_formulas() {
        let c = cfg();
        let cases = [
            (
                ScoreEvent::CollapseCombo {
                    mass_on_monster_fraction: 0.5,
                },
                ScoreKind::CollapseCombo,
                1500,
            ),
            (
                ScoreEvent::DebrisHit { impulse: 1.0e6 },
                ScoreKind::DebrisHit,
                50,
            ),
            (
                ScoreEvent::DebrisHit { impulse: 1000.0 },
                ScoreKind::DebrisHit,
                20,
            ),
            // Exact .5 products round up: 0.02 x 25 = 0.5, 0.02 x 75 = 1.5.
            (
                ScoreEvent::DebrisHit { impulse: 25.0 },
                ScoreKind::DebrisHit,
                1,
            ),
            (
                ScoreEvent::DebrisHit { impulse: 75.0 },
                ScoreKind::DebrisHit,
                2,
            ),
            (ScoreEvent::Chain { links: 3 }, ScoreKind::Chain, 1500),
            (
                ScoreEvent::BuildingCollapsed {
                    mass_moved_fraction: 0.25,
                },
                ScoreKind::BuildingCollapsed,
                250,
            ),
            (ScoreEvent::KillByCollapse, ScoreKind::KillByCollapse, 1500),
            (
                ScoreEvent::AirborneDemolition,
                ScoreKind::AirborneDemolition,
                800,
            ),
            (ScoreEvent::DirectHit, ScoreKind::DirectHit, 5),
        ];
        for (ev, kind, points) in cases {
            assert_eq!(c.points(ev), Ok((kind, points)), "{ev:?}");
        }
    }

    #[test]
    fn invalid_payloads_are_rejected_and_not_recorded() {
        let c = cfg();
        let mut l = FightLedger::default();
        l.record(ScoreEvent::KillByCollapse, &c).unwrap();
        let before = l.clone();
        for ev in [
            ScoreEvent::DebrisHit { impulse: f32::NAN },
            ScoreEvent::DebrisHit { impulse: -1.0 },
            ScoreEvent::BuildingCollapsed {
                mass_moved_fraction: 1.5,
            },
            ScoreEvent::CollapseCombo {
                mass_on_monster_fraction: f32::NAN,
            },
            ScoreEvent::Chain { links: 0 },
        ] {
            assert!(l.record(ev, &c).is_err(), "{ev:?} accepted");
        }
        assert_eq!(l.totals, before.totals);
        assert_eq!(l.counts, before.counts);
        assert_eq!(l.moments, before.moments);
        assert_eq!(l.seq, before.seq);
    }

    #[test]
    fn top_moments_keep_the_largest_earliest_first() {
        let c = cfg();
        assert_eq!(
            c.results.top_moments, 3,
            "GATE BROKEN: shipped top_moments moved"
        );
        let collapse = |f| ScoreEvent::BuildingCollapsed {
            mass_moved_fraction: f,
        };
        // Points by seq: 5, 500, 1500, 500 (tie, later), 5, 1000.
        let events = [
            ScoreEvent::DirectHit,
            collapse(0.5),
            ScoreEvent::KillByCollapse,
            collapse(0.5),
            ScoreEvent::DirectHit,
            collapse(1.0),
        ];
        let mut l = FightLedger::default();
        for ev in events {
            l.record(ev, &c).unwrap();
        }
        let got: Vec<(u64, u32)> = l.moments().iter().map(|m| (m.points, m.seq)).collect();
        assert_eq!(got, vec![(1500, 2), (1000, 5), (500, 1)]);
        assert_eq!(l.count(ScoreKind::BuildingCollapsed), 3);
        assert_eq!(l.total(), 5 + 500 + 1500 + 500 + 5 + 1000);
        l.reset();
        assert_eq!(l.total(), 0);
        assert!(l.moments().is_empty());
    }

    #[test]
    fn zero_point_events_are_not_moments() {
        let c = cfg();
        let zero = ScoreEvent::BuildingCollapsed {
            mass_moved_fraction: 0.0,
        };
        assert_eq!(
            c.points(zero),
            Ok((ScoreKind::BuildingCollapsed, 0)),
            "GATE BROKEN: the zero event scores"
        );
        let mut l = FightLedger::default();
        l.record(zero, &c).unwrap();
        l.record(ScoreEvent::DirectHit, &c).unwrap();
        l.record(zero, &c).unwrap();
        let got: Vec<(u64, u32)> = l.moments().iter().map(|m| (m.points, m.seq)).collect();
        assert_eq!(got, vec![(5, 1)]);
        assert_eq!(
            l.count(ScoreKind::BuildingCollapsed),
            2,
            "the event still counts"
        );
        assert_eq!(l.settle(&c).moments, l.moments());
    }
}
