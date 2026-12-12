//! Per-bond limits from the calibration rule.
//!
//! - [`CalibrationRule::PerKind`]: every bond takes its kind's entry of the `limits` table, which
//!   the calibration probe sets to `margin × max σ_rest(kind, mode)` over seeds 1, 2 and 42.
//! - [`CalibrationRule::PerBond`]: `elastic_i = max(table elastic, elastic_margin × σ_rest_i)`,
//!   `fatal_i = max(table fatal, fatal_margin × σ_rest_i)` per mode, `σ_rest_i` from the
//!   building's own intact solve; the table holds the material floors.
//!
//! Limits are bound to the solver variant and the precompute tolerance they were calibrated with.

use crate::AngLin6;
use crate::config::{Calibration, CalibrationRule, LimitTable};
use crate::graph::StressGraph;
use crate::stress::{BondLimits, ModeLimits, stress_of};

/// One limit set per bond of `graph` (ascending id). `rest` holds the intact solve's value per
/// graph bond (used by [`CalibrationRule::PerBond`] only).
pub fn resolve_limits(
    graph: &StressGraph,
    rest: &[AngLin6],
    table: &LimitTable,
    calibration: &Calibration,
) -> Vec<BondLimits> {
    match calibration.rule {
        CalibrationRule::PerKind => graph.bonds().iter().map(|b| *table.get(b.kind)).collect(),
        CalibrationRule::PerBond => {
            assert_eq!(rest.len(), graph.bonds().len(), "one rest value per bond");
            graph
                .bonds()
                .iter()
                .zip(rest)
                .map(|(bond, value)| {
                    let floor = table.get(bond.kind);
                    let s = stress_of(bond, value);
                    let mode = |floor: ModeLimits, sigma: f64| ModeLimits {
                        elastic: floor.elastic.max(calibration.elastic_margin * sigma),
                        fatal: floor.fatal.max(calibration.fatal_margin * sigma),
                    };
                    BondLimits {
                        compression: mode(floor.compression, s.compression),
                        tension: mode(floor.tension, s.tension),
                        shear: mode(floor.shear, s.shear),
                    }
                })
                .collect()
        }
    }
}
