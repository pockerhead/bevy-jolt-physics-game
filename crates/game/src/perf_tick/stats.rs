//! Percentile columns of the `PERF` lines.

use crate::perf::percentiles;

/// `p50/p95/max`, or `n/a`.
pub(super) fn triple(v: &[f32]) -> String {
    if v.is_empty() {
        return "n/a".into();
    }
    let s = percentiles(v);
    format!("{:.2}/{:.2}/{:.2}", s.p50, s.p95, s.max)
}

/// `p50/p95/p99/max`, or `n/a`.
pub(super) fn quad(v: &[f32]) -> String {
    if v.is_empty() {
        return "n/a".into();
    }
    let s = percentiles(v);
    format!("{:.2}/{:.2}/{:.2}/{:.2}", s.p50, s.p95, s.p99, s.max)
}
