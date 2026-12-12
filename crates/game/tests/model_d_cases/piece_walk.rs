// Piece walk gates (`fragments::apply_piece_lifetime`, "Visits"; `model_d_gates::walk`):
// `include!`d by `model_d.rs` (items only, the root's imports). The capped stump scene runs with
// the audit in `rubble_support_capped`, the hero's dig in `hero_digs_out_of_a_collapse`.

/// The four-tower burst (`cues::burst_run`, 1 worker) with the walk audit: at every building tick
/// the walk's killed, merged and slow pieces and every rest record equal those of the full walk,
/// and it skips settled pieces; with the support audit (`stress::piece_support`): cached support
/// rays are used, and each equals a fresh cast.
#[test]
fn piece_walk_burst() {
    let ((_, audit), rays) =
        with_support_audit(|| with_piece_audit(|| cues::burst_run(1, false)));
    println!("GATE piece_walk_burst {audit:?} support_rays {rays:?}");
    let mut laws = walk_audit_laws("four-tower burst", &audit);
    laws.extend(support_audit_laws("four-tower burst", &rays));
    assert!(laws.is_empty(), "{}", laws.join("\n"));
}

/// The constructed member (`walk::zone_member`): a piece asleep in a live zone that moves away
/// before its rest, then woken slowly; the zone back on settled pieces; a woken piece that loses
/// its body. The audit holds with each case seen: a sleeper in the zone (`asleep_in_zone`),
/// settled pieces the zone holds from the candidates (`dormant_held`), visits without a body
/// (`bodiless`). Sabotages (recorded red): drop `unsettled`; settle a piece without a body; skip
/// the zone test of the settled candidates; settle a sleeper inside a zone.
#[test]
fn piece_walk_zone_member() {
    let m = walk::zone_member();
    println!("GATE piece_walk_zone_member {m:?}");
    let a = &m.audit;
    assert!(
        m.sleeper.is_some() && a.asleep_in_zone > 0,
        "GATE broken: no piece fell asleep in the zone"
    );
    assert!(
        a.dormant_held > 0,
        "GATE broken: the zone held no settled piece"
    );
    assert!(
        m.bodiless.is_some() && a.bodiless > 0,
        "GATE broken: no piece was visited without a body"
    );
    let laws = walk_audit_laws("zone member", a);
    assert!(laws.is_empty(), "{}", laws.join("\n"));
}
