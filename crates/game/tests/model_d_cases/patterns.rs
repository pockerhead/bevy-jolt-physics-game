// Pattern-library pieces (S6b, `model_d_gates::patterns`): `include!`d by `model_d.rs` (items only,
// the root's imports).

/// A t10x2x2 demolished at a level-5 column breaks its blocks into placed library cells that tile
/// each block (masses, inside the box, sampled points in exactly one cell) and whose native bodies
/// are those cells under the piece's scale (rays at every face centre enter at the face plane).
#[test]
fn pattern_pieces() {
    let r = patterns::pattern_scene();
    println!(
        "GATE pattern_pieces blocks={} cut={} whole={} pieces={} samples={} faces={} slivers={} hull_err_m={:.5} native_after={:?}",
        r.blocks,
        r.cell_blocks,
        r.whole_blocks,
        r.record.len(),
        r.checked.0,
        r.checked.1,
        r.slivers,
        r.hull_err,
        r.native_after
    );
    assert!(r.laws.is_empty(), "{}", r.laws.join("\n"));
}

/// PICK_LAW: two runs of the scene place the same cells at the same poses.
#[test]
fn pattern_pieces_determinism() {
    let a = patterns::pattern_scene().record;
    let b = patterns::pattern_scene().record;
    let first = a.iter().zip(&b).position(|(x, y)| x != y);
    println!(
        "GATE pattern_pieces_determinism pieces={} equal={}",
        a.len(),
        a == b
    );
    assert!(
        a == b,
        "{}: {} vs {} pieces, first difference {:?}",
        patterns::PICK_LAW,
        a.len(),
        b.len(),
        first.map(|i| (&a[i], &b[i]))
    );
}
