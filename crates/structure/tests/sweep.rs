//! Cheap laws over every building of citygen seeds 0..32 (the golden seeds are in `laws.rs`).

mod common;

use common::{
    SEEDS, assert_ground_load_conserved, cut_ground_columns, shipped_config, shipped_params,
    structures_of,
};
use std::time::Instant;

#[test]
fn sweep_seeds_hold_the_cheap_laws() {
    let (params, cfg) = (shipped_params(), shipped_config());
    let start = Instant::now();
    let mut buildings = 0usize;
    for seed in (0..32u64).filter(|s| !SEEDS.contains(s)) {
        let entries = structures_of(seed, &params, &cfg);
        assert!(
            !entries.is_empty(),
            "GATE BROKEN: seed {seed} has no buildings"
        );
        for e in &entries {
            let tag = format!("seed {} building {}", e.seed, e.index);
            let s = &e.structure;
            let intact = s.islands(&s.intact_state());
            assert!(
                intact.islands.len() == 1 && intact.islands[0].grounded,
                "{tag}: intact building is not one grounded island"
            );
            assert_ground_load_conserved(s, &tag);
            let cut = s.islands(&cut_ground_columns(s));
            assert!(
                cut.islands.iter().all(|i| !i.grounded),
                "{tag}: grounded island after the level-0 cut"
            );
        }
        buildings += entries.len();
    }
    eprintln!("sweep: {buildings} buildings in {:?}", start.elapsed());
}
