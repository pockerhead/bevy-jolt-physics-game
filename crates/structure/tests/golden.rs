//! Quantized (1 mm) structure golden for citygen seeds 1, 2, 42 with the shipped configs.

mod common;

use common::{SEEDS, shipped_config, shipped_params, structures_of};
use structure::{Structure, corpus_hash};

const BLESS: &str =
    "cargo test -p structure --release --test golden -- --ignored bless_print_golden --nocapture";

fn structures(seed: u64) -> Vec<Structure> {
    structures_of(seed, &shipped_params(), &shipped_config())
        .into_iter()
        .map(|e| e.structure)
        .collect()
}

/// `(seed, hash)` pairs from `golden_hashes.txt`; line-ending independent.
fn golden() -> Vec<(u64, u64)> {
    include_str!("golden_hashes.txt")
        .lines()
        .map(str::trim)
        .filter(|line| !line.is_empty() && !line.starts_with('#'))
        .map(|line| {
            let (seed, hash) = line
                .split_once(' ')
                .unwrap_or_else(|| panic!("GATE BROKEN: bad golden line {line:?}"));
            let hash = hash.trim().trim_start_matches("0x");
            (
                seed.parse()
                    .unwrap_or_else(|_| panic!("GATE BROKEN: bad seed in {line:?}")),
                u64::from_str_radix(hash, 16)
                    .unwrap_or_else(|_| panic!("GATE BROKEN: bad hash in {line:?}")),
            )
        })
        .collect()
}

#[test]
fn golden_hashes_match() {
    let golden = golden();
    assert_eq!(
        golden.iter().map(|g| g.0).collect::<Vec<_>>(),
        SEEDS.to_vec(),
        "GATE BROKEN: golden_hashes.txt must list exactly seeds {SEEDS:?} in order"
    );
    for (seed, expected) in golden {
        let actual = corpus_hash(seed, &structures(seed));
        assert_eq!(
            actual, expected,
            "seed {seed}: structure hash {actual:#018x}, golden {expected:#018x}; if the change is intended, bless: {BLESS}"
        );
    }
}

#[test]
fn different_seeds_differ() {
    // Same seed tag for all, so only geometry can differ.
    let hashes = SEEDS.map(|s| corpus_hash(0, &structures(s)));
    assert_ne!(hashes[0], hashes[1]);
    assert_ne!(hashes[1], hashes[2]);
    assert_ne!(hashes[0], hashes[2]);
}

#[test]
#[ignore]
fn bless_print_golden() {
    for seed in SEEDS {
        println!("{seed} {:#018x}", corpus_hash(seed, &structures(seed)));
    }
}
