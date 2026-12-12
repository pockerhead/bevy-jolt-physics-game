mod common;

use common::{SEEDS, shipped_params};
use monster::{SpiderRig, generate_spider, rig_hash};

const BLESS: &str =
    "cargo test -p monster --test golden -- --ignored bless_print_golden --nocapture";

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
    let params = shipped_params();
    let golden = golden();
    assert_eq!(
        golden.iter().map(|g| g.0).collect::<Vec<_>>(),
        SEEDS.to_vec(),
        "GATE BROKEN: golden_hashes.txt must list seeds {SEEDS:?}"
    );
    for (seed, expected) in golden {
        let rig = generate_spider(seed, &params).unwrap_or_else(|e| panic!("seed {seed}: {e}"));
        let actual = rig_hash(&rig);
        assert_eq!(
            actual, expected,
            "seed {seed}: rig hash {actual:#018x}, golden {expected:#018x}; if the change is intended, bless: {BLESS}"
        );
    }
}

#[test]
fn same_seed_same_hash() {
    let params = shipped_params();
    let first = rig_hash(&generate_spider(7, &params).unwrap());
    let second = rig_hash(&generate_spider(7, &params).unwrap());
    assert_eq!(first, second);
}

/// Hash of everything except the `seed` field, so equal geometry from different seeds collides.
fn geometry_hash(rig: &SpiderRig) -> u64 {
    rig_hash(&SpiderRig {
        seed: 0,
        ..rig.clone()
    })
}

#[test]
fn different_seeds_differ() {
    let params = shipped_params();
    let hashes = SEEDS.map(|s| geometry_hash(&generate_spider(s, &params).unwrap()));
    for i in 0..hashes.len() {
        for j in i + 1..hashes.len() {
            assert_ne!(hashes[i], hashes[j], "seeds {} and {}", SEEDS[i], SEEDS[j]);
        }
    }
}

#[test]
#[ignore]
fn bless_print_golden() {
    let params = shipped_params();
    for seed in SEEDS {
        let rig = generate_spider(seed, &params).unwrap_or_else(|e| panic!("seed {seed}: {e}"));
        println!("{seed} {:#018x}", rig_hash(&rig));
    }
}
