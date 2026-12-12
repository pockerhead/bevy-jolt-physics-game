//! The generator crates stay free of Bevy: `cargo tree` of `citygen` and `structure` (normal,
//! build and dev edges) has no `bevy*` package, while the same probe on `game` finds `bevy v0.20.1`.

use std::path::Path;
use std::process::Command;

/// Package lines of `cargo tree -p <package>`, one `name vX.Y.Z` per line.
fn tree(package: &str) -> Vec<String> {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let out = Command::new(env!("CARGO"))
        .current_dir(&root)
        .args([
            "tree",
            "--locked",
            "--offline",
            "-p",
            package,
            "-e",
            "normal,build,dev",
            "--prefix",
            "none",
            "--format",
            "{p}",
        ])
        .output()
        .unwrap_or_else(|e| panic!("GATE BROKEN: cannot run cargo tree for {package}: {e}"));
    assert!(
        out.status.success(),
        "GATE BROKEN: cargo tree -p {package} failed ({}): {}",
        out.status,
        String::from_utf8_lossy(&out.stderr)
    );
    String::from_utf8(out.stdout)
        .expect("cargo tree output is UTF-8")
        .lines()
        .map(str::to_owned)
        .collect()
}

#[test]
fn generators_have_no_bevy() {
    let game = tree("game");
    assert!(
        game.iter().any(|l| l.starts_with("bevy v0.20.1")),
        "GATE BROKEN: the probe does not see bevy v0.20.1 in game's tree"
    );
    for package in ["citygen", "structure"] {
        let lines = tree(package);
        assert!(
            lines.iter().any(|l| l.starts_with(package)),
            "GATE BROKEN: cargo tree -p {package} did not list the package itself"
        );
        let bevy: Vec<_> = lines.iter().filter(|l| l.starts_with("bevy")).collect();
        assert!(bevy.is_empty(), "{package} depends on Bevy: {bevy:?}");
    }
}
