//! Saved progress: a versioned RON file in the per-user data directory, written atomically
//! (temp file in the same directory, `sync_all`, rename over the target). A missing file is a fresh
//! game. A corrupt file or one written by a newer version is copied to a new
//! `<stem>.backup-<k>.ron` beside it (never overwriting an older backup) before the game continues
//! fresh; if that copy fails, the caller must not save this session.
//!
//! Durability: std's rename on Windows replaces the target (`MoveFileExW` with
//! `MOVEFILE_REPLACE_EXISTING`) but does not write through, and there is no directory sync on
//! Windows, so power-loss safety is best effort. A crash between write and rename leaves the old
//! file intact.

use super::shop::{HeroId, Progress};
use etcetera::BaseStrategy;
use serde::{Deserialize, Serialize};
use std::fs::{self, File, OpenOptions};
use std::io::{self, Write};
use std::path::{Path, PathBuf};

/// Save format version this build writes and reads.
pub const SAVE_VERSION: u32 = 1;
pub const SAVE_FILE: &str = "progress.ron";
pub const TEMP_SUFFIX: &str = ".tmp";
/// Directory under the platform data dir.
pub const APP_DIR: &str = "collapse";

#[derive(Serialize, Deserialize, Debug)]
#[serde(deny_unknown_fields)]
struct SaveFileV1 {
    version: u32,
    points: u64,
    unlocked_heroes: Vec<HeroId>,
    bosses_defeated: u32,
}

/// Reads only the version, ignoring every other field, so a newer format is recognised.
#[derive(Deserialize)]
struct VersionProbe {
    version: u32,
}

pub fn encode(progress: &Progress) -> String {
    let dto = SaveFileV1 {
        version: SAVE_VERSION,
        points: progress.points(),
        unlocked_heroes: progress.unlocked_heroes().to_vec(),
        bosses_defeated: progress.bosses_defeated(),
    };
    let body = ron::ser::to_string_pretty(&dto, ron::ser::PrettyConfig::default())
        .expect("a plain struct of integers and unit enums always serialises");
    format!("// collapse progress, written by the game\n{body}\n")
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum DecodeError {
    Corrupt(String),
    Future { found: u32 },
}

/// Decodes a save; a leading UTF-8 BOM (Notepad adds one) is ignored.
pub fn decode(text: &str) -> Result<Progress, DecodeError> {
    let text = text.strip_prefix('\u{FEFF}').unwrap_or(text);
    let probe: VersionProbe =
        ron::from_str(text).map_err(|e| DecodeError::Corrupt(e.to_string()))?;
    if probe.version > SAVE_VERSION {
        return Err(DecodeError::Future {
            found: probe.version,
        });
    }
    if probe.version != SAVE_VERSION {
        return Err(DecodeError::Corrupt(format!(
            "unknown version {}",
            probe.version
        )));
    }
    let dto: SaveFileV1 = ron::from_str(text).map_err(|e| DecodeError::Corrupt(e.to_string()))?;
    let n = dto.unlocked_heroes.len();
    if n == 0 || n > HeroId::ORDER.len() || dto.unlocked_heroes[..] != HeroId::ORDER[..n] {
        return Err(DecodeError::Corrupt(format!(
            "unlocked_heroes {:?} is not a non-empty prefix of {:?}",
            dto.unlocked_heroes,
            HeroId::ORDER
        )));
    }
    let unlocked = u8::try_from(n).expect("n <= 3");
    Progress::new(dto.points, unlocked, dto.bosses_defeated).map_err(DecodeError::Corrupt)
}

#[derive(Debug, PartialEq, Eq)]
pub enum LoadOutcome {
    /// No save file: a new game.
    Fresh,
    Loaded(Progress),
    /// The file was unreadable as a save; its bytes were copied to `backup` and the game starts fresh.
    Recovered {
        reason: String,
        backup: PathBuf,
    },
    /// The file could not be read or backed up; the game starts fresh and must not save.
    Unprotected {
        reason: String,
    },
}

/// Loads `path`, backing up a bad file beside it.
pub fn load_save(path: &Path) -> LoadOutcome {
    match path.parent() {
        Some(dir) => load_save_with(path, dir),
        None => LoadOutcome::Unprotected {
            reason: format!("{} has no parent directory", path.display()),
        },
    }
}

/// Loads `path`, backing up a bad file into `backup_dir`.
pub fn load_save_with(path: &Path, backup_dir: &Path) -> LoadOutcome {
    let bytes = match fs::read(path) {
        Ok(bytes) => bytes,
        Err(e) if e.kind() == io::ErrorKind::NotFound => return LoadOutcome::Fresh,
        Err(e) => {
            return LoadOutcome::Unprotected {
                reason: format!("cannot read {}: {e}", path.display()),
            };
        }
    };
    let decoded = match std::str::from_utf8(&bytes) {
        Ok(text) => decode(text),
        Err(e) => Err(DecodeError::Corrupt(format!("not UTF-8: {e}"))),
    };
    let reason = match decoded {
        Ok(progress) => return LoadOutcome::Loaded(progress),
        Err(DecodeError::Corrupt(e)) => format!("corrupt: {e}"),
        Err(DecodeError::Future { found }) => {
            format!("saved by a newer version (found {found}, this build reads {SAVE_VERSION})")
        }
    };
    let stem = path
        .file_stem()
        .map_or_else(|| "progress".into(), |s| s.to_string_lossy().into_owned());
    match backup_into(backup_dir, &stem, &bytes) {
        Ok(backup) => LoadOutcome::Recovered { reason, backup },
        Err(e) => LoadOutcome::Unprotected {
            reason: format!("{reason}; backup into {} failed: {e}", backup_dir.display()),
        },
    }
}

/// Writes `bytes` to the first free `<stem>.backup-<k>.ron` in `dir`; never overwrites. An
/// existing backup of any number (gaps included) that already holds exactly `bytes` is reused, so a
/// save that stays bad is copied once.
fn backup_into(dir: &Path, stem: &str, bytes: &[u8]) -> io::Result<PathBuf> {
    backup_into_with(dir, stem, bytes, |_| {})
}

/// `backup_into` with `before_open` run on each candidate name after its existence check and
/// before the open (the race seam for tests).
fn backup_into_with(
    dir: &Path,
    stem: &str,
    bytes: &[u8],
    mut before_open: impl FnMut(&Path),
) -> io::Result<PathBuf> {
    let prefix = format!("{stem}.backup-");
    let mut existing = Vec::new();
    for entry in fs::read_dir(dir)? {
        let entry = entry?;
        let number = entry.file_name().to_str().and_then(|n| {
            n.strip_prefix(&prefix)?
                .strip_suffix(".ron")?
                .parse::<u32>()
                .ok()
        });
        if let Some(k) = number {
            existing.push((k, entry.path()));
        }
    }
    // `read_dir` order is platform-defined; the lowest number wins.
    existing.sort_unstable();
    if let Some((_, path)) = existing
        .into_iter()
        .find(|(_, path)| fs::read(path).is_ok_and(|b| b == bytes))
    {
        return Ok(path);
    }
    for k in 1u32.. {
        let path = dir.join(format!("{stem}.backup-{k}.ron"));
        // Any entry takes the name: Windows answers `create_new` on a directory with
        // PermissionDenied. `create_new` still guards the race with another writer.
        if path.symlink_metadata().is_ok() {
            continue;
        }
        before_open(&path);
        let mut file = match OpenOptions::new().write(true).create_new(true).open(&path) {
            Ok(file) => file,
            Err(e) if e.kind() == io::ErrorKind::AlreadyExists => continue,
            Err(e) => return Err(e),
        };
        file.write_all(bytes)?;
        file.sync_all()?;
        return Ok(path);
    }
    Err(io::Error::other("no free backup name"))
}

/// Writes `text` to `target` through a temp file in the same directory and a rename.
/// `before_commit` runs after the temp file is complete and closed, before the rename; an error
/// from it aborts the write and leaves `target` untouched (the fault-injection seam for tests).
pub fn write_atomic_with(
    target: &Path,
    text: &str,
    before_commit: impl FnOnce(&Path) -> io::Result<()>,
) -> io::Result<()> {
    let name = target.file_name().ok_or_else(|| {
        io::Error::new(
            io::ErrorKind::InvalidInput,
            format!("{} has no file name", target.display()),
        )
    })?;
    let parent = target.parent().unwrap_or(Path::new(""));
    fs::create_dir_all(parent)?;
    let mut temp_name = name.to_os_string();
    temp_name.push(TEMP_SUFFIX);
    let temp = target.with_file_name(temp_name);
    {
        let mut file = File::create(&temp)?;
        file.write_all(text.as_bytes())?;
        file.sync_all()?;
    }
    before_commit(&temp)?;
    fs::rename(&temp, target)?;
    #[cfg(unix)]
    {
        let dir = if parent.as_os_str().is_empty() {
            Path::new(".")
        } else {
            parent
        };
        let _ = File::open(dir).and_then(|d| d.sync_all());
    }
    Ok(())
}

/// `<platform data dir>/collapse/progress.ron` (`%APPDATA%` on Windows, `~/Library/Application
/// Support` on macOS, `$XDG_DATA_HOME` elsewhere).
pub fn default_save_path() -> Result<PathBuf, String> {
    let strategy = etcetera::base_strategy::choose_native_strategy().map_err(|e| e.to_string())?;
    Ok(strategy.data_dir().join(APP_DIR).join(SAVE_FILE))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A fresh temp dir named after the test; removed by the test at the end.
    fn temp_dir(tag: &str) -> PathBuf {
        let dir =
            std::env::temp_dir().join(format!("collapse-save-test-{tag}-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn progress(points: u64, unlocked: u8, bosses: u32) -> Progress {
        Progress::new(points, unlocked, bosses).unwrap()
    }

    fn v1(heroes: &str) -> String {
        format!("(version: 1, points: 10, unlocked_heroes: {heroes}, bosses_defeated: 1)")
    }

    #[test]
    fn save_round_trip() {
        for p in [
            Progress::fresh(),
            progress(12_345, 2, 4),
            progress(u64::MAX, 3, u32::MAX),
        ] {
            let text = encode(&p);
            assert_eq!(decode(&text), Ok(p.clone()), "{text}");
            let first = text
                .lines()
                .map(str::trim)
                .find(|l| !l.is_empty() && !l.starts_with("//"))
                .and_then(|l| l.chars().next());
            assert_eq!(first, Some('('), "unnamed struct form expected: {text}");
        }
    }

    #[test]
    fn missing_file_is_fresh() {
        let dir = temp_dir("missing");
        assert_eq!(load_save(&dir.join(SAVE_FILE)), LoadOutcome::Fresh);
        fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn corrupt_file_is_backed_up_not_lost() {
        let dir = temp_dir("corrupt");
        let path = dir.join(SAVE_FILE);
        let garbage = b"(version: 1, points: oops \xff".to_vec();
        fs::write(&path, &garbage).unwrap();
        let first = dir.join("progress.backup-1.ron");
        match load_save(&path) {
            LoadOutcome::Recovered { reason, backup } => {
                assert!(reason.starts_with("corrupt"), "{reason}");
                assert_eq!(backup, first);
            }
            other => panic!("expected Recovered, got {other:?}"),
        }
        assert_eq!(fs::read(&first).unwrap(), garbage);
        assert_eq!(fs::read(&path).unwrap(), garbage, "original must stay");

        fs::write(&first, b"sentinel").unwrap();
        let second = dir.join("progress.backup-2.ron");
        match load_save(&path) {
            LoadOutcome::Recovered { backup, .. } => assert_eq!(backup, second),
            other => panic!("expected Recovered, got {other:?}"),
        }
        assert_eq!(fs::read(&first).unwrap(), b"sentinel", "backup overwritten");
        assert_eq!(fs::read(&second).unwrap(), garbage);

        // The same bad file on the next launch reuses its identical backup.
        match load_save(&path) {
            LoadOutcome::Recovered { backup, .. } => assert_eq!(backup, second),
            other => panic!("expected Recovered, got {other:?}"),
        }
        assert!(
            !dir.join("progress.backup-3.ron").exists(),
            "duplicate backup"
        );
        fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn bom_prefixed_save_loads() {
        let dir = temp_dir("bom");
        let path = dir.join(SAVE_FILE);
        let stored = progress(4321, 2, 5);
        let mut bytes = "\u{FEFF}".as_bytes().to_vec();
        bytes.extend_from_slice(encode(&stored).as_bytes());
        assert_eq!(bytes[..3], [0xEF, 0xBB, 0xBF], "GATE BROKEN: no UTF-8 BOM");
        fs::write(&path, &bytes).unwrap();
        assert_eq!(load_save(&path), LoadOutcome::Loaded(stored));
        assert_eq!(fs::read_dir(&dir).unwrap().count(), 1, "a backup was made");
        fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn duplicate_backup_after_a_numbering_gap_is_reused() {
        let dir = temp_dir("gap");
        let path = dir.join(SAVE_FILE);
        let garbage = b"garbage".to_vec();
        fs::write(&path, &garbage).unwrap();
        // backup-1 was deleted by the player; backup-2 holds other bytes, backup-3 these.
        fs::write(dir.join("progress.backup-2.ron"), b"older").unwrap();
        let duplicate = dir.join("progress.backup-3.ron");
        fs::write(&duplicate, &garbage).unwrap();
        match load_save(&path) {
            LoadOutcome::Recovered { backup, .. } => assert_eq!(backup, duplicate),
            other => panic!("expected Recovered, got {other:?}"),
        }
        assert!(
            !dir.join("progress.backup-1.ron").exists(),
            "duplicate backup written into the gap"
        );
        assert_eq!(fs::read_dir(&dir).unwrap().count(), 3);

        // New bytes get a new file in the gap; the other backups stay as they were.
        let other = b"other garbage".to_vec();
        fs::write(&path, &other).unwrap();
        let first = dir.join("progress.backup-1.ron");
        match load_save(&path) {
            LoadOutcome::Recovered { backup, .. } => assert_eq!(backup, first),
            other => panic!("expected Recovered, got {other:?}"),
        }
        assert_eq!(fs::read(&first).unwrap(), other);
        assert_eq!(fs::read(&duplicate).unwrap(), garbage);
        assert_eq!(
            fs::read(dir.join("progress.backup-2.ron")).unwrap(),
            b"older"
        );
        fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn lowest_numbered_identical_backup_is_reused() {
        let dir = temp_dir("tie");
        let path = dir.join(SAVE_FILE);
        let garbage = b"garbage".to_vec();
        fs::write(&path, &garbage).unwrap();
        // "10" sorts before "9" as text, so name order and number order disagree.
        let tenth = dir.join("progress.backup-10.ron");
        let ninth = dir.join("progress.backup-9.ron");
        fs::write(&tenth, &garbage).unwrap();
        fs::write(&ninth, &garbage).unwrap();
        match load_save(&path) {
            LoadOutcome::Recovered { backup, .. } => assert_eq!(backup, ninth),
            other => panic!("expected Recovered, got {other:?}"),
        }
        assert_eq!(fs::read_dir(&dir).unwrap().count(), 3, "a backup was made");
        fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn directory_with_a_backup_name_is_skipped() {
        let dir = temp_dir("dir-k1");
        let path = dir.join(SAVE_FILE);
        fs::write(&path, b"broken").unwrap();
        // Windows answers `create_new` on a directory with PermissionDenied, not AlreadyExists.
        let blocker = dir.join("progress.backup-1.ron");
        fs::create_dir_all(&blocker).unwrap();
        match load_save(&path) {
            LoadOutcome::Recovered { backup, .. } => {
                assert_eq!(backup, dir.join("progress.backup-2.ron"));
            }
            other => panic!("expected Recovered at backup-2, got {other:?}"),
        }
        assert!(blocker.is_dir(), "the directory was touched");
        assert_eq!(
            fs::read(dir.join("progress.backup-2.ron")).unwrap(),
            b"broken"
        );
        fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn backup_name_taken_after_the_check_is_not_overwritten() {
        let dir = temp_dir("race");
        let first = dir.join("progress.backup-1.ron");
        let mut candidates = Vec::new();
        let backup = backup_into_with(&dir, "progress", b"broken", |path| {
            candidates.push(path.to_path_buf());
            if path == first {
                fs::write(path, b"racer").unwrap();
            }
        })
        .unwrap();
        assert_eq!(
            candidates.first(),
            Some(&first),
            "GATE BROKEN: the seam never saw backup-1"
        );
        assert_eq!(fs::read(&first).unwrap(), b"racer", "backup overwritten");
        assert_eq!(backup, dir.join("progress.backup-2.ron"));
        assert_eq!(fs::read(&backup).unwrap(), b"broken");
        fs::remove_dir_all(&dir).ok();
    }

    /// A directory that takes the name after the check makes `create_new` fail with
    /// PermissionDenied on Windows; that error is returned, not skipped over.
    #[cfg(windows)]
    #[test]
    fn open_error_other_than_already_exists_is_returned() {
        let dir = temp_dir("open-error");
        let first = dir.join("progress.backup-1.ron");
        let mut candidates = Vec::new();
        let result = backup_into_with(&dir, "progress", b"broken", |path| {
            candidates.push(path.to_path_buf());
            if path == first {
                fs::create_dir(path).unwrap();
            }
        });
        assert_eq!(
            candidates.first(),
            Some(&first),
            "GATE BROKEN: the seam never saw backup-1"
        );
        let err = result.expect_err("an open error was skipped over");
        assert_eq!(candidates.len(), 1, "the loop went past the failed open");
        assert_eq!(err.kind(), io::ErrorKind::PermissionDenied);
        assert!(first.is_dir(), "the directory was touched");
        assert!(!dir.join("progress.backup-2.ron").exists());
        fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn future_version_is_backed_up() {
        let dir = temp_dir("future");
        let path = dir.join(SAVE_FILE);
        let text = "(version: 2, points: 10, unlocked_heroes: [Brawler], bosses_defeated: 1, \
                    cosmetics: [\"cape\"])";
        fs::write(&path, text).unwrap();
        match load_save(&path) {
            LoadOutcome::Recovered { reason, backup } => {
                assert!(reason.contains("found 2"), "{reason}");
                assert_eq!(fs::read_to_string(&backup).unwrap(), text);
            }
            other => panic!("expected Recovered, got {other:?}"),
        }
        assert_eq!(fs::read_to_string(&path).unwrap(), text);
        fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn version_zero_and_bad_hero_lists_are_corrupt() {
        assert_eq!(decode(&v1("[Brawler]")), Ok(progress(10, 1, 1)));
        assert_eq!(
            decode(&v1("[Brawler, Technician, Flyer]")),
            Ok(progress(10, 3, 1))
        );
        let version_zero =
            "(version: 0, points: 10, unlocked_heroes: [Brawler], bosses_defeated: 1)".to_string();
        let unknown_key =
            "(version: 1, points: 10, unlocked_heroes: [Brawler], bosses_defeated: 1, extra: 3)"
                .to_string();
        for text in [
            version_zero,
            v1("[]"),
            v1("[Technician]"),
            v1("[Brawler, Flyer]"),
            v1("[Brawler, Technician, Flyer, Flyer]"),
            unknown_key,
            "not ron at all".to_string(),
        ] {
            assert!(
                matches!(decode(&text), Err(DecodeError::Corrupt(_))),
                "{text}: {:?}",
                decode(&text)
            );
        }
    }

    #[test]
    fn crash_before_rename_keeps_old_file() {
        let dir = temp_dir("crash");
        let target = dir.join(SAVE_FILE);
        let old = encode(&progress(100, 1, 1));
        let new = encode(&progress(900, 2, 2));
        write_atomic_with(&target, &old, |_| Ok(())).unwrap();

        let result = write_atomic_with(&target, &new, |temp| {
            assert_eq!(
                fs::read_to_string(temp).unwrap(),
                new,
                "temp must hold the new bytes"
            );
            assert_eq!(
                fs::read_to_string(&target).unwrap(),
                old,
                "target written too early"
            );
            Err(io::Error::other("simulated crash"))
        });
        assert!(result.is_err());
        assert_eq!(fs::read_to_string(&target).unwrap(), old);
        assert_eq!(load_save(&target), LoadOutcome::Loaded(progress(100, 1, 1)));

        // The leftover temp is ignored and overwritten; rename replaces the existing target.
        assert!(dir.join(format!("{SAVE_FILE}{TEMP_SUFFIX}")).exists());
        write_atomic_with(&target, &new, |_| Ok(())).unwrap();
        assert_eq!(load_save(&target), LoadOutcome::Loaded(progress(900, 2, 2)));
        assert!(!dir.join(format!("{SAVE_FILE}{TEMP_SUFFIX}")).exists());
        fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn unbackable_corrupt_file_disables_saving() {
        let dir = temp_dir("unbackable");
        let path = dir.join(SAVE_FILE);
        fs::write(&path, "garbage").unwrap();
        let missing = dir.join("no-such-dir");
        match load_save_with(&path, &missing) {
            LoadOutcome::Unprotected { reason } => assert!(reason.contains("corrupt"), "{reason}"),
            other => panic!("expected Unprotected, got {other:?}"),
        }
        assert_eq!(fs::read_to_string(&path).unwrap(), "garbage");
        assert!(!missing.exists());
        fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn default_save_path_ends_in_the_app_dir() {
        let path = default_save_path().unwrap();
        assert!(
            path.ends_with(Path::new(APP_DIR).join(SAVE_FILE)),
            "{}",
            path.display()
        );
        assert!(path.is_absolute(), "{}", path.display());
    }
}
