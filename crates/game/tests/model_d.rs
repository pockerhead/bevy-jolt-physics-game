//! Model D gates (TASK-029 S3a), headless, through the real `build_app` with model D, the city
//! compounds off and standalone towers (`common::model_d`):
//! - G-VIS, G-MASS, G-LAT, G-HOLD (`demolition_scene`): t30x2x2 demolished at level 10 (the hit
//!   covers the footprint, the floors above leave as an island); after every update each block has
//!   exactly one representation (visual mask, island block, rubble block, fragment pieces, killed),
//!   the block masses found through entities equal the structure's, the fragment blocks are hidden
//!   with their pieces present in the update of their decision and the island blocks in the update
//!   of their commit, and the island has no `GravityScale` and moves down one update after its
//!   commit.
//! - End laws (`check_end`: G-DETACH, G-WELD, G-STEPS, G-DUE, no other plugin failure): every test
//!   of this binary except the orphan scenes and `lanes_released_on_root_despawn` (their root is
//!   despawned), the determinism records (`island_determinism*`, `pattern_pieces_determinism`),
//!   `precompute_pool_equals_inline`, `piece_kill`, `impact_normalisation`, `hinge_frame_joint` and
//!   `pattern_pieces` (G-WELD and G-STEPS only).
//! - G-DETACH (end laws; `forced_failure_scene` forces one): every separated part ends in exactly
//!   one commit or revert, the failures logged equal the plugin's `DetachFailed`; a failed island's
//!   blocks are static and visible again.
//! - G-WELD, G-STEPS (end laws): no destruction weld or fixed joint; no incomplete step.
//! - G-DUE (end laws, `check_gravity_due`): every gravity slice is taken at its due step, at
//!   least `slice_ticks` after its start, and every slice counted is recorded (hand sabotage:
//!   `Gravity::join` taking a finished task before its due step is red in `demolition_scene` and
//!   `hinge_azimuth`, green in `epoch_undermine*` and `intact_corpus`; it depends on thread timing).
//! - G-LANES (`lanes_released_on_root_despawn`): the root despawned alone with its gravity slice in
//!   flight gives the slice's lane time back (sabotage: the despawn hook without `release` is red).
//! - G-ORPHAN (`orphan_scene`): despawning the root with detaches in flight, and after the fragment
//!   commit, leaves no model D entity and only the bodies there were before the tower.
//! - G-INTACT (`intact_corpus`): t10x2x2, t30x2x2, seed-42 541 and 759 touched and run 20 s:
//!   epoch 1 decided, no bond broken, nothing separated.
//! - G-EPOCH (`epoch_undermine`, `epoch_decides_only_converged`): every gravity break of an
//!   undermined tower is over fatal in an `f64` reference solve of its epoch's graph (within the
//!   runtime bound); with a heavy dead load removed, no bond breaks while the iterates still carry
//!   it.
//! - G-PRE (`precompute_pool_equals_inline`): the pool precompute of 759 and the inline one are
//!   bit-equal.
//!
//!
//! Impacts and fragment pieces (S3b/S3c, `model_d_gates::hits`, `model_d_gates::pieces`), the
//! shipped thrown box:
//! - G-COL0 (`impact_column0`): on a t30x2x2 level-0 column the anchored solve of the contact tick
//!   puts at least half the applied force on the ground bonds.
//! - G-IMPACT-BASE (`impact_spares_base`): at a level-20 column no bond of levels 0-2 or the ground
//!   breaks in the contact tick; at a level-2 column every solve is a free body without ground load.
//! - G-FIRST (`impact_both_sides`): the building as body 1 and the box as body 1 both break and
//!   fragment in the contact tick.
//! - G-LAT for impacts, G-VIS, G-MASS, piece native timing (`impact_watch`): seed-42 759 hit at a
//!   level-10 panel; the first fragment decision is in the step of the first contact, pieces are
//!   native only after their block's commit and all of them one update after it.
//! - Piece kill plane (`piece_kill`): two-way witness.
//! - G-NORM (`impact_normalisation`): a tall and a wide demolished top land flat; the normalised
//!   impulse of the landing window is within 25% of the momentum the island lost.
//!
//! Islands (`model_d_gates::islands`): t10x2x2 with every level-0 column demolished, rest merge
//! off; the floors above fall the ground floor's height (3.25 m) onto the ground as one island.
//! - `island_landing`: the landing breaks island bonds and the island ends as more than one body.
//! - `island_box`: the shipped box at the resting island breaks island bonds, all within
//!   `island_break_radius` + the ball diameter of the aimed point.
//! - `island_hit`: a 3 m `DamageHit` on the resting island takes every island block of its sphere
//!   (and the small parts it cuts off, as whole blocks); they leave the island.
//! - `island_orphan`: the root despawned with an island split in flight leaves no model D entity.
//! - The watch laws (G-VIS, G-MASS, G-LAT, pieces native after their commit) and G-DETACH hold in
//!   every island scene.
//! - `island_determinism`: the drop scene's record (log without entity ids, island and piece pose
//!   bits) is equal for 1 and 3 Jolt workers; sabotage: the island moved 1 mm changes it. This
//!   determinism scene and the cue gates' drop scene use t11x2x2 (`islands::DROP_RUN_FLOORS`).
//!
//! Debris budget (S6, `model_d_gates::budget`): `debris_budget`, three t10x1x1 towers lose their
//! ground floors at once under caps of 10 pieces and 1 island, rest merge off: nothing hangs and
//! nothing waits at the end, each wait is logged once, the watch and end laws hold.
//!
//! Punch-through (`model_d_gates::punch`): the shipped ball at a level-10 sill panel of seed-42
//! 759 breaks it and its centre goes more than a radius past the face plane (`punch_through`;
//! sabotage: an absorption that eats any speed leaves no residual and the law goes red); a 1 m/s
//! ball breaks nothing and stays out (`punch_slow_ball_rebounds`); the ball path is equal for 1 and
//! 3 Jolt workers (`punch_determinism`); the watch and end laws hold.
//!
//! Whole-body loads (S5a, `model_d_gates::whole`): t10x2x2 severed at its ground floor, the part
//! lifted 30 m and dropped flat.
//! - `whole_body_high_drop`: it ends as at least 3 bodies; the watch and end laws hold.
//! - `whole_body_determinism`: its record is equal for 1 and 3 Jolt workers, with whole-body breaks
//!   in it (sabotage: lifted 1 mm higher, the record changes).
//! - `whole_body_probe` (`#[ignore]`): the chimney scene (t30x1x1 part toppling about its base
//!   edge) and the drops over `limit_scale` values.
//!
//! Hinges (S5b, `model_d_gates::hinge`):
//! - `hinge_azimuth`: t30x2x2 undermined on its +x and -x column row, seed-42 759 and 756 on half
//!   of their base, with the shipped lifetime: the upper half falls towards the undermined side
//!   (travel and azimuth) and as far as with the rest merge off (`MERGE_LAW`); the watch and end
//!   laws hold (sabotage: the merge held only while hinged is red on 756 -x, not held at all red on
//!   t30x2x2 +x).
//! - `hinge_determinism`: the aimed collapse of t30x2x2 has the same record for 1 and 6 Jolt workers
//!   (sabotage: the undermine one step later changes it).
//! - `hinge_probe` (`#[ignore]`): the aimed collapse over members and sides, with the target share;
//!   `hinged_chimney_probe` (`#[ignore]`): where a t30x1x1 turning on its hinge breaks first.
//!
//! Domino (S5c, `model_d_gates::domino`):
//! - `domino_topples_neighbour`: seed-42 821 undermined on half its base towards local +z overturns
//!   on its hinge into 820 (S5c-S5d gated 759 into 758, S5e 691 into 690); 820 loses at least
//!   `MIN_LOST_BELOW` static blocks a floor or more under the lowest point of 821's first contact
//!   (sabotage: no resting weight goes red); the watch laws (A; visual conservation and mass on B
//!   too) and the end laws hold.
//! - `domino_probe`, `domino_pairs_probe` (`#[ignore]`): the seed-42 pairs within reach.
//!
//! Fold (S5d-S5e, `model_d_gates::fold`): a falling part ends as at least two island bodies with
//! 15% or more of its blocks each, not one and not dust (`fold::FOLD_LAW`):
//! - in `domino_topples_neighbour`: 821's falling part after it struck 820 (sabotages: no section
//!   cut, the section cut in every tick of a stop, the contact capacity off);
//! - `fold_tilted_drop`: t20x2x2 (t20x1x1 until S6b) severed at its ground floor, turned 80 degrees
//!   and dropped 30 m (`fold::tilted_drop_scene`), with at most 20% of it outside its large parts
//!   (`fold::DUST_LAW`); sabotages on t20x1x1 (S5e): no section cut left one part of 15% and dust,
//!   the later ticks of a stop unscaled left 29%;
//! - `fold_probe` (`#[ignore]`): the tilted drop over members.
//!
//! Hinge frame (S5e): `hinge_frame_joint`, the hinge plan whose `f32` frame the plugin refused in
//! the S5d domino 623 into 622, built through `hinge::world_frame` in 622's frame, makes a joint
//! the plugin accepts and the body swings on it (sabotage: the S5d frame goes red with
//! `JointCreationFailed`).
//!
//! Whole-body solves on the task pool (S5d): in `whole_body_high_drop` and
//! `domino_topples_neighbour` every solve lands at its fixed due step (`whole::DUE_LAW`; sabotage:
//! taking a solve when its task is ready, or one tick after its start, goes red).
//!
//! Collapse cues (TASK-031, `model_d_gates::cues`, `model_d_cases/cues.rs`):
//! - `cue_determinism`: the drop scene's cues and the punch scene's (steps from the throw) are
//!   equal by bits for 1 and 3 Jolt workers; the 1-worker streams hold all six kinds. Four
//!   t30x2x2 demolished at level 10 in one update (960 steps from the hit) give equal cues for 1
//!   worker and for 4 workers with the entity free list scrambled before the hit; their island bodies'
//!   entity order differs between the two runs (checked; sabotage: the island key from the island
//!   body's `Entity` is red). `cue_determinism_sees_a_moved_island`: the island moved 1 mm changes
//!   the drop stream.
//! - `cue_breaks` (drop scene): per step the Break magnitudes plus the dropped and skipped facts
//!   equal the bonds broken; every Break cue lies within its extent of its key bond's anchor
//!   (sabotages: IslandBody breaks skipped, the position at block `a`'s centre).
//! - `cue_parts` (drop scene): one Separation or Split cue per separated part with the part's
//!   mass, at the mean of its cut anchors computed test-side from the recorded homes (sabotages:
//!   the part's box centre, the cut without the attachment rule).
//! - `cue_fragments`: per step the Fragment magnitudes plus the dropped mass equal the fragment
//!   blocks' mass, and each Fragment cue lies in its key block's merge cell grown by the half
//!   extents of the blocks centred there, in its holder's frame (drop scene, compound and island
//!   cues; sabotage: the pieces 5 m up); the punch scene's fast Fragment cues point along the throw
//!   (sabotage: the outward direction).
//! - `cue_landing` (G-NORM's t7x2x2 landing): the Landing magnitudes equal the island's
//!   normalised `ImpactScaled` impulse and lie within 25% of the measured momentum, on the stump's
//!   top (sabotages: no mirror rule, every load an Impact, the position at the island's origin).
//! - `cue_impact` (punch scene): an Impact cue at the ball pointing back against the throw
//!   (sabotage: the direction not flipped).
//! - `cue_materials` (t30x2x2 level 10, facade on): Fragment and Break cues carry their key block's
//!   material and per step and material the Fragment mass is conserved, glass included (sabotage:
//!   the material out of the merge key).
//! - `gameplay_digest` (`#[ignore]`): a hash of the drop record and the punch path, equal before
//!   and after a change that must not touch gameplay.
//!
//! The unit laws (`destruction::cues::merge`): the rules' counts, any fact order gives the same
//! bits (sabotage: no sort), the cut and mirror rules.
//!
//! Pile sleep (TASK-045, `model_d_cases/piles.rs`, `model_d_gates::piles`): a pile at rest is put
//! to sleep once and stays asleep until a documented wake (`pile_sleep_held_pile`,
//! `pile_sleep_wakes_and_rearms`, `pile_sleep_activation_order`); a pile with a moving member, a
//! foreign partner or a member in a live zone is not (`pile_sleep_moving_member`,
//! `pile_sleep_foreign_and_zone`); a lone member is a pile (`pile_sleep_singleton`); no rest merge
//! takes a member of a slept pile or a request in flight (`pile_sleep_no_piecewise_merge`,
//! `pile_sleep_hold_in_flight`); the record is equal over workers, update chunks and entity
//! order (`pile_sleep_determinism`); `gameplay_digest_pile_sleep_off` equals the digest before
//! pile sleep.
//!
//! Whole-pile merge (TASK-045, `model_d_cases/pile_merge.rs`, `model_d_gates::pile_merge`): a
//! slept pile goes into rubble whole in one tick, members of two buildings each into its own
//! rubble, and every merge of the debris scene leaves no member live and logs every member
//! (`pile_merge_whole`); a pile with an unsupported member stays a sleeping dynamic pile
//! (`pile_merge_kept`); a pile in a live zone waits and merges whole once the zone leaves
//! (`pile_merge_zone`); the record with its merges is equal over workers, update chunks and entity
//! order (`pile_merge_determinism`); the lib law `pile_merge_fit_precheck_unit` covers the fit
//! pre-check. `gameplay_digest_pile_sleep_hold` prints the digest with `Hold`.
//!
//! Quiet buildings (TASK-047, `model_d_cases/quiet.rs`, `model_d_gates::quiet`): a building
//! whose tick leaves its state unchanged skips its per-building work between its judgement ticks
//! (`destruction::stress::quiet`). Under the test-only `QuietAudit` every building tick the skip
//! would skip runs in full and is compared (`quiet_audit`, a pile-merged one in
//! `quiet_audit_pile_merge`); the settled quiet tower is skipped on every tick but its judgement
//! ticks (`quiet_skips`); a hit, a ball on its island, a ball on its stump and a nudged island wake
//! it with the same log and cues as with `idle_skip` off (`quiet_wake_*`, the nudge also under the
//! audit); a building demolished whole retires and stays retired through hits on its footprint,
//! a standing stump never retires (`quiet_retired`); the record is equal for 1 and 3 Jolt workers
//! (`quiet_determinism`); a quiet building the budget evicts from has the same outcome and passes
//! the audit (`quiet_evicted`), and its island inside a live zone is not evicted
//! (`quiet_evicted_zone`); its islands offered by its cached candidates while it skips are evicted
//! as with the skip off (`quiet_evicted_cached`). The lib laws `quiet_needs_every_condition`, `retired_needs_nothing_left`
//! and `wake_needs_one_input` cover the rules. `gameplay_digest_quiet_skipped` prints the
//! building ticks skipped in each digest scene.
//!
//! Run: `cargo test -p game --release --test model_d -- --nocapture`, extract `grep -o "GATE .*"`.

mod common;
mod model_d_gates;

use common::model_d::*;
use model_d_gates::*;

#[test]
fn demolition_scene() {
    let mut scene = tower_scene(d_setup(), 30, (2, 2));
    demolish_level(&mut scene, 10);
    let w = watch(&mut scene, SCENE_STEPS, |_| {});
    let mut laws = w.laws.clone();
    // A part separated in the last ticks commits after them: the end laws wait until nothing is in
    // flight (with pattern-library pieces a 39-block fragment op was still in flight at the end).
    let root = scene.root;
    let settle = watch_until(&mut scene, 16, |_| {}, |app| !in_flight(app, root));
    laws.extend(settle.laws);
    laws.extend(check_end(&mut scene.app, 0));
    println!(
        "GATE demolition fragment_decisions={} island_commits={} islands_falling={} stats={:?}",
        w.fragment_decisions,
        w.island_commits,
        w.islands_falling,
        stats(&scene.app)
    );
    assert!(
        w.fragment_decisions >= 1 && w.island_commits >= 1 && w.islands_falling >= 1,
        "GATE broken: the demolition made no fragments or no island: {w:?}"
    );
    assert!(laws.is_empty(), "{}", laws.join("\n"));
}

#[test]
fn forced_failure_scene() {
    let (laws, _) = model_d_gates::forced_failure_scene();
    assert!(laws.is_empty(), "{}", laws.join("\n"));
}

#[test]
fn orphan_scene_in_flight() {
    let laws = orphan_scene(false);
    assert!(laws.is_empty(), "{}", laws.join("\n"));
}

#[test]
fn orphan_scene_after_commit() {
    let laws = orphan_scene(true);
    assert!(laws.is_empty(), "{}", laws.join("\n"));
}

#[test]
fn lanes_released_on_root_despawn() {
    let (laws, [before, with, after]) = model_d_gates::lanes_scene();
    println!("GATE lanes_released before={before:?} with={with:?} after={after:?}");
    assert!(laws.is_empty(), "{}", laws.join("\n"));
}

/// 20 s of 64 Hz ticks.
#[test]
fn intact_corpus() {
    let laws = intact_scene(1280);
    assert!(laws.is_empty(), "{}", laws.join("\n"));
}

#[test]
fn epoch_undermine() {
    let laws = epoch_undermine_scene(None);
    assert!(laws.is_empty(), "{}", laws.join("\n"));
}

/// Two islands in flight at most: the refused ones stay in the graph without a ground bond.
#[test]
fn epoch_undermine_island_cap() {
    let laws = epoch_undermine_scene(Some(2));
    assert!(laws.is_empty(), "{}", laws.join("\n"));
}

#[test]
fn epoch_decides_only_converged() {
    let laws = epoch_converged_only_scene();
    assert!(laws.is_empty(), "{}", laws.join("\n"));
}

#[test]
fn precompute_pool_equals_inline() {
    let laws = precompute_scene();
    assert!(laws.is_empty(), "{}", laws.join("\n"));
}

#[test]
fn impact_column0() {
    let laws = hits::column0_scene();
    assert!(
        laws.is_empty(),
        "{}",
        laws.join(
            "
"
        )
    );
}

#[test]
fn impact_spares_base() {
    let laws = hits::base_scene();
    assert!(
        laws.is_empty(),
        "{}",
        laws.join(
            "
"
        )
    );
}

#[test]
fn impact_both_sides() {
    let laws = hits::impactor_first_scene();
    assert!(
        laws.is_empty(),
        "{}",
        laws.join(
            "
"
        )
    );
}

#[test]
fn impact_watch() {
    let laws = pieces::impact_watch_scene();
    assert!(
        laws.is_empty(),
        "{}",
        laws.join(
            "
"
        )
    );
}

#[test]
fn piece_kill() {
    let laws = pieces::piece_kill_scene();
    assert!(
        laws.is_empty(),
        "{}",
        laws.join(
            "
"
        )
    );
}

#[test]
fn impact_normalisation() {
    let laws = hits::norm_scene();
    assert!(
        laws.is_empty(),
        "{}",
        laws.join(
            "
"
        )
    );
}

#[test]
fn island_landing() {
    let laws = islands::landing_scene();
    assert!(laws.is_empty(), "{}", laws.join("\n"));
}

#[test]
fn island_box() {
    let laws = islands::box_scene();
    assert!(laws.is_empty(), "{}", laws.join("\n"));
}

#[test]
fn island_hit() {
    let laws = islands::hit_scene();
    assert!(laws.is_empty(), "{}", laws.join("\n"));
}

#[test]
fn island_orphan() {
    let laws = islands::orphan_scene();
    assert!(laws.is_empty(), "{}", laws.join("\n"));
}

/// The island drop scene to step 600: the same record for 1 and 3 Jolt workers.
#[test]
fn island_determinism() {
    let one = islands::drop_record(1, false);
    let three = islands::drop_record(3, false);
    let splits = one
        .0
        .iter()
        .filter(|e| {
            matches!(
                e,
                game::destruction::LogEntry::Separated {
                    island: Some(_),
                    ..
                }
            )
        })
        .count();
    println!(
        "GATE island_determinism entries={} islands={} pieces={} splits={splits} equal={}",
        one.0.len(),
        one.1.len(),
        one.2.len(),
        one == three
    );
    assert!(splits > 0, "GATE BROKEN: the scene splits no island");
    let first = one.0.iter().zip(&three.0).position(|(a, b)| a != b);
    assert!(
        one == three,
        "island determinism: the records of 1 and 3 workers differ: log {} vs {} entries, first          difference {:?}, islands equal {}, pieces equal {}",
        one.0.len(),
        three.0.len(),
        first.map(|i| (&one.0[i], &three.0[i])),
        one.1 == three.1,
        one.2 == three.2
    );
}

/// Sabotage: the first island moved 1 mm after its commit in one run: the records differ.
#[test]
fn island_determinism_sees_a_moved_island() {
    let one = islands::drop_record(1, false);
    let moved = islands::drop_record(1, true);
    assert!(
        one != moved,
        "sabotage stayed green: a moved island left the record unchanged"
    );
}

#[test]
fn debris_budget() {
    let laws = budget::budget_scene();
    assert!(laws.is_empty(), "{}", laws.join("\n"));
}

#[test]
fn punch_through() {
    let laws = punch::punch_laws(&punch::punch_scene(None, None, None, punch::PUNCH_STEPS));
    assert!(laws.is_empty(), "{}", laws.join("\n"));
}

/// Sabotage: the absorption eats any speed, so no residual is applied: the punch law goes red.
#[test]
fn punch_through_sees_no_residual() {
    let r = punch::punch_scene(None, Some(1.0e9), None, punch::PUNCH_STEPS);
    let laws = punch::punch_laws(&r);
    assert!(
        laws.iter().any(|l| l.starts_with(punch::PUNCH_LAW)),
        "sabotage stayed green: {r:?}"
    );
}

/// A ball too slow to break anything stays out as before.
#[test]
fn punch_slow_ball_rebounds() {
    let laws = punch::rebound_laws(&punch::punch_scene(
        Some(1.0),
        None,
        None,
        punch::SLOW_STEPS,
    ));
    assert!(laws.is_empty(), "{}", laws.join("\n"));
}

/// The punch scene's ball path is the same for 1 and 3 Jolt workers.
#[test]
fn punch_determinism() {
    let one = punch::punch_scene(None, None, Some(1), punch::PUNCH_STEPS);
    let three = punch::punch_scene(None, None, Some(3), punch::PUNCH_STEPS);
    assert!(
        one.path == three.path,
        "punch determinism: the ball paths of 1 and 3 workers differ"
    );
}

// The gates past S3-S6, by topic (included, so every test keeps its name).
include!("model_d_cases/whole_body.rs");
include!("model_d_cases/hinges.rs");
include!("model_d_cases/dominoes.rs");
include!("model_d_cases/patterns.rs");
include!("model_d_cases/qa.rs");
include!("model_d_cases/cues.rs");
include!("model_d_cases/rubble.rs");
include!("model_d_cases/piece_walk.rs");
include!("model_d_cases/piles.rs");
include!("model_d_cases/pile_merge.rs");
include!("model_d_cases/quiet.rs");
