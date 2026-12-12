//! The S3a scenes of the model D gates (forced failure, orphan, intact corpus, epochs, precompute),
//! moved out of `mod.rs`; re-exported there.

use super::*;

/// Despawns the first island destination of the scene in the tick it was queued, before the
/// `Prepare` that would run its detach (`DetachError::TargetGone`).
#[derive(Resource, Default)]
pub struct ForceIslandFailure {
    pub done: Option<Entity>,
}

fn despawn_first_island_dest(
    mut commands: Commands,
    added: Query<Entity, Added<IslandRoot>>,
    mut force: ResMut<ForceIslandFailure>,
) {
    if force.done.is_some() {
        return;
    }
    if let Some(dest) = added.iter().min() {
        commands.entity(dest).despawn();
        force.done = Some(dest);
    }
}

/// The demolition scene's root despawned alone (no city reload) while its gravity slice is in
/// flight: the despawn hook gives the slice's lane time back, so the lanes are what they were
/// before that slice was booked. Returns the laws, the lanes then, with the slice and after.
pub fn lanes_scene() -> (Vec<String>, [Vec<u64>; 3]) {
    use game::destruction::stress::GravityLanes;
    let lanes = |app: &App| app.world().resource::<GravityLanes>().0.clone();
    let booked =
        |app: &App, root: Entity| stress(app, root).is_some_and(|s| s.gravity.booking().is_some());
    let mut scene = tower_scene(d_setup(), 30, (2, 2));
    let root = scene.root;
    demolish_level(&mut scene, 10);
    // A slice booked earlier may still be in flight: the gate starts from a free building.
    run_or_broken(&mut scene.app, 256, "a building without a slice", |app| {
        !booked(app, root)
    });
    let mut before = lanes(&scene.app);
    let mut found = false;
    for _ in 0..256 {
        scene.app.update();
        if booked(&scene.app, root) {
            found = true;
            break;
        }
        before = lanes(&scene.app);
    }
    assert!(
        found,
        "GATE broken: no gravity slice booked after the demolition"
    );
    let with = lanes(&scene.app);
    assert_ne!(with, before, "GATE broken: the booking moved no lane");
    scene.app.world_mut().despawn(root);
    scene.app.update();
    let after = lanes(&scene.app);
    let mut laws = Laws::default();
    laws.check(after == before, || {
        format!(
            "ownership: lanes after the root left with a slice in flight {after:?}, before its booking {before:?} (with it {with:?})"
        )
    });
    (laws.0, [before, with, after])
}

/// The demolition scene with its first island destination despawned before its `Prepare`: one
/// failure, its blocks reverted to static and visible, the rest of the op committed.
pub fn forced_failure_scene() -> (Vec<String>, usize) {
    let mut scene = tower_scene(d_setup(), 30, (2, 2));
    scene
        .app
        .init_resource::<ForceIslandFailure>()
        .add_systems(FixedLast, despawn_first_island_dest);
    demolish_level(&mut scene, 10);
    let reverted_seen = |app: &App| {
        entries(app)
            .iter()
            .any(|e| matches!(e, LogEntry::Reverted { .. }))
    };
    let w = watch_until(&mut scene, SCENE_STEPS, |_| {}, reverted_seen);
    assert!(
        reverted_seen(&scene.app),
        "GATE broken: the forced failure was never reverted"
    );
    let mut laws = Laws(w.laws);
    let forced = usize::from(
        scene
            .app
            .world()
            .resource::<ForceIslandFailure>()
            .done
            .is_some(),
    );
    assert_eq!(forced, 1, "GATE broken: no island destination to despawn");
    let reverted: Vec<u32> = entries(&scene.app)
        .iter()
        .filter_map(|e| match e {
            LogEntry::Reverted { blocks, .. } => Some(blocks.clone()),
            _ => None,
        })
        .flatten()
        .collect();
    let world = scene.app.world();
    let damage = world
        .get::<game::destruction::BuildingDamage>(scene.root)
        .expect("GATE broken: no damage");
    let stress = stress(&scene.app, scene.root).expect("GATE broken: no model D state");
    let mask = world.get::<StaticMask>(scene.root).map(|m| m.0.clone());
    let back = reverted
        .iter()
        .filter(|&&b| {
            damage.home[b as usize] == game::destruction::BlockHome::Static
                && !stress.leaving.contains_key(&b)
                && mask.as_ref().is_none_or(|m| m[b as usize])
        })
        .count();
    laws.check(!reverted.is_empty() && back == reverted.len(), || {
        format!(
            "{DETACH_LAW}: {} reverted blocks, {back} static and visible again",
            reverted.len()
        )
    });
    // The rest of the scene: the reverted blocks may leave again at a later separation.
    let rest = watch(&mut scene, SCENE_STEPS, |_| {});
    laws.0.extend(rest.laws);
    // A part separated in the last ticks commits after them (as in `demolition_scene`).
    let root = scene.root;
    let settle = watch_until(&mut scene, 16, |_| {}, |app| !in_flight(app, root));
    laws.0.extend(settle.laws);
    laws.0.extend(check_end(&mut scene.app, forced));
    println!(
        "GATE forced_failure reverted={} stats={:?}",
        reverted.len(),
        stats(&scene.app)
    );
    (laws.0, reverted.len())
}

/// The root despawned `after` updates past its demolition decision: no fragment piece, fragment
/// destination or island body survives it, and the native bodies are those before the tower.
pub fn orphan_scene(after_commit: bool) -> Vec<String> {
    let mut scene = tower_scene(d_setup(), 30, (2, 2));
    let world = scene.app.world();
    let before = world.resource::<oxijolt_bevy::JoltWorld>().body_count() - 1;
    demolish_level(&mut scene, 10);
    let decided = |app: &App| {
        entries(app)
            .iter()
            .any(|e| matches!(e, LogEntry::Separated { .. }))
    };
    run_or_broken(&mut scene.app, 8, "the demolition decision", decided);
    if after_commit {
        let committed = |app: &App| {
            entries(app)
                .iter()
                .any(|e| matches!(e, LogEntry::Fragmented { .. }))
        };
        run_or_broken(&mut scene.app, 8, "the fragment commit", committed);
        let (pieces, ..) = d_entities(&mut scene.app);
        assert!(pieces > 0, "GATE broken: no piece to orphan");
    }
    let in_flight = stress(&scene.app, scene.root).map_or(0, |s| s.detaches.len());
    scene.app.world_mut().despawn(scene.root);
    for _ in 0..6 {
        scene.app.update();
    }
    let mut laws = Laws::default();
    let (pieces, dests, islands) = d_entities(&mut scene.app);
    laws.check(pieces + dests + islands == 0, || {
        format!("ownership: after the root left: {pieces} pieces, {dests} fragment destinations, {islands} island bodies")
    });
    let after = scene
        .app
        .world()
        .resource::<oxijolt_bevy::JoltWorld>()
        .body_count();
    laws.check(after == before, || {
        format!("ownership: {after} native bodies after the root left, {before} before the tower")
    });
    println!("GATE orphan after_commit={after_commit} in_flight_ops={in_flight} bodies={after}");
    laws.0
}

/// The corpus of G-INTACT: synthetic towers at the site and seed-42 buildings at their city place.
pub fn intact_members(setup: &GameSetup) -> Vec<(String, Arc<Structure>)> {
    let (_, city) = crate::common::oracle(setup);
    vec![
        (
            "t10x2x2".into(),
            tower(setup, 10, (2, 2), SITE + Vec2::new(40.0, 0.0)),
        ),
        ("t30x2x2".into(), tower(setup, 30, (2, 2), SITE)),
        ("s42b541".into(), Arc::new(city[541].clone())),
        ("s42b759".into(), Arc::new(city[759].clone())),
    ]
}

/// Every member touched and run `ticks`: its epoch 1 (the intact precompute) decided, no bond
/// broken, nothing separated, every block still static.
pub fn intact_scene(ticks: u64) -> Vec<String> {
    let setup = d_setup();
    let members = intact_members(&setup);
    let mut app = open_d(setup, 1);
    let roots: Vec<Entity> = (0u32..)
        .zip(&members)
        .map(|(n, (_, s))| spawn_tower(&mut app, Arc::clone(s), n))
        .collect();
    for &root in &roots {
        touch(&mut app, root);
    }
    for _ in 0..ticks {
        app.update();
    }
    let mut laws = Laws::default();
    let log = entries(&app);
    for ((name, _), &root) in members.iter().zip(&roots) {
        let id = stable_id(&app, root);
        let decided = log
            .iter()
            .any(|e| matches!(e, LogEntry::Epoch { building, epoch: 1, .. } if *building == id));
        let broken = log
            .iter()
            .filter(|e| matches!(e, LogEntry::BondBroken { building, .. } if *building == id))
            .count();
        let separated = log
            .iter()
            .filter(|e| matches!(e, LogEntry::Separated { building, .. } if *building == id))
            .count();
        let moved = app
            .world()
            .get::<game::destruction::BuildingDamage>(root)
            .map_or(usize::MAX, |d| {
                d.home
                    .iter()
                    .filter(|h| **h != game::destruction::BlockHome::Static)
                    .count()
            });
        laws.check(decided, || format!("intact: {name}: epoch 1 never decided"));
        laws.check(broken == 0 && separated == 0 && moved == 0, || {
            format!("intact: {name}: {broken} bonds broken, {separated} separations, {moved} blocks not static")
        });
        println!(
            "GATE intact member={name} decided={decided} broken={broken} separated={separated}"
        );
    }
    laws.0.extend(check_end(&mut app, 0));
    laws.0
}

/// `elastic_margin = 1 + 2 × warm_bound` (stress.ron): the runtime solve's worst bond-force error
/// bound at `tolerance`.
pub fn warm_bound(setup: &GameSetup) -> f64 {
    (setup.stress.calibration.elastic_margin - 1.0) / 2.0
}

/// What the reference check of the gravity breaks found, per decided epoch that broke bonds.
#[derive(Debug, Default)]
pub struct EpochAgreement {
    pub epoch: u64,
    pub breaks: usize,
    /// Breaks whose reference multiplier stays under `1 / (1 + warm_bound)`.
    pub unconfirmed: usize,
    /// Largest bond-force error of the decided values against the reference, over the largest
    /// reference bond force.
    pub force_error: f64,
    pub reference_iterations: u32,
}

/// Checks the gravity breaks of the log against an `f64` CGNR reference solve (cold, to 1e-10:
/// at 1e-6 a damaged epoch's reference itself passes the stop 94% off, stress crate
/// `tests/it/direct.rs` `s1d_reference`) of the graph their epoch was decided on, on every epoch that
/// broke bonds: Blast's multiplier of the reference stress on the bond's remaining area must reach
/// `1 / (1 + warm_bound)`, the decided bond forces of the components with a ground bond (the only
/// ones a decision reads) must lie within `warm_bound` of the reference's largest there, and no
/// broken bond lies in a component without a ground bond. A component without one (an island the
/// caps keep static, such as a whole overturned tower) is not in equilibrium: the runtime relieves
/// it by its inertia, the least-squares reference does not, and neither is decided.
pub fn check_gravity_breaks(
    app: &App,
    root: Entity,
    bound: f64,
) -> (Result<usize, String>, Vec<EpochAgreement>) {
    use game::destruction::BreakCause;
    use game::destruction::stress::{StressDecisions, StressSetup};
    use stress::{AngLin6, Solver, Start, iteration_cap, stress_of};
    let id = stable_id(app, root);
    let records = &app.world().resource::<StressDecisions>().0;
    let st = stress(app, root).expect("GATE broken: no model D state");
    let variant = app.world().resource::<StressSetup>().0.variant;
    let mut broken: std::collections::BTreeMap<u64, Vec<u32>> = Default::default();
    for e in entries(app) {
        if let LogEntry::BondBroken {
            building,
            bond,
            cause: BreakCause::Gravity { epoch },
            ..
        } = e
            && building == id
        {
            broken.entry(epoch).or_default().push(bond);
        }
    }
    let mut laws = Laws::default();
    let mut out = Vec::new();
    for (&epoch, bonds) in &broken {
        let Some(record) = records
            .iter()
            .find(|r| r.building == id && r.epoch == epoch)
        else {
            laws.check(false, || {
                format!(
                    "epoch: {} bonds broke at epoch {epoch} without a decided record",
                    bonds.len()
                )
            });
            continue;
        };
        let graph = &record.graph;
        let mut solver = Solver::<f64>::new(graph, variant);
        let report = solver.solve(graph, Start::Cold, 64 * iteration_cap(graph), 1e-10);
        assert!(
            report.converged,
            "GATE broken: reference of epoch {epoch} did not converge: {report:?}"
        );
        let reference = solver.impulses_f64();
        let anchors: Vec<u32> = graph
            .bonds()
            .iter()
            .filter(|b| b.b.is_none())
            .map(|b| b.a)
            .collect();
        let hops = graph.hops(&anchors);
        let grounded = |i: &usize| hops[graph.bonds()[*i].a as usize] != u32::MAX;
        let norm = |v: [f64; 3]| (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
        let max = (0..reference.len())
            .filter(grounded)
            .map(|i| norm([reference[i][3], reference[i][4], reference[i][5]]))
            .fold(0.0, f64::max);
        let force_error = (0..reference.len())
            .filter(grounded)
            .map(|i| (&record.values[i], &reference[i]))
            .map(|(a, r)| {
                norm([
                    f64::from(a.lin.x) - r[3],
                    f64::from(a.lin.y) - r[4],
                    f64::from(a.lin.z) - r[5],
                ])
            })
            .fold(0.0, f64::max)
            / max.max(f64::MIN_POSITIVE);
        let mut agreement = EpochAgreement {
            epoch,
            breaks: bonds.len(),
            force_error,
            reference_iterations: report.iterations,
            ..Default::default()
        };
        for &bond in bonds {
            let index = graph
                .bond_index(bond)
                .expect("a decided bond is in its graph");
            laws.check(hops[graph.bonds()[index].a as usize] != u32::MAX, || {
                format!(
                    "epoch: bond {bond} broke at epoch {epoch} in a component without a ground bond"
                )
            });
            let value = AngLin6::from_array(reference[index]);
            let before = record
                .broken
                .iter()
                .find(|(b, _)| *b == bond)
                .map_or(1.0, |&(_, h)| h);
            let multiplier = st
                .limits(bond)
                .multiplier(&stress_of(&graph.bonds()[index], &value).on_remaining(before));
            if multiplier < 1.0 / (1.0 + bound) {
                agreement.unconfirmed += 1;
                laws.check(false, || {
                    format!("epoch: bond {bond} broke at epoch {epoch}; reference multiplier {multiplier:.4} < 1/(1+{bound:.4})")
                });
            }
        }
        laws.check(force_error <= bound, || {
            format!(
                "epoch: epoch {epoch} decided bond forces {force_error:.4} of the largest off the reference (bound {bound:.4})"
            )
        });
        out.push(agreement);
    }
    let first = out.first().map_or(0, |a| a.breaks);
    (laws.result().map(|()| first), out)
}

/// G-EPOCH, undermine: t30x2x2 loses its +x ground row; every gravity break of every epoch is
/// checked against its reference. The small slice budget matters to CGNR variants only (many slices
/// of unconverged iterates per epoch); a direct epoch is one slice.
///
/// With `islands_cap`, `max_islands_in_flight` is that small: islands are refused and stay static
/// in the graph as components without a ground bond, which must never be decided. Every island of
/// more than one block is an island body there (`rubble_island_blocks` 1; the shipped 8 sends this
/// scene's small islands out as pieces, and the cap is never reached), and the debris budget never
/// evicts (`evict_above` 1), so the refused islands wait for the whole scene (model D keeps large
/// islands as bodies: the live islands stay at the cap). Hinges are off there: an overturn sends the
/// whole tower out as the heaviest island and the refused part waits too briefly for an epoch.
pub fn epoch_undermine_scene(islands_cap: Option<u32>) -> Vec<String> {
    let mut setup = d_setup();
    if let Some(cap) = islands_cap {
        setup.destruction.max_islands_in_flight = cap;
        setup.stress.fragment.evict_above = 1.0;
        setup.stress.fragment.rubble_island_blocks = 1;
        setup.stress.hinge.enabled = false;
    }
    // About 16 iterations per tick on the tower's ~1200 core bonds.
    setup.stress.iterations_per_tick = 20_000;
    let bound = warm_bound(&setup);
    let mut scene = tower_scene(setup, 30, (2, 2));
    let removed = undermine(&mut scene.app, &scene.structure, 1.0);
    let root = scene.root;
    let idle = move |app: &App| {
        stress(app, root).is_some_and(|s| !s.gravity.busy() && s.detaches.is_empty())
    };
    let w = watch(&mut scene, 8, |_| {});
    run_or_broken(
        &mut scene.app,
        20_000,
        "the undermined tower settles its epochs",
        idle,
    );
    let mut laws = Laws(w.laws);
    let (first, later) = check_gravity_breaks(&scene.app, root, bound);
    for a in &later {
        println!(
            "GATE epoch_agreement epoch={} breaks={} unconfirmed={} force_error={:.4} reference_iterations={}",
            a.epoch, a.breaks, a.unconfirmed, a.force_error, a.reference_iterations
        );
    }
    match first {
        Ok(checked) => {
            assert!(
                checked > 0,
                "GATE broken: undermining {removed} columns broke no bond by gravity"
            );
            println!(
                "GATE epoch_undermine removed={removed} first_epoch_breaks={checked} stats={:?}",
                stats(&scene.app)
            );
        }
        Err(e) => laws.check(false, || e),
    }
    laws.0.extend(check_end(&mut scene.app, 0));
    laws.0
}

/// G-EPOCH, decisions only on converged epochs (law L12 of the stress crate, in the game): a
/// level-10 slab of t30x2x2 carries a 500 t dead load until its epoch converged; its bonds' fatal
/// limits are then set between their stresses with and without the load, and the load is removed
/// with one iteration per tick. No bond may break: the converged epoch has no load, only the early
/// iterates still carry it.
pub fn epoch_converged_only_scene() -> Vec<String> {
    use game::destruction::stress::BuildingStress;
    use stress::{BondLimits, Mode, ModeLimits, Variant, stress_of};
    let mut setup = d_setup();
    // The law is the CGNR epoch scheduler's: a direct epoch converges in its one slice.
    setup.stress.variant = Variant::StiffnessBlockJacobi;
    setup.stress.iterations_per_tick = 1;
    let mut scene = tower_scene(setup, 30, (2, 2));
    let root = scene.root;
    let s = Arc::clone(&scene.structure);
    let slab = (0u32..)
        .zip(s.blocks())
        .find(|(_, b)| b.kind == structure::BlockKind::Slab && b.level == 10)
        .map(|(i, _)| i)
        .expect("GATE broken: no level-10 slab");
    let bonds: Vec<u32> = s.neighbours(slab).iter().map(|&(_, bond)| bond).collect();
    touch(&mut scene.app, root);
    let idle = move |app: &App| stress(app, root).is_some_and(|s| !s.gravity.busy());
    let epochs = move |app: &App| {
        entries(app)
            .iter()
            .filter(|e| matches!(e, LogEntry::Epoch { .. }))
            .count()
    };
    run_or_broken(&mut scene.app, 64, "epoch 1", move |app| {
        epochs(app) >= 1 && idle(app)
    });
    let huge = ModeLimits {
        elastic: 1e30,
        fatal: 1e30,
    };
    let all_huge = BondLimits {
        compression: huge,
        tension: huge,
        shear: huge,
    };
    let set_limits = |app: &mut App, f: &dyn Fn(u32) -> BondLimits| {
        let mut st = app.world_mut().get_mut::<BuildingStress>(root).unwrap();
        let mut rest = (*st.rest).clone();
        let mut limits = rest.limits.to_vec();
        for &b in &bonds {
            limits[b as usize] = f(b);
        }
        rest.limits = limits.into();
        st.rest = Arc::new(rest);
    };
    set_limits(&mut scene.app, &|_| all_huge);
    let load = bevy::math::DVec3::new(0.0, -500_000.0 * structure::G, 0.0);
    let at = s.blocks()[slab as usize].center.as_dvec3();
    scene
        .app
        .world_mut()
        .get_mut::<BuildingStress>(root)
        .unwrap()
        .gravity
        .set_dead_load(slab, 1, load, at);
    run_or_broken(&mut scene.app, 200_000, "the loaded epoch", move |app| {
        epochs(app) >= 2 && idle(app)
    });
    let st = stress(&scene.app, root).unwrap();
    let solve = st
        .gravity
        .solve()
        .expect("idle: the solve is on the main thread");
    let graph = solve.graph();
    let with = solve.last_converged();
    let rest = &st.rest.pre;
    let mut targets: Vec<(u32, Mode, f64, f64)> = Vec::new();
    for &b in &bonds {
        let (Some(i), Ok(j)) = (graph.bond_index(b), rest.bond_ids.binary_search(&b)) else {
            continue;
        };
        let loaded = stress_of(&graph.bonds()[i], &with.values[i]);
        let unloaded = stress_of(&graph.bonds()[i], &rest.values[j]);
        let best = Mode::ALL
            .iter()
            .map(|&m| (m, loaded.get(m), unloaded.get(m).max(0.0)))
            .filter(|&(_, l, u)| l > 1.25 * u && l > 0.0)
            .max_by(|a, b| (a.1 - a.2).total_cmp(&(b.1 - b.2)));
        if let Some((m, l, u)) = best {
            targets.push((b, m, l, u));
        }
    }
    assert!(
        !targets.is_empty(),
        "GATE broken: the dead load raised no slab bond stress"
    );
    set_limits(&mut scene.app, &|b| {
        let mut out = all_huge;
        if let Some(&(_, m, l, u)) = targets.iter().find(|t| t.0 == b) {
            let fatal = u + 0.5 * (l - u);
            let mode = ModeLimits {
                elastic: 0.999 * fatal,
                fatal,
            };
            match m {
                Mode::Compression => out.compression = mode,
                Mode::Tension => out.tension = mode,
                Mode::Shear => out.shear = mode,
            }
        }
        out
    });
    let before = entries(&scene.app).len();
    scene
        .app
        .world_mut()
        .get_mut::<BuildingStress>(root)
        .unwrap()
        .gravity
        .clear_dead_load(slab, 1);
    run_or_broken(&mut scene.app, 200_000, "the unloaded epoch", move |app| {
        epochs(app) >= 3 && idle(app)
    });
    let log = entries(&scene.app);
    let broken: Vec<u32> = log[before..]
        .iter()
        .filter_map(|e| match e {
            LogEntry::BondBroken { bond, .. } => Some(*bond),
            _ => None,
        })
        .collect();
    let mut laws = Laws::default();
    laws.check(broken.is_empty(), || {
        format!(
            "epoch: bonds broke after the dead load was removed (decided on iterates that still carried it): {broken:?}"
        )
    });
    println!(
        "GATE epoch_converged_only targets={} broken_after={}",
        targets.len(),
        broken.len()
    );
    laws.0.extend(check_end(&mut scene.app, 0));
    laws.0
}

/// G-PRE: two copies of 759, one precompute in flight at a time: the first copy's precompute runs
/// on the pool, the second copy is touched before its own starts and runs it inline. Values and
/// limits are bit-equal.
pub fn precompute_scene() -> Vec<String> {
    use game::destruction::stress::StressPrecompute;
    let mut setup = d_setup();
    setup.stress.precompute_in_flight = 1;
    let (_, city) = crate::common::oracle(&setup);
    let s = Arc::new(city[759].clone());
    let mut app = open_d(setup, 1);
    let a = spawn_tower(&mut app, Arc::clone(&s), 0);
    let b = spawn_tower(&mut app, Arc::clone(&s), 1);
    // Both copies stand on one footprint: a hit would touch both. Only `b` is touched.
    app.world_mut()
        .entity_mut(b)
        .insert(game::destruction::BuildingDamage::new(&s));
    run_or_broken(&mut app, 64, "the inline touch", move |app| {
        stress(app, b).is_some()
    });
    wait_precompute(&mut app, a);
    let mut laws = Laws::default();
    let st = stats(&app).clone();
    laws.check(
        st.inline_precomputes == 1 && st.pool_precomputes >= 1,
        || {
            format!(
                "precompute: GATE premise: inline {} pool {}",
                st.inline_precomputes, st.pool_precomputes
            )
        },
    );
    let Some(StressPrecompute::Ready(pool)) = app.world().get::<StressPrecompute>(a) else {
        unreachable!("waited above");
    };
    let inline = &stress(&app, b).unwrap().rest;
    let bits = |v: &[stress::AngLin6]| -> Vec<u32> {
        v.iter()
            .flat_map(|x| x.ang.to_array().into_iter().chain(x.lin.to_array()))
            .map(f32::to_bits)
            .collect()
    };
    let same_values = pool.pre.bond_ids == inline.pre.bond_ids
        && bits(&pool.pre.values) == bits(&inline.pre.values)
        && pool.pre.iterations == inline.pre.iterations;
    let same_limits = pool.limits == inline.limits;
    laws.check(same_values && same_limits, || {
        format!(
            "precompute: pool and inline differ: values equal {same_values} (iterations {} vs {}), limits equal {same_limits}",
            pool.pre.iterations, inline.pre.iterations
        )
    });
    println!(
        "GATE precompute bonds={} iterations={} converged={} same={}",
        pool.pre.bond_ids.len(),
        pool.pre.iterations,
        pool.pre.converged,
        same_values && same_limits
    );
    laws.0
}
