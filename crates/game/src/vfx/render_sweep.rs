//! Render-world sweep for a bevy_hanabi 0.20.0 defect. hanabi queues opaque and alpha-mask
//! effects into Bevy's retained binned phases as non-mesh items, keyed by the effect's main
//! entity and naming that frame's draw-batch entity (a temporary render entity), and it never
//! removes them. Once a batch is not queued (every emitter of it hidden: `WhenVisible` effects
//! are not batched), its item keeps the previous frame's dead draw-batch entity and hanabi's draw
//! panics (`bevy_hanabi-0.20.0/src/render/mod.rs:6859`, `effect_draw_batches.get(..).unwrap()`).
//! After hanabi's queue, every non-mesh item whose render entity is no longer spawned is removed;
//! a batch queued again is added back by hanabi.

use bevy::core_pipeline::core_3d::{AlphaMask3d, Opaque3d};
use bevy::ecs::entity::Entities;
use bevy::prelude::*;
use bevy::render::render_phase::{BinnedPhaseItem, ViewBinnedRenderPhases};
use bevy::render::sync_world::MainEntity;

pub fn sweep_stale_effect_items(
    entities: &Entities,
    mut opaque: ResMut<ViewBinnedRenderPhases<Opaque3d>>,
    mut mask: ResMut<ViewBinnedRenderPhases<AlphaMask3d>>,
) {
    sweep(entities, &mut opaque);
    sweep(entities, &mut mask);
}

fn sweep<T: BinnedPhaseItem>(entities: &Entities, phases: &mut ViewBinnedRenderPhases<T>) {
    let mut stale: Vec<MainEntity> = Vec::new();
    for phase in phases.values_mut() {
        stale.extend(
            phase
                .non_mesh_items
                .values()
                .flat_map(|bin| bin.entities.iter())
                .filter(|&(_, &render)| !entities.contains_spawned(render))
                .map(|(&main, _)| main),
        );
        for main in stale.drain(..) {
            phase.remove(main);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vfx::CollapseVfxPlugin;
    use bevy::app::SubApp;
    use bevy::core_pipeline::core_3d::{Opaque3dBatchSetKey, Opaque3dBinKey};
    use bevy::core_pipeline::prepass::{OpaqueNoLightmap3dBatchSetKey, OpaqueNoLightmap3dBinKey};
    use bevy::ecs::schedule::{InternedSystemSet, NodeId, Schedules};
    use bevy::render::batching::gpu_preprocessing::GpuPreprocessingMode;
    use bevy::render::mesh::allocator::MeshSlabs;
    use bevy::render::render_phase::{BinnedRenderPhaseType, DrawFunctionId, InputUniformIndex};
    use bevy::render::render_resource::CachedRenderPipelineId;
    use bevy::render::view::RetainedViewEntity;
    use bevy::render::{Render, RenderApp, RenderSystems};
    use bevy_hanabi::EffectSystems;

    fn queue<T: BinnedPhaseItem>(
        phases: &mut ViewBinnedRenderPhases<T>,
        view: RetainedViewEntity,
        (key, bin): (T::BatchSetKey, T::BinKey),
        items: &[(Entity, MainEntity)],
    ) {
        phases.prepare_for_new_frame(view, GpuPreprocessingMode::None);
        let phase = phases.get_mut(&view).expect("GATE BROKEN: no phase");
        for &item in items {
            phase.add(
                key.clone(),
                bin.clone(),
                item,
                InputUniformIndex::default(),
                BinnedRenderPhaseType::NonMesh,
            );
        }
    }

    fn held<T: BinnedPhaseItem>(
        phases: &ViewBinnedRenderPhases<T>,
        view: RetainedViewEntity,
    ) -> Vec<MainEntity> {
        let mut held: Vec<MainEntity> = phases[&view]
            .non_mesh_items
            .values()
            .flat_map(|bin| bin.entities.keys().copied())
            .collect();
        held.sort();
        held
    }

    /// `CollapseVfxPlugin::finish` registers the sweep in the render sub-app, in `QueueSweep` and
    /// after hanabi's queue; one `Render` run drops the opaque and alpha-mask items whose render
    /// entity is gone and keeps the live ones.
    #[test]
    fn finish_registers_a_sweep_of_stale_effect_items() {
        let mut app = App::new();
        let mut render_app = SubApp::new();
        render_app
            .add_schedule(Schedule::new(Render))
            .init_resource::<ViewBinnedRenderPhases<Opaque3d>>()
            .init_resource::<ViewBinnedRenderPhases<AlphaMask3d>>();
        app.insert_sub_app(RenderApp, render_app);
        CollapseVfxPlugin.finish(&mut app);

        let main = |app: &mut App| MainEntity::from(app.world_mut().spawn_empty().id());
        let (view, live_main, stale_main) = (main(&mut app), main(&mut app), main(&mut app));
        let view = RetainedViewEntity::new(view, None, 0);
        let world = app.sub_app_mut(RenderApp).world_mut();
        let live = world.spawn_empty().id();
        let stale = world.spawn_empty().id();
        world.despawn(stale);
        let items = [(live, live_main), (stale, stale_main)];
        let slabs = MeshSlabs::default();
        let (pipeline, draw_function) = (CachedRenderPipelineId::INVALID, DrawFunctionId(0));
        let asset_id = AssetId::<Mesh>::default().untyped();
        let opaque = Opaque3dBatchSetKey {
            pipeline,
            draw_function,
            material_bind_group_index: None,
            slabs,
            lightmap_slab: None,
        };
        let mask = OpaqueNoLightmap3dBatchSetKey {
            pipeline,
            draw_function,
            material_bind_group_index: None,
            slabs,
        };
        queue(
            &mut world.resource_mut::<ViewBinnedRenderPhases<Opaque3d>>(),
            view,
            (opaque, Opaque3dBinKey { asset_id }),
            &items,
        );
        queue(
            &mut world.resource_mut::<ViewBinnedRenderPhases<AlphaMask3d>>(),
            view,
            (mask, OpaqueNoLightmap3dBinKey { asset_id }),
            &items,
        );
        let both = {
            let mut both = vec![live_main, stale_main];
            both.sort();
            both
        };
        assert_eq!(
            held(world.resource::<ViewBinnedRenderPhases<Opaque3d>>(), view),
            both,
            "GATE BROKEN"
        );

        world.run_schedule(Render);
        assert_eq!(
            held(world.resource::<ViewBinnedRenderPhases<Opaque3d>>(), view),
            vec![live_main],
            "opaque items after the sweep"
        );
        assert_eq!(
            held(
                world.resource::<ViewBinnedRenderPhases<AlphaMask3d>>(),
                view
            ),
            vec![live_main],
            "alpha-mask items after the sweep"
        );

        let schedule = world.resource::<Schedules>().get(Render).unwrap();
        let sweep_type = IntoSystem::into_system(sweep_stale_effect_items).system_type();
        let sweep = schedule
            .systems()
            .unwrap()
            .find(|(_, system)| system.system_type() == sweep_type)
            .map(|(key, _)| NodeId::System(key))
            .expect("the sweep is in the render schedule");
        let graph = schedule.graph();
        let set = |s: InternedSystemSet| {
            NodeId::Set(graph.system_sets.get_key(s).expect("the set exists"))
        };
        assert!(
            graph
                .dependency()
                .contains_edge(set(EffectSystems::QueueEffects.intern()), sweep),
            "the sweep runs after hanabi's queue"
        );
        assert!(
            graph
                .hierarchy()
                .contains_edge(set(RenderSystems::QueueSweep.intern()), sweep),
            "the sweep is in QueueSweep"
        );
    }
}
