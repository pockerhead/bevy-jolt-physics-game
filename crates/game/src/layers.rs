//! The collision layer table of the physics world.
//!
//! Object layers 0 and 1 keep oxijolt's defaults, so a body without `CollisionLayer` lands where it
//! always did: `STATIC` for a static body (the ground, rubble roots, hinge anchors), `MOVING` for
//! the rest (islands, thrown balls, debug boxes). Fragment pieces get `DEBRIS`, the hero's inner
//! body `HERO`.
//!
//! Building compounds and the static destinations a zone or a separation is detached into (building
//! matter in place until its pieces or zone bodies replace it) get `BUILDING`: the same
//! broad-phase tree and the same pairs as `STATIC`, so the physics of the city does not change. It
//! is a layer of its own so a filter can tell a building from the ground and the rubble: the hero's
//! character filter leaves `BUILDING` out and ploughs buildings through the stress model instead.
//!
//! Debris has its own broad-phase layer: the pieces are the bodies that appear, move and go most
//! often, and keeping them in their own tree leaves the static and island trees untouched by their
//! churn. Debris still collides with debris: piles of rubble need it.
//!
//! The hero is a virtual character; its character filter is `HERO_COLLIDES`. It stands on and is
//! blocked by the ground and rubble (`STATIC`), pushes islands, boxes and debris (`MOVING`,
//! `DEBRIS`) and passes through buildings (`BUILDING`); its blows on buildings go through the stress
//! model, not through contacts. Its kinematic inner body (Jolt's setup, so bodies see the character)
//! is on `HERO`, which pairs only with `MOVING` and `DEBRIS`: it stops and shoves islands, boxes and
//! debris, and the broad phase never pairs it with the city. `HERO` is not in `HERO_COLLIDES`.

use oxijolt_bevy::oxijolt::{BroadPhaseLayer, CollisionLayers, ObjectLayer};

pub const STATIC: ObjectLayer = ObjectLayer::NON_MOVING;
pub const MOVING: ObjectLayer = ObjectLayer::MOVING;
pub const DEBRIS: ObjectLayer = ObjectLayer::new(2);
pub const BUILDING: ObjectLayer = ObjectLayer::new(3);
pub const HERO: ObjectLayer = ObjectLayer::new(4);

/// What the hero's character collides with: everything but building compounds.
pub const HERO_COLLIDES: [ObjectLayer; 3] = [STATIC, MOVING, DEBRIS];

/// The table `physics.ron`'s world is created with.
pub fn table() -> CollisionLayers {
    let mut layers = CollisionLayers::new(3);
    let static_ = layers.add_object_layer(BroadPhaseLayer::NON_MOVING);
    let moving = layers.add_object_layer(BroadPhaseLayer::MOVING);
    let debris = layers.add_object_layer(BroadPhaseLayer::new(2));
    let building = layers.add_object_layer(BroadPhaseLayer::NON_MOVING);
    let hero = layers.add_object_layer(BroadPhaseLayer::MOVING);
    debug_assert_eq!(
        [static_, moving, debris, building, hero],
        [STATIC, MOVING, DEBRIS, BUILDING, HERO]
    );
    layers
        .enable_collision(static_, moving)
        .enable_collision(static_, debris)
        .enable_collision(building, moving)
        .enable_collision(building, debris)
        .enable_collision(moving, moving)
        .enable_collision(moving, debris)
        .enable_collision(debris, debris)
        .enable_collision(hero, moving)
        .enable_collision(hero, debris);
    layers
}

#[cfg(test)]
mod tests {
    use super::*;
    use bevy::prelude::*;
    use bevy::time::TimeUpdateStrategy;
    use oxijolt_bevy::{
        Collider, CollisionLayer, JoltPlugin, JoltSettings, JoltWorld, PhysicsSystems, RigidBody,
    };

    #[test]
    fn the_table_is_accepted() {
        assert!(JoltPlugin::new(JoltSettings::default().with_layers(table())).is_ok());
        assert_eq!(table().object_layer_count(), 5);
        assert_eq!(
            [STATIC, MOVING, DEBRIS, BUILDING, HERO],
            [0, 1, 2, 3, 4].map(ObjectLayer::new)
        );
        assert!(
            !HERO_COLLIDES.contains(&HERO),
            "the character must not hit its inner body"
        );
        assert!(
            !HERO_COLLIDES.contains(&BUILDING),
            "the hero passes through buildings"
        );
    }

    /// Per fixed tick, the bottom face height of each dropped box.
    #[derive(Resource, Default)]
    struct Bottoms(Vec<[f32; 2]>);

    #[derive(Component)]
    struct Dropped(usize);

    const HALF: f32 = 0.25;

    fn record(boxes: Query<(&Dropped, &Transform)>, mut bottoms: ResMut<Bottoms>) {
        let mut row = [f32::NAN; 2];
        for (d, t) in &boxes {
            row[d.0] = t.translation.y - HALF;
        }
        bottoms.0.push(row);
    }

    /// A static cuboid on `BUILDING` holds a dropped `DEBRIS` box and a dropped `MOVING` box like a
    /// `STATIC` one: over the last 32 of 128 ticks both rest on its top within the penetration slop
    /// plus 5 mm.
    #[test]
    fn building_collides_like_static() {
        let mut app = App::new();
        app.add_plugins(MinimalPlugins)
            .add_plugins(
                JoltPlugin::new(JoltSettings::default().with_layers(table()))
                    .expect("the layer table is accepted"),
            )
            .insert_resource(TimeUpdateStrategy::FixedTimesteps(8))
            .init_resource::<Bottoms>()
            .add_systems(
                FixedPostUpdate,
                record.after(PhysicsSystems::SyncFromPhysics),
            );
        let top = 1.0;
        let cube = |h: f32| Collider::cuboid(Vec3::splat(h)).expect("cuboid");
        app.world_mut().spawn((
            RigidBody::Static,
            Collider::cuboid(Vec3::new(3.0, 0.5, 3.0)).expect("cuboid"),
            Transform::from_xyz(0.0, top - 0.5, 0.0),
            CollisionLayer(BUILDING),
        ));
        for (i, (layer, x)) in [(DEBRIS, -1.0), (MOVING, 1.0)].into_iter().enumerate() {
            app.world_mut().spawn((
                Dropped(i),
                RigidBody::Dynamic,
                cube(HALF),
                Transform::from_xyz(x, top + 1.0 + HALF, 0.0),
                CollisionLayer(layer),
            ));
        }
        while app.world().resource::<Bottoms>().0.len() < 128 {
            app.update();
        }
        let slop = app.world().resource::<JoltWorld>().penetration_slop();
        let bottoms = &app.world().resource::<Bottoms>().0;
        for (tick, row) in bottoms.iter().enumerate().skip(96).take(32) {
            for (i, bottom) in row.iter().enumerate() {
                assert!(
                    (bottom - top).abs() <= slop + 0.005,
                    "box {i} at tick {tick}: bottom {bottom} m, top {top} m, slop {slop} m"
                );
            }
        }
    }
}
