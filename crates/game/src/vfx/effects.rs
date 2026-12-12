//! The three effect assets (dust, chips, shards). Each is a one-shot burst spawned only on
//! command (`EffectSpawner::reset` by the driver), in world space, simulated only while visible:
//! the driver hides an emitter once its particles are gone, and hanabi then skips its spawner
//! tick, batching, dispatch and draw.
//!
//! Graph laws: the activation properties (`origin`, `direction`, `extent`, `speed`, `scale`) are
//! read only by init modifiers, so a later activation of the same emitter never moves particles
//! already in flight. `init_modifiers` is the only function given the property handles; the update
//! and render modifiers are built by functions that take none. The per-particle size scale lives in
//! `F32_0`; the size over life multiplies it (`SetAttributeModifier` on `SIZE`), never replaces it
//! (`SizeOverLifetimeModifier` would).

use super::config::{ClassConfig, VfxConfig};
use bevy::prelude::*;
use bevy_hanabi::Gradient;
use bevy_hanabi::graph::expr::PropertyHandle;
use bevy_hanabi::prelude::*;
use bevy_hanabi::{EvalContext, ExprError, Module, RenderContext, ShaderWriter};
use std::borrow::Cow;

pub const ORIGIN: &str = "origin";
pub const DIRECTION: &str = "direction";
pub const EXTENT: &str = "extent";
pub const SPEED: &str = "speed";
pub const SCALE: &str = "scale";

/// Half edge (m) of the box below `kill_below` in which chips and shards die: wider and deeper
/// than any city.
const KILL_BOX_HALF: f32 = 1.0e5;

struct Props {
    origin: PropertyHandle,
    direction: PropertyHandle,
    extent: PropertyHandle,
    speed: PropertyHandle,
    scale: PropertyHandle,
}

fn add_props(w: &ExprWriter) -> Props {
    Props {
        origin: w.add_property(ORIGIN, Vec3::ZERO.into()),
        direction: w.add_property(DIRECTION, Vec3::Y.into()),
        extent: w.add_property(EXTENT, 0.0f32.into()),
        speed: w.add_property(SPEED, 0.0f32.into()),
        scale: w.add_property(SCALE, 1.0f32.into()),
    }
}

fn linear((r, g, b): crate::config::Rgb) -> Vec3 {
    let c = Color::srgb(r, g, b).to_linear();
    Vec3::new(c.red, c.green, c.blue)
}

fn uniform(w: &ExprWriter, (lo, hi): (f32, f32)) -> WriterExpr {
    w.lit(lo).uniform(w.lit(hi))
}

/// Position in a sphere of radius `extent` around `origin`; velocity `direction * speed` plus a
/// random direction times the class spread; `F32_0` (and `SIZE`) the size times `scale`; colour
/// between the class colours times `glint`; age 0 and a random lifetime.
fn init_modifiers(w: &ExprWriter, p: Props, class: &ClassConfig, glint: f32) -> Vec<BoxedModifier> {
    let position = SetPositionSphereModifier {
        center: w.prop(p.origin).expr(),
        radius: w.prop(p.extent).expr(),
        dimension: ShapeDimension::Volume,
    };
    let random_dir =
        (w.rand(VectorType::VEC3F) * w.lit(Vec3::splat(2.0)) - w.lit(Vec3::ONE)).normalized();
    let velocity = w.prop(p.direction) * w.prop(p.speed) + random_dir * uniform(w, class.spread);
    let size = w.prop(p.scale) * uniform(w, class.size);
    let rgb = w
        .lit(linear(class.colours.0))
        .mix(w.lit(linear(class.colours.1)), w.rand(ScalarType::Float))
        * w.lit(glint);
    vec![
        Box::new(position),
        Box::new(SetAttributeModifier::new(
            Attribute::VELOCITY,
            velocity.expr(),
        )),
        Box::new(SetAttributeModifier::new(Attribute::F32_0, size.expr())),
        Box::new(SetAttributeModifier::new(
            Attribute::SIZE,
            w.attr(Attribute::F32_0).expr(),
        )),
        Box::new(SetAttributeModifier::new(
            Attribute::HDR_COLOR,
            rgb.vec4_xyz_w(w.lit(1.0)).expr(),
        )),
        Box::new(SetAttributeModifier::new(Attribute::AGE, w.lit(0.0).expr())),
        Box::new(SetAttributeModifier::new(
            Attribute::LIFETIME,
            uniform(w, class.lifetime).expr(),
        )),
    ]
}

/// Dust: linear drag, a small rise, size `F32_0 * mix(1, grow, age / lifetime)`.
fn dust_update(w: &ExprWriter, config: &VfxConfig) -> Vec<BoxedModifier> {
    let d = &config.dust;
    let life = w.attr(Attribute::AGE) / w.attr(Attribute::LIFETIME);
    let size = w.attr(Attribute::F32_0) * w.lit(1.0).mix(w.lit(d.grow), life);
    vec![
        Box::new(LinearDragModifier::new(w.lit(d.particles.drag).expr())),
        Box::new(AccelModifier::new(
            w.lit(Vec3::new(0.0, d.rise, 0.0)).expr(),
        )),
        Box::new(SetAttributeModifier::new(Attribute::SIZE, size.expr())),
    ]
}

/// Chips and shards: gravity, linear drag, removed below `kill_below`.
fn falling_update(w: &ExprWriter, class: &ClassConfig, kill_below: f32) -> Vec<BoxedModifier> {
    let g = structure::G as f32;
    vec![
        Box::new(AccelModifier::new(w.lit(Vec3::new(0.0, -g, 0.0)).expr())),
        Box::new(LinearDragModifier::new(w.lit(class.drag).expr())),
        Box::new(
            KillAabbModifier::new(
                w.lit(Vec3::new(0.0, kill_below - KILL_BOX_HALF, 0.0))
                    .expr(),
                w.lit(Vec3::splat(KILL_BOX_HALF)).expr(),
            )
            .with_kill_inside(true),
        ),
    ]
}

/// Dust: soft-edged disc billboards whose alpha fades in to `alpha` and out to 0.
fn dust_render(config: &VfxConfig) -> Vec<Box<dyn RenderModifier>> {
    let d = &config.dust;
    let gradient = Gradient::new()
        .with_key(0.0, Vec4::new(1.0, 1.0, 1.0, 0.0))
        .with_key(d.fade_in, Vec4::new(1.0, 1.0, 1.0, d.alpha))
        .with_key(1.0, Vec4::new(1.0, 1.0, 1.0, 0.0));
    vec![
        Box::new(ColorOverLifetimeModifier {
            gradient,
            blend: ColorBlendMode::Modulate,
            mask: ColorBlendMask::RGBA,
        }),
        Box::new(SoftDiscModifier {
            softness: d.softness,
        }),
    ]
}

/// A disc billboard whose alpha falls smoothly to 0 over the outer `softness` of its radius (0: a
/// hard edge); fragments outside the disc are discarded. hanabi's `RoundModifier` only discards,
/// which leaves hard-edged dust; this one shades the fragment from its UV, no texture.
#[derive(Debug, Clone, Copy, Reflect)]
pub struct SoftDiscModifier {
    pub softness: f32,
}

impl Modifier for SoftDiscModifier {
    fn context(&self) -> ModifierContext {
        ModifierContext::Render
    }

    fn as_render(&self) -> Option<&dyn RenderModifier> {
        Some(self)
    }

    fn as_render_mut(&mut self) -> Option<&mut dyn RenderModifier> {
        Some(self)
    }

    fn into_boxed_render(self: Box<Self>) -> Option<Box<dyn RenderModifier>> {
        Some(self)
    }

    fn attributes(&self) -> Cow<'_, [Attribute]> {
        Cow::Borrowed(&[])
    }

    fn boxed_clone(&self) -> BoxedModifier {
        Box::new(*self)
    }

    fn apply(&self, _module: &mut Module, context: &mut ShaderWriter) -> Result<(), ExprError> {
        Err(ExprError::InvalidModifierContext(
            context.modifier_context(),
            ModifierContext::Render,
            "",
        ))
    }
}

impl RenderModifier for SoftDiscModifier {
    fn apply_render(
        &self,
        _module: &mut Module,
        context: &mut RenderContext,
    ) -> Result<(), ExprError> {
        context.set_needs_uv();
        context.fragment_code += "let soft_disc_r = length(in.uv * 2.0 - vec2<f32>(1.0));
            if (soft_disc_r > 1.0) {
                discard;
            }
";
        if self.softness > 0.0 {
            context.fragment_code += &format!(
                "color.a *= 1.0 - smoothstep({:.6}, 1.0, soft_disc_r);
",
                1.0 - self.softness
            );
        }
        Ok(())
    }

    fn boxed_render_clone(&self) -> Box<dyn RenderModifier> {
        Box::new(*self)
    }

    fn as_modifier(&self) -> &dyn Modifier {
        self
    }
}

/// Chips and shards: oriented along their velocity.
fn along_velocity() -> Vec<Box<dyn RenderModifier>> {
    vec![Box::new(OrientModifier::new(OrientMode::AlongVelocity))]
}

/// Every effect: a one-shot burst that emits only when the driver resets its spawner.
pub fn spawner() -> SpawnerSettings {
    SpawnerSettings::once(0.0.into()).with_emit_on_start(false)
}

fn assemble(
    name: &str,
    capacity: u32,
    w: ExprWriter,
    init: Vec<BoxedModifier>,
    update: Vec<BoxedModifier>,
    render: Vec<Box<dyn RenderModifier>>,
    alpha_mode: bevy_hanabi::AlphaMode,
) -> EffectAsset {
    let mut asset = EffectAsset::new(capacity, spawner(), w.finish())
        .with_name(name)
        .with_simulation_condition(SimulationCondition::WhenVisible)
        .with_simulation_space(SimulationSpace::Global)
        .with_alpha_mode(alpha_mode);
    for m in init {
        asset = asset.add_modifier(ModifierContext::Init, m);
    }
    for m in update {
        asset = asset.add_modifier(ModifierContext::Update, m);
    }
    for m in render {
        asset = asset.add_render_modifier(m);
    }
    asset
}

pub fn dust_effect(config: &VfxConfig) -> EffectAsset {
    let w = ExprWriter::new();
    let class = &config.dust.particles;
    let init = init_modifiers(&w, add_props(&w), class, 1.0);
    let update = dust_update(&w, config);
    let render = dust_render(config);
    let alpha = bevy_hanabi::AlphaMode::Blend;
    assemble(
        "collapse_dust",
        class.capacity,
        w,
        init,
        update,
        render,
        alpha,
    )
}

pub fn chips_effect(config: &VfxConfig) -> EffectAsset {
    let w = ExprWriter::new();
    let class = &config.chips;
    let init = init_modifiers(&w, add_props(&w), class, 1.0);
    let update = falling_update(&w, class, config.kill_below);
    let alpha = bevy_hanabi::AlphaMode::Opaque;
    assemble(
        "collapse_chips",
        class.capacity,
        w,
        init,
        update,
        along_velocity(),
        alpha,
    )
}

pub fn shards_effect(config: &VfxConfig) -> EffectAsset {
    let w = ExprWriter::new();
    let class = &config.shards.particles;
    let init = init_modifiers(&w, add_props(&w), class, config.shards.glint);
    let update = falling_update(&w, class, config.kill_below);
    let alpha = bevy_hanabi::AlphaMode::Opaque;
    assemble(
        "collapse_shards",
        class.capacity,
        w,
        init,
        update,
        along_velocity(),
        alpha,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::tests::shipped;

    fn names<'a>(list: impl Iterator<Item = &'a dyn Modifier>) -> Vec<String> {
        list.map(|m| m.reflect_short_type_path().to_string())
            .collect()
    }

    #[test]
    fn effects_build_with_the_expected_modifiers() {
        let config: VfxConfig = shipped("game/vfx.ron");
        let falling = ["AccelModifier", "LinearDragModifier", "KillAabbModifier"];
        for (asset, update, render) in [
            (
                dust_effect(&config),
                &[
                    "LinearDragModifier",
                    "AccelModifier",
                    "SetAttributeModifier",
                ][..],
                &["ColorOverLifetimeModifier", "SoftDiscModifier"][..],
            ),
            (chips_effect(&config), &falling[..], &["OrientModifier"][..]),
            (
                shards_effect(&config),
                &falling[..],
                &["OrientModifier"][..],
            ),
        ] {
            assert_eq!(names(asset.update_modifiers()), update, "{}", asset.name);
            assert_eq!(
                names(asset.render_modifiers().map(|m| m.as_modifier())),
                render,
                "{}",
                asset.name
            );
            let init = names(asset.init_modifiers());
            assert_eq!(init[0], "SetPositionSphereModifier", "{}", asset.name);
            assert_eq!(init.len(), 7, "{}", asset.name);
            let all = names(asset.modifiers());
            assert!(
                !all.iter().any(|n| n == "SizeOverLifetimeModifier"),
                "{}: {all:?}",
                asset.name
            );
            // Every activation property is declared by the module.
            let props: Vec<&str> = asset.properties().iter().map(|p| p.name()).collect();
            for name in [ORIGIN, DIRECTION, EXTENT, SPEED, SCALE] {
                assert!(props.contains(&name), "{}: {props:?}", asset.name);
            }
        }
    }
}
