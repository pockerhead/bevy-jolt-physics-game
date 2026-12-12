//! What a cue fires: per effect class at most one activation, with its particle count, origin,
//! direction, radius, speed and size scale. Pure.

use super::config::{ClassConfig, KindScale, Range, VfxConfig};
use crate::destruction::{CollapseCue, CueKind};
use bevy::math::Vec3;
use structure::Material;

/// The three effect classes, each a pool of emitters.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum EffectClass {
    Dust,
    Chips,
    Shards,
}

impl EffectClass {
    pub const ALL: [EffectClass; 3] = [Self::Dust, Self::Chips, Self::Shards];

    pub fn index(self) -> usize {
        self as usize
    }
}

/// One emitter activation: `count` particles in a sphere of radius `extent` around `origin`,
/// launched at `speed` along `direction` (plus the class's isotropic spread), sizes times `scale`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Activation {
    pub class: EffectClass,
    pub count: u32,
    pub origin: Vec3,
    pub direction: Vec3,
    pub extent: f32,
    pub speed: f32,
    pub scale: f32,
}

pub fn kind_scale(kind: CueKind, config: &VfxConfig) -> &KindScale {
    let k = &config.kinds;
    match kind {
        CueKind::Break => &k.breaks,
        CueKind::Fragment => &k.fragments,
        CueKind::Separation => &k.separations,
        CueKind::Split => &k.splits,
        CueKind::Landing => &k.landings,
        CueKind::Impact => &k.impacts,
    }
}

pub fn class_config(class: EffectClass, config: &VfxConfig) -> &ClassConfig {
    match class {
        EffectClass::Dust => &config.dust.particles,
        EffectClass::Chips => &config.chips,
        EffectClass::Shards => &config.shards.particles,
    }
}

/// `log10(m / min) / log10(full / min)` clamped to `[0, 1]`; 0 for `m <= min`.
pub fn intensity(magnitude: f32, min: f32, full: f32) -> f32 {
    if magnitude <= min {
        return 0.0;
    }
    ((magnitude / min).log10() / (full / min).log10()).clamp(0.0, 1.0)
}

fn mix((lo, hi): Range, i: f32) -> f32 {
    lo + (hi - lo) * i
}

fn count((lo, hi): (u32, u32), i: f32) -> u32 {
    (lo as f32 + (hi - lo) as f32 * i).round() as u32
}

/// The activations of `cue`, indexed by `EffectClass::index`; a class with no particles is `None`.
pub fn activations(cue: &CollapseCue, config: &VfxConfig) -> [Option<Activation>; 3] {
    let scale = kind_scale(cue.kind, config);
    let i = intensity(cue.magnitude, scale.min, scale.full);
    let glass = cue.material == Material::Glass;
    EffectClass::ALL.map(|class| {
        let counts = match class {
            EffectClass::Dust => scale.dust,
            EffectClass::Chips if glass => return None,
            EffectClass::Chips => scale.chips,
            EffectClass::Shards if !glass => return None,
            EffectClass::Shards => scale.shards,
        };
        let n = count(counts, i);
        if n == 0 {
            return None;
        }
        let speed = if cue.kind == CueKind::Fragment {
            cue.speed
        } else {
            mix(class_config(class, config).speed, i)
        };
        Some(Activation {
            class,
            count: n,
            origin: cue.position,
            direction: cue.direction,
            extent: cue.extent,
            speed,
            scale: mix(scale.scale, i),
        })
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::tests::shipped;

    fn cue(kind: CueKind, material: Material, magnitude: f32) -> CollapseCue {
        CollapseCue {
            step: 1,
            kind,
            material,
            building: 7,
            key: 3,
            position: Vec3::new(1.0, 2.0, 3.0),
            direction: Vec3::X,
            speed: 4.5,
            magnitude,
            extent: 0.5,
        }
    }

    #[test]
    fn intensity_is_zero_at_min_one_at_full_and_monotone() {
        assert_eq!(intensity(10.0, 10.0, 1000.0), 0.0);
        assert_eq!(intensity(1.0, 10.0, 1000.0), 0.0);
        assert!((intensity(1000.0, 10.0, 1000.0) - 1.0).abs() < 1e-6);
        assert_eq!(intensity(1e9, 10.0, 1000.0), 1.0);
        assert!((intensity(100.0, 10.0, 1000.0) - 0.5).abs() < 1e-6);
        let mut last = 0.0;
        for k in 0..200 {
            let m = 10.0 * 1.05f32.powi(k);
            let i = intensity(m, 10.0, 1000.0);
            assert!(i >= last, "not monotone at {m}: {i} < {last}");
            last = i;
        }
    }

    #[test]
    fn glass_fires_shards_and_no_chips_others_the_reverse() {
        let config: VfxConfig = shipped("game/vfx.ron");
        for kind in CueKind::ALL {
            let full = kind_scale(kind, &config).full;
            let glass = activations(&cue(kind, Material::Glass, full), &config);
            assert!(glass[EffectClass::Chips.index()].is_none(), "{kind:?}");
            assert!(glass[EffectClass::Shards.index()].is_some(), "{kind:?}");
            let concrete = activations(&cue(kind, Material::Concrete, full), &config);
            assert!(concrete[EffectClass::Chips.index()].is_some(), "{kind:?}");
            assert!(concrete[EffectClass::Shards.index()].is_none(), "{kind:?}");
        }
    }

    #[test]
    fn counts_stay_within_the_kind_ranges() {
        let config: VfxConfig = shipped("game/vfx.ron");
        for kind in CueKind::ALL {
            let s = *kind_scale(kind, &config);
            for f in [0.0f32, 0.5, 1.0, 1.7, 10.0, 1e6] {
                for material in [Material::Concrete, Material::Glass] {
                    let a = activations(&cue(kind, material, s.min * f.max(1e-3)), &config);
                    for (class, range) in [
                        (EffectClass::Dust, s.dust),
                        (EffectClass::Chips, s.chips),
                        (EffectClass::Shards, s.shards),
                    ] {
                        if let Some(a) = a[class.index()] {
                            assert!(
                                (range.0..=range.1).contains(&a.count),
                                "{kind:?} {class:?} x{f}: {} outside {range:?}",
                                a.count
                            );
                            assert!(a.scale >= s.scale.0 && a.scale <= s.scale.1);
                            assert_eq!(a.origin, Vec3::new(1.0, 2.0, 3.0));
                        }
                    }
                }
            }
            let at_full = activations(&cue(kind, Material::Concrete, s.full), &config);
            assert_eq!(at_full[0].map(|a| a.count), Some(s.dust.1), "{kind:?}");
        }
    }

    #[test]
    fn fragment_cues_bring_their_launch_speed() {
        let config: VfxConfig = shipped("game/vfx.ron");
        let a = activations(&cue(CueKind::Fragment, Material::Concrete, 1e4), &config);
        assert_eq!(a[0].unwrap().speed, 4.5);
        let b = activations(&cue(CueKind::Break, Material::Concrete, 1.0), &config);
        assert_eq!(b[0].unwrap().speed, config.dust.particles.speed.0);
    }
}
