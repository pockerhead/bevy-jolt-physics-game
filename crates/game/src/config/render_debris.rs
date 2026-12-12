//! The vertex tint that renders a fragment piece's cut faces in `render.ron`
//! `palette.fragment_cut` on its block's own material, and the palette check it needs.

use super::{Palette, Rgb};
use bevy::color::{Color, LinearRgba};

fn linear((r, g, b): Rgb) -> LinearRgba {
    Color::srgb(r, g, b).to_linear()
}

/// Vertex colour of the cut faces of a piece of base colour `base`: `cut / base` per channel in
/// linear space (alpha 1). StandardMaterial multiplies it into the base colour, so the cut faces
/// render in `cut`.
pub fn cut_tint(cut: Rgb, base: Rgb) -> [f32; 4] {
    let (c, b) = (linear(cut), linear(base));
    [c.red / b.red, c.green / b.green, c.blue / b.blue, 1.0]
}

/// Every block base colour is > 0 in each linear channel: the cut tint divides by it.
pub(crate) fn validate_tint_bases(p: &Palette) -> Result<(), String> {
    for (field, c) in [
        ("palette.concrete", p.concrete),
        ("palette.steel", p.steel),
        ("palette.glass", p.glass),
    ] {
        let l = linear(c);
        for (channel, v) in [("r", l.red), ("g", l.green), ("b", l.blue)] {
            if v.is_nan() || v <= 0.0 {
                return Err(format!(
                    "{field}.{channel} must be > 0 in linear space (the cut-face tint divides by it), got {c:?}"
                ));
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::RenderConfig;
    use crate::config::tests::{expect_err, shipped};

    #[test]
    fn tint_sources_are_validated() {
        let base: RenderConfig = shipped("game/render.ron");
        base.validate().unwrap();
        type Edit = fn(&mut RenderConfig);
        let cases: [(&str, Edit); 4] = [
            ("palette.fragment_cut.b", |c| {
                c.palette.fragment_cut.2 = -0.1
            }),
            ("palette.concrete.r must be > 0 in linear", |c| {
                c.palette.concrete.0 = 0.0
            }),
            ("palette.steel.b must be > 0 in linear", |c| {
                c.palette.steel.2 = 0.0
            }),
            ("palette.glass.g must be > 0 in linear", |c| {
                c.palette.glass.1 = 0.0
            }),
        ];
        for (field, edit) in cases {
            let mut c = base.clone();
            edit(&mut c);
            expect_err(c.validate(), field);
        }
    }

    #[test]
    fn cut_tint_times_the_base_is_the_cut_colour() {
        let p = shipped::<RenderConfig>("game/render.ron").palette;
        for base in [p.concrete, p.steel, p.glass] {
            let tint = cut_tint(p.fragment_cut, base);
            let (b, c) = (linear(base), linear(p.fragment_cut));
            for (t, (b, c)) in
                tint[..3]
                    .iter()
                    .zip([(b.red, c.red), (b.green, c.green), (b.blue, c.blue)])
            {
                assert!((t * b - c).abs() <= 1e-6 * c.max(1.0), "{tint:?} {base:?}");
            }
            assert_eq!(tint[3], 1.0);
        }
    }
}
