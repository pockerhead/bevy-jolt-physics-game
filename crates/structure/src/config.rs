//! Structure configuration: the strict RON schema of `assets/world/structure.ron`.
//!
//! Tuning lives in the RON file; only unit and safety laws are `const` here.

use crate::StructureError;
use serde::Deserialize;

/// Gravity, m/s² (unit law).
pub const G: f64 = 9.81;
/// Floor of `static_margin`, measured in `docs/research/destruction-spike.md` §2.1, Conclusion 3.
pub const MIN_STATIC_MARGIN: f32 = 5.0;

/// Block material (closed GDD set, a law).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize)]
pub enum Material {
    Concrete,
    Steel,
    Glass,
}

/// Facade interface material between a facade block and its host column.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize)]
pub enum Joint {
    Mortar,
    GlazingSealant,
}

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MaterialData {
    pub density_kg_m3: f32,
    pub failure_strength_pa: f32,
    /// Coulomb friction of the block surface; Jolt combines two bodies with `sqrt(f1·f2)`.
    pub friction: f32,
}

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MaterialTable {
    pub concrete: MaterialData,
    pub steel: MaterialData,
    pub glass: MaterialData,
}

impl MaterialTable {
    pub fn get(&self, material: Material) -> &MaterialData {
        match material {
            Material::Concrete => &self.concrete,
            Material::Steel => &self.steel,
            Material::Glass => &self.glass,
        }
    }
}

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct JointData {
    pub strength_pa: f32,
}

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct JointTable {
    pub mortar: JointData,
    pub glazing_sealant: JointData,
}

impl JointTable {
    pub fn get(&self, joint: Joint) -> &JointData {
        match joint {
            Joint::Mortar => &self.mortar,
            Joint::GlazingSealant => &self.glazing_sealant,
        }
    }
}

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ColumnConfig {
    pub width: f32,
    pub material: Material,
}

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SlabConfig {
    pub thickness: f32,
    pub material: Material,
}

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FacadeConfig {
    pub thickness: f32,
    pub sill_height: f32,
    pub panel_material: Material,
    pub window_material: Material,
    pub panel_joint: Joint,
    pub window_joint: Joint,
}

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct StructureConfig {
    /// Clearance between neighbouring blocks, m.
    pub gap: f32,
    /// Slack on the gap when deciding that two faces touch, m.
    pub contact_tolerance: f32,
    /// Smallest overlap of two faces that counts as a contact, m.
    pub min_contact_overlap: f32,
    /// Target column spacing, m; the grid snaps to the footprint.
    pub bay_span: f32,
    /// Global calibration factor on material bond strength.
    pub strength_scale: f32,
    /// Bond force floor as a multiple of its static load (>= `MIN_STATIC_MARGIN`).
    pub static_margin: f32,
    pub column: ColumnConfig,
    pub slab: SlabConfig,
    pub facade: Option<FacadeConfig>,
    pub materials: MaterialTable,
    pub joints: JointTable,
}

fn reject(field: &str, rule: &str, value: f32) -> StructureError {
    StructureError::Config(format!("{field} must be {rule}, got {value}"))
}

fn finite(field: &str, value: f32) -> Result<f32, StructureError> {
    if value.is_finite() {
        Ok(value)
    } else {
        Err(reject(field, "finite", value))
    }
}

fn positive(field: &str, value: f32) -> Result<(), StructureError> {
    if finite(field, value)? > 0.0 {
        Ok(())
    } else {
        Err(reject(field, "> 0", value))
    }
}

impl StructureConfig {
    /// Parses and validates a structure config (strict: unknown fields are rejected).
    pub fn from_ron_str(text: &str) -> Result<Self, StructureError> {
        let config: Self =
            ron::from_str(text).map_err(|e| StructureError::Config(format!("parse: {e}")))?;
        config.validate()?;
        Ok(config)
    }

    pub fn validate(&self) -> Result<(), StructureError> {
        positive("gap", self.gap)?;
        positive("bay_span", self.bay_span)?;
        positive("strength_scale", self.strength_scale)?;
        positive("column.width", self.column.width)?;
        positive("slab.thickness", self.slab.thickness)?;
        let tolerance = finite("contact_tolerance", self.contact_tolerance)?;
        if tolerance < 0.0 || tolerance >= self.gap {
            return Err(reject("contact_tolerance", "in [0, gap)", tolerance));
        }
        positive("min_contact_overlap", self.min_contact_overlap)?;
        let margin = finite("static_margin", self.static_margin)?;
        if margin < MIN_STATIC_MARGIN {
            return Err(reject("static_margin", ">= MIN_STATIC_MARGIN (5)", margin));
        }
        for (name, data) in [
            ("concrete", &self.materials.concrete),
            ("steel", &self.materials.steel),
            ("glass", &self.materials.glass),
        ] {
            positive(
                &format!("materials.{name}.density_kg_m3"),
                data.density_kg_m3,
            )?;
            positive(
                &format!("materials.{name}.failure_strength_pa"),
                data.failure_strength_pa,
            )?;
            let field = format!("materials.{name}.friction");
            if finite(&field, data.friction)? < 0.0 {
                return Err(reject(&field, ">= 0", data.friction));
            }
        }
        for (name, data) in [
            ("mortar", &self.joints.mortar),
            ("glazing_sealant", &self.joints.glazing_sealant),
        ] {
            positive(&format!("joints.{name}.strength_pa"), data.strength_pa)?;
        }
        if let Some(facade) = &self.facade {
            positive("facade.thickness", facade.thickness)?;
            positive("facade.sill_height", facade.sill_height)?;
            if facade.thickness > self.column.width {
                return Err(reject(
                    "facade.thickness",
                    "<= column.width",
                    facade.thickness,
                ));
            }
            if facade.thickness < self.min_contact_overlap {
                return Err(reject(
                    "facade.thickness",
                    ">= min_contact_overlap",
                    facade.thickness,
                ));
            }
            if facade.sill_height < self.min_contact_overlap {
                return Err(reject(
                    "facade.sill_height",
                    ">= min_contact_overlap",
                    facade.sill_height,
                ));
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const PATH: &str = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../assets/world/structure.ron"
    );

    fn shipped_text() -> String {
        std::fs::read_to_string(PATH)
            .unwrap_or_else(|e| panic!("GATE BROKEN: cannot read {PATH}: {e}"))
    }

    fn shipped() -> StructureConfig {
        StructureConfig::from_ron_str(&shipped_text())
            .unwrap_or_else(|e| panic!("GATE BROKEN: {PATH}: {e}"))
    }

    fn rejects(config: &StructureConfig, field: &str) {
        match config.validate() {
            Err(StructureError::Config(msg)) => {
                assert!(msg.contains(field), "{field}: unexpected message {msg:?}")
            }
            other => panic!("{field}: expected a config rejection, got {other:?}"),
        }
    }

    #[test]
    fn shipped_config_parses_and_validates() {
        let c = shipped();
        assert!(c.facade.is_some());
        assert_eq!(c.static_margin, 5.0);
        assert_eq!(c.materials.get(Material::Glass).density_kg_m3, 2500.0);
        assert_eq!(c.joints.get(Joint::Mortar).strength_pa, 1.65e6);
    }

    #[test]
    fn each_rule_rejects_with_field_name() {
        type Mutation = (&'static str, fn(&mut StructureConfig));
        let cases: &[Mutation] = &[
            ("gap", |c| c.gap = 0.0),
            ("gap", |c| c.gap = f32::NAN),
            ("bay_span", |c| c.bay_span = -1.0),
            ("strength_scale", |c| c.strength_scale = 0.0),
            ("column.width", |c| c.column.width = 0.0),
            ("slab.thickness", |c| c.slab.thickness = f32::INFINITY),
            ("contact_tolerance", |c| c.contact_tolerance = -0.001),
            ("contact_tolerance", |c| c.contact_tolerance = c.gap),
            ("min_contact_overlap", |c| c.min_contact_overlap = 0.0),
            ("static_margin", |c| c.static_margin = 4.0),
            ("static_margin", |c| c.static_margin = f32::NAN),
            ("materials.concrete.density_kg_m3", |c| {
                c.materials.concrete.density_kg_m3 = 0.0
            }),
            ("materials.steel.failure_strength_pa", |c| {
                c.materials.steel.failure_strength_pa = -1.0
            }),
            ("materials.glass.density_kg_m3", |c| {
                c.materials.glass.density_kg_m3 = f32::NAN
            }),
            ("materials.concrete.friction", |c| {
                c.materials.concrete.friction = -0.1
            }),
            ("materials.glass.friction", |c| {
                c.materials.glass.friction = f32::NAN
            }),
            ("joints.mortar.strength_pa", |c| {
                c.joints.mortar.strength_pa = 0.0
            }),
            ("joints.glazing_sealant.strength_pa", |c| {
                c.joints.glazing_sealant.strength_pa = f32::NEG_INFINITY
            }),
            ("facade.thickness", |c| {
                c.facade.as_mut().unwrap().thickness = 0.0
            }),
            ("facade.sill_height", |c| {
                c.facade.as_mut().unwrap().sill_height = -0.5
            }),
            ("facade.thickness", |c| {
                c.facade.as_mut().unwrap().thickness = c.column.width + 0.01
            }),
            ("facade.thickness", |c| {
                c.facade.as_mut().unwrap().thickness = c.min_contact_overlap / 2.0
            }),
            ("facade.sill_height", |c| {
                c.facade.as_mut().unwrap().sill_height = c.min_contact_overlap / 2.0
            }),
        ];
        for (field, mutate) in cases {
            let mut c = shipped();
            mutate(&mut c);
            rejects(&c, field);
        }
    }

    #[test]
    fn static_margin_below_law_rejected() {
        let mut c = shipped();
        c.static_margin = 4.0;
        rejects(&c, "static_margin");
        let text = shipped_text().replacen("static_margin: 5.0", "static_margin: 4.0", 1);
        assert_ne!(
            text,
            shipped_text(),
            "GATE BROKEN: static_margin line not found"
        );
        assert!(StructureConfig::from_ron_str(&text).is_err());
    }

    /// The law is `>= 5.0`: a value just below it fails, the law itself passes.
    #[test]
    fn static_margin_boundary_pinned() {
        let mut c = shipped();
        c.static_margin = 4.99;
        rejects(&c, "static_margin");
        c.static_margin = 5.0;
        assert!(c.validate().is_ok(), "static_margin 5.0 must validate");
    }

    fn assert_unknown_rejected(text: String, key: &str) {
        match StructureConfig::from_ron_str(&text) {
            Err(StructureError::Config(msg)) => {
                assert!(msg.contains(key), "unexpected error for {key}: {msg}")
            }
            other => panic!("{key} must be rejected, got {other:?}"),
        }
    }

    fn inject(anchor: &str, insert: &str) -> String {
        let text = shipped_text();
        let at = text
            .find(anchor)
            .unwrap_or_else(|| panic!("GATE BROKEN: {anchor:?} not found in {PATH}"))
            + anchor.len();
        let mut out = text;
        out.insert_str(at, insert);
        out
    }

    #[test]
    fn unknown_fields_rejected_at_every_level() {
        let text = shipped_text();
        let close = text
            .rfind(')')
            .unwrap_or_else(|| panic!("GATE BROKEN: {PATH} has no root ')'"));
        let mut root = text;
        root.insert_str(close, "unknown_root_key: 0,\n");
        assert_unknown_rejected(root, "unknown_root_key");
        assert_unknown_rejected(
            inject("concrete: (", "unknown_material_key: 1.0, "),
            "unknown_material_key",
        );
        assert_unknown_rejected(
            inject("facade: Some((", "unknown_facade_key: 1.0, "),
            "unknown_facade_key",
        );
    }
}
