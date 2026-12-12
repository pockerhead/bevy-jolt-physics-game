use crate::{Block, CityParams, District, DistrictKind, RoadGraph, Vec2, rng};

pub(crate) fn assign(
    seed: u64,
    params: &CityParams,
    roads: &RoadGraph,
    blocks: &mut [Block],
) -> Vec<District> {
    let n = params.districts.grid as usize;
    let cell = params.size / n as f32;
    let mut districts = Vec::with_capacity(n * n);
    let weights = &params.districts.weights;
    let sum = weights.commercial + weights.residential + weights.industrial;
    for i in 0..n {
        for j in 0..n {
            let center = i == n / 2 && j == n / 2;
            let mut r = rng::stream(seed, rng::DISTRICTS, (i * n + j) as u64);
            let point = if center {
                Vec2::ZERO
            } else {
                Vec2::new(
                    -params.size / 2.0
                        + (i as f32 + 0.5) * cell
                        + rng::range_f32(
                            &mut r,
                            -params.districts.seed_jitter * cell,
                            params.districts.seed_jitter * cell,
                        ),
                    -params.size / 2.0
                        + (j as f32 + 0.5) * cell
                        + rng::range_f32(
                            &mut r,
                            -params.districts.seed_jitter * cell,
                            params.districts.seed_jitter * cell,
                        ),
                )
            };
            let roll = rng::unit_f32(&mut r) * sum;
            let kind = if center {
                DistrictKind::Downtown
            } else if roll < weights.commercial {
                DistrictKind::Commercial
            } else if roll < weights.commercial + weights.residential {
                DistrictKind::Residential
            } else {
                DistrictKind::Industrial
            };
            districts.push(District {
                kind,
                seed_point: point,
            });
        }
    }
    for block in blocks.iter_mut() {
        let point = crate::geom::centroid(
            &block
                .nodes
                .iter()
                .map(|&id| roads.nodes[id as usize])
                .collect::<Vec<_>>(),
        );
        block.district = districts
            .iter()
            .enumerate()
            .min_by(|a, b| {
                let da = (a.1.seed_point - point).length_squared();
                let db = (b.1.seed_point - point).length_squared();
                da.total_cmp(&db).then(a.0.cmp(&b.0))
            })
            .unwrap()
            .0 as u32;
    }
    districts
}
