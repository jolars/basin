//! Feasible candidate construction in Coleman–Li scaled coordinates.

// Candidate-selection bounds and the radius policy follow SciPy 1.16.2
// (scipy/optimize/_lsq/{trf,common}.py), distributed under these terms.
// Copyright (c) 2001-2002 Enthought, Inc. 2003, SciPy Developers.
// All rights reserved.
//
// Redistribution and use in source and binary forms, with or without
// modification, are permitted provided that the following conditions
// are met:
//
// 1. Redistributions of source code must retain the above copyright
//    notice, this list of conditions and the following disclaimer.
//
// 2. Redistributions in binary form must reproduce the above
//    copyright notice, this list of conditions and the following
//    disclaimer in the documentation and/or other materials provided
//    with the distribution.
//
// 3. Neither the name of the copyright holder nor the names of its
//    contributors may be used to endorse or promote products derived
//    from this software without specific prior written permission.
//
// THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS
// "AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT
// LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR
// A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT
// OWNER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL,
// SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT
// LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE,
// DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY
// THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
// (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
// OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

use crate::core::math::{Scalar, dense_svd::norm};

pub(super) fn number<F: Scalar>(x: f64) -> F {
    F::from_f64(x).unwrap()
}

pub(super) fn dot<F: Scalar>(a: &[F], b: &[F]) -> F {
    a.iter().zip(b).map(|(&x, &y)| x * y).sum()
}

/// Keep the boundary repair separate from BoundedLevenbergMarquardt's projection, whose
/// behavior is part of its Basin 1.x contract.
pub(super) fn interior<F: Scalar>(
    mut x: F,
    lo: F,
    hi: F,
    initial: bool,
) -> Option<F> {
    if lo == hi {
        return Some(lo);
    }
    if !x.is_finite() {
        return None;
    }
    let tiny = F::min_positive_value() * F::epsilon();
    let offset = |b: F| {
        if initial {
            number::<F>(1e-10).max(F::epsilon()) * b.abs().max(F::one())
        } else {
            (F::epsilon() * b.abs()).max(tiny)
        }
    };
    if lo.is_finite() && (x <= lo || (initial && x - lo <= offset(lo))) {
        x = lo + offset(lo);
    }
    if hi.is_finite() && (x >= hi || (initial && hi - x <= offset(hi))) {
        x = hi - offset(hi);
    }
    if !(x > lo && x < hi) && lo.is_finite() && hi.is_finite() {
        x = lo * number(0.5) + hi * number(0.5);
        // Halving subnormal endpoints can lose their only interior value.
        if !(x > lo && x < hi) {
            x = lo + (hi - lo) * number(0.5);
        }
    }
    (x.is_finite() && x > lo && x < hi).then_some(x)
}

#[derive(Clone, Copy, Debug)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub(super) struct FreeCoordinate<F> {
    pub index: usize,
    pub lower: F,
    pub upper: F,
}

fn stride<F: Scalar>(
    x: &[F],
    p: &[F],
    d: &[F],
    free: &[FreeCoordinate<F>],
) -> F {
    (0..x.len())
        .map(|i| {
            let displacement = p[i] * d[i];
            if displacement > F::zero() {
                (free[i].upper - x[i]) / displacement
            } else if displacement < F::zero() {
                (free[i].lower - x[i]) / displacement
            } else {
                F::infinity()
            }
        })
        .fold(F::infinity(), F::min)
}

fn sphere_stride<F: Scalar>(base: &[F], direction: &[F], radius: F) -> F {
    let length = norm(direction);
    if length == F::zero() {
        return F::zero();
    }
    let b: F = base
        .iter()
        .zip(direction)
        .map(|(&x, &p)| (x / radius) * (p / length))
        .sum();
    let c = ((norm(base) / radius).powi(2) - F::one()).min(F::zero());
    let root = (b * b - c).sqrt();
    let t = if b > F::zero() {
        -c / (b + root)
    } else {
        -b + root
    };
    t * (radius / length)
}

#[derive(Clone, Debug, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub(super) struct Model<F> {
    pub j: Vec<F>,
    // Consecutive blocks for the scaled gradient, curvature, coordinate
    // scale, and unscaled gradient.
    pub coefficients: Vec<F>,
}

#[derive(Debug, PartialEq, Eq)]
pub(super) enum Kind {
    TrustRegion,
    Reflected,
    Gradient,
}

impl<F: Scalar> Model<F> {
    pub fn coefficients(&self) -> (&[F], &[F], &[F]) {
        let n = self.coefficients.len() / 4;
        let (g, rest) = self.coefficients.split_at(n);
        let (c, rest) = rest.split_at(n);
        let (d, _) = rest.split_at(n);
        (g, c, d)
    }

    pub fn raw_gradient(&self) -> &[F] {
        &self.coefficients[3 * (self.coefficients.len() / 4)..]
    }

    pub fn value(&self, p: &[F]) -> F {
        let quadratic: F = self
            .j
            .chunks_exact(p.len())
            .map(|row| {
                let value = dot(row, p);
                value * value
            })
            .sum();
        let (g, c, _) = self.coefficients();
        dot(g, p)
            + number::<F>(0.5)
                * (quadratic
                    + c.iter().zip(p).map(|(&c, &p)| c * p * p).sum::<F>())
    }

    fn minimize_line(
        &self,
        base: &[F],
        direction: &[F],
        lower: F,
        upper: F,
    ) -> Option<Vec<F>> {
        if !upper.is_finite() || lower > upper || lower < F::zero() {
            return None;
        }
        let (mut length_squared, mut cross) = (F::zero(), F::zero());
        for row in self.j.chunks_exact(base.len()) {
            let jd = dot(row, direction);
            length_squared = length_squared + jd * jd;
            cross = cross + dot(row, base) * jd;
        }
        let (g, c, _) = self.coefficients();
        let a = length_squared
            + c.iter().zip(direction).map(|(&c, &d)| c * d * d).sum::<F>();
        let b = dot(g, direction)
            + cross
            + (0..base.len())
                .map(|i| c[i] * base[i] * direction[i])
                .sum::<F>();
        if !a.is_finite() || !b.is_finite() {
            return None;
        }
        let t = if a > F::zero() {
            (-b / a).max(lower).min(upper)
        } else if b < F::zero() {
            upper
        } else {
            lower
        };
        Some(
            base.iter()
                .zip(direction)
                .map(|(&x, &p)| x + t * p)
                .collect(),
        )
    }

    pub fn select(
        &self,
        x: &[F],
        free: &[FreeCoordinate<F>],
        p: &mut [F],
        radius: F,
        theta: F,
    ) -> Kind {
        let (g, _, d) = self.coefficients();
        let to_bound = stride(x, p, d, free);
        if to_bound >= F::one() {
            return Kind::TrustRegion;
        }
        let on_sphere: Vec<F> = p.iter().map(|&p| p * to_bound).collect();
        let mut on_bound = Vec::with_capacity(x.len());
        for i in 0..x.len() {
            let displacement = p[i] * d[i];
            let FreeCoordinate { lower, upper, .. } = free[i];
            let hit = if displacement > F::zero() {
                (upper - x[i]) / displacement == to_bound
            } else if displacement < F::zero() {
                (lower - x[i]) / displacement == to_bound
            } else {
                false
            };
            if hit {
                p[i] = -p[i];
                on_bound.push(if displacement > F::zero() {
                    upper
                } else {
                    lower
                });
            } else {
                on_bound.push(
                    (x[i] + displacement * to_bound).max(lower).min(upper),
                );
            }
        }
        let r_bound = stride(&on_bound, p, d, free);
        let r_sphere = sphere_stride(&on_sphere, p, radius);
        let r_limit = r_bound.min(r_sphere);
        let mut best: Vec<F> = on_sphere.iter().map(|&p| theta * p).collect();
        let mut kind = Kind::TrustRegion;
        let mut best_value = self.value(&best);
        if r_limit > F::zero() {
            let lower = (F::one() - theta) * to_bound / r_limit;
            let upper = if r_bound <= r_sphere {
                theta * r_bound
            } else {
                r_sphere
            };
            if let Some(candidate) =
                self.minimize_line(&on_sphere, p, lower, upper)
            {
                let value = self.value(&candidate);
                if value < best_value {
                    best = candidate;
                    best_value = value;
                    kind = Kind::Reflected;
                }
            }
        }
        let gradient: Vec<F> = g.iter().map(|&g| -g).collect();
        let g_bound = stride(x, &gradient, d, free);
        let g_sphere = radius / norm(&gradient);
        let limit = if g_bound < g_sphere {
            theta * g_bound
        } else {
            g_sphere
        };
        if let Some(candidate) = self.minimize_line(
            &vec![F::zero(); x.len()],
            &gradient,
            F::zero(),
            limit,
        ) {
            if self.value(&candidate) < best_value {
                best = candidate;
                kind = Kind::Gradient;
            }
        }
        p.copy_from_slice(&best);
        kind
    }
}

pub(super) fn update_radius<F: Scalar>(radius: F, step_norm: F, ratio: F) -> F {
    if ratio < number(0.25) {
        number::<F>(0.25) * step_norm
    } else if ratio > number(0.75) && step_norm > number::<F>(0.95) * radius {
        number::<F>(2.0) * radius
    } else {
        radius
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn all_three_candidates_match_scipy() {
        for line in include_str!(
            "../../../tests/fixtures/trust_region_reflective_steps.tsv"
        )
        .lines()
        .filter(|s| !s.starts_with('#'))
        {
            let fields: Vec<_> = line.split('|').collect();
            let values = |i: usize| -> Vec<f64> {
                fields[i].split(',').map(|s| s.parse().unwrap()).collect()
            };
            let model = Model {
                j: values(1),
                coefficients: [
                    values(2),
                    values(3),
                    vec![1.0; 2],
                    vec![0.0; 2],
                ]
                .concat(),
            };
            let mut step = values(4);
            let free: [_; 2] = std::array::from_fn(|index| FreeCoordinate {
                index,
                lower: -0.25,
                upper: 0.25,
            });
            let kind = model.select(&[0.0; 2], &free, &mut step, 2.0, 0.995);
            assert_eq!(format!("{kind:?}"), fields[0]);
            for (got, want) in step.iter().zip(values(5)) {
                assert!((got - want).abs() < 1e-12);
            }
            assert!(
                (-model.value(&step) - fields[6].parse::<f64>().unwrap()).abs()
                    < 1e-12
            );
            assert!(step.iter().all(|x| x.abs() < 0.25));
        }
    }

    #[test]
    fn simultaneous_bound_hits_stay_feasible() {
        let model = Model {
            j: vec![1.0, 0.0, 0.0, 1.0],
            coefficients: vec![-10.0, -10.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0],
        };
        let free: [_; 2] = std::array::from_fn(|index| FreeCoordinate {
            index,
            lower: -1.0,
            upper: 0.1,
        });
        let mut p = [1.0; 2];
        model.select(&[0.0; 2], &free, &mut p, 2.0, 0.995);
        assert!(p.iter().all(|&p| p > -1.0 && p < 0.1));
        assert!(model.value(&p) < 0.0);
    }
    #[test]
    fn radius_and_interior_repair() {
        assert_eq!(update_radius(1.0, 0.8, 0.1), 0.2);
        assert_eq!(update_radius(1.0, 0.98, 0.9), 2.0);
        assert_eq!(update_radius(1.0, 0.5, 0.9), 1.0);
        assert!(interior(1.0_f32, 1.0, 2.0, true).unwrap() > 1.0);
        assert!(
            interior(1.0, 1.0, f64::from_bits(1.0_f64.to_bits() + 1), false)
                .is_none()
        );
        assert!(
            interior(1.0, 1.0, f64::from_bits(1.0_f64.to_bits() + 2), false)
                .is_some()
        );
    }
}
