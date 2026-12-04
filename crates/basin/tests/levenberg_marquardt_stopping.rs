//! LM stopping distinguishes convergence, numerical no-progress, and budgets.

use basin::{
    DenseMatrix, Executor, Jacobian, LevenbergMarquardt, LevenbergMarquardtQr,
    LmDamping, NativeConvergenceTest, Residual, State, TerminationCode,
};
use std::convert::Infallible;

#[path = "support/backend_aliases.rs"]
mod backend_aliases;

macro_rules! stopping_checks {
    ($module:ident, $scalar:ty, $tiny:expr, $vector:ty, $matrix:ty, $vector_new:expr, $matrix_new:expr, $solver:expr) => {
        mod $module {
            use super::*;

            struct Affine {
                scale: [$scalar; 2],
                target: [$scalar; 2],
            }


            impl basin::Constraints for Affine {
                type Set = basin::NoConstraints;
                fn constraints(
                    &self,
                ) -> <Self::Set as basin::ConstraintDescription>::Borrowed<'_> {
                    basin::ConstraintSet::new()
                }
            }
impl Residual for Affine {
                type Param = $vector;
                type Output = $vector;
                type Error = Infallible;

                fn residual(&self, x: &$vector) -> Result<$vector, Infallible> {
                    Ok(($vector_new)(&[
                        self.scale[0] * (x[0] - self.target[0]),
                        self.scale[1] * (x[1] - self.target[1]),
                    ]))
                }
            }

            impl Jacobian for Affine {
                type Jacobian = $matrix;

                fn jacobian(&self, _: &$vector) -> Result<$matrix, Infallible> {
                    Ok(($matrix_new)(&[self.scale[0], 0., 0., self.scale[1]]))
                }
            }

            #[test]
            fn progress_guard_checks_the_accepted_point_and_preserves_counts() {
                for damping in [LmDamping::Nielsen, LmDamping::TrustRegion] {
                    let run = |guard: Option<$scalar>, iterations| {
                        Executor::from_start(
                            Affine { scale: [1., 1.], target: [3., 0.] },
                            ($solver)
                                .with_damping(damping)
                                .with_absolute_gradient_infinity_tolerance(None)
                                .with_relative_trial_step_tolerance(1.)
                                .with_absolute_progress_gradient_tolerance(guard)
                                .with_trial_diagnostics(true),
                            ($vector_new)(&[1., 0.]),
                        ).max_iter(iterations).run_with_solver().unwrap()
                    };
                    let unguarded = run(None, 1);
                    let allowed = run(Some(0.01), 1);
                    assert_eq!(allowed.param(), unguarded.param());
                    assert_eq!(allowed.report.code(), TerminationCode::SolverConverged);
                    assert_eq!(allowed.iter(), 1);
                    assert_eq!(allowed.counts.residual_evals, 2);
                    assert_eq!(allowed.counts.jacobian_evals, 2);
                    let basin::Termination::Converged(convergence) = &allowed.report.termination else { panic!("expected guarded convergence") };
                    let criterion = &convergence.criteria()[0];
                    let basin::ConvergenceTest::Custom { key, .. } = &criterion.test else { panic!("expected compound predicate") };
                    assert_eq!(key, "lm.guarded_trial_step");
                    let basin::ConvergenceEvidence::Measurements(measurements) = &criterion.evidence else { panic!("expected compound operands") };
                    let gradient = measurements.iter().find(|m| m.name == "gradient_inf").unwrap().value;
                    assert!((gradient - (allowed.param()[0] - 3.).abs()).abs() <= 8. * <$scalar>::EPSILON);
                    assert!(measurements.iter().any(|m| m.name == "value_exponent"));
                    if damping == LmDamping::Nielsen {
                        // The first accepted point is still nonstationary.
                        let vetoed = run(Some(0.), 2);
                        assert_eq!(vetoed.report.code(), TerminationCode::MaxIter);
                        assert!(vetoed.param()[0] > unguarded.param()[0]);
                        assert_eq!(vetoed.counts.residual_evals, 3);
                        // The refreshed model is reused, not evaluated twice.
                        assert_eq!(vetoed.counts.jacobian_evals, 3);
                    }
                }
            }

            #[test]
            fn progress_guard_rejects_an_invalid_retained_gradient() {
                struct InvalidJacobian;

                impl basin::Constraints for InvalidJacobian {
                    type Set = basin::NoConstraints;
                    fn constraints(
                        &self,
                    ) -> <Self::Set as basin::ConstraintDescription>::Borrowed<'_> {
                        basin::ConstraintSet::new()
                    }
                }
impl Residual for InvalidJacobian {
                    type Param = $vector;
                    type Output = $vector;
                    type Error = Infallible;
                    fn residual(&self, x: &$vector) -> Result<$vector, Infallible> {
                        Ok(($vector_new)(&[x[0] - 2., x[1]]))
                    }
                }
                impl Jacobian for InvalidJacobian {
                    type Jacobian = $matrix;
                    fn jacobian(&self, x: &$vector) -> Result<$matrix, Infallible> {
                        let diagonal = if x[0] > 1. { <$scalar>::NAN } else { 1. };
                        Ok(($matrix_new)(&[diagonal, 0., 0., 1.]))
                    }
                }
                let result = Executor::from_start(
                    InvalidJacobian,
                    ($solver)
                        .with_damping(LmDamping::TrustRegion)
                        .with_absolute_gradient_infinity_tolerance(None)
                        .with_relative_trial_step_tolerance(10.)
                        .with_absolute_progress_gradient_tolerance(1.),
                    ($vector_new)(&[0., 0.]),
                ).max_iter(10).run().unwrap();
                assert!(matches!(result.report.termination, basin::Termination::Failed(_)));
                assert_eq!(result.state.counts().residual_evals, 2);
                assert_eq!(result.state.counts().jacobian_evals, 2);
                assert_eq!(result.iter(), 1);
                assert!(result.param()[0] > 1.);
            }

            #[test]
            fn failed_progress_guard_retains_the_no_progress_safeguard() {
                let result = Executor::from_start(
                    Affine { scale: [1., 1.], target: [2., 0.] },
                    ($solver)
                        .with_damping(LmDamping::Nielsen)
                        .with_absolute_gradient_infinity_tolerance(None)
                        .with_tau(1e30)
                        .with_relative_trial_step_tolerance(1.)
                        .with_absolute_progress_gradient_tolerance(0.)
                        .with_trial_diagnostics(true),
                    ($vector_new)(&[1., 0.]),
                ).max_iter(10).run_with_solver().unwrap();
                assert_eq!(result.report.code(), TerminationCode::NumericalNoProgress);
                assert_eq!(result.iter(), 0);
                assert_eq!(result.param()[0], 1.);
                assert_eq!(result.counts.residual_evals, 2);
                assert_eq!(result.counts.jacobian_evals, 1);
                let guard = basin::solver::least_squares_diagnostics::LeastSquaresDiagnostics::least_squares_observations(&result.solver)
                    .iter().flat_map(|o| &o.checks).find(|c| c.name == "progress_gradient").unwrap();
                assert_eq!(guard.passed, Some(false));
            }

            #[test]
            fn native_diagnostics_preserve_simultaneous_tests_and_stages() {
                use NativeConvergenceTest as Test;
                let result = Executor::from_start(
                    Affine { scale: [1., 1.], target: [1., 0.] },
                    ($solver)
                        .with_absolute_gradient_infinity_tolerance(0.)
                        .with_gradient_orthogonality_tolerance(0.)
                        .with_relative_trial_step_tolerance(1.),
                    ($vector_new)(&[1., 0.]),
                ).run_with_solver().unwrap();
                assert_eq!(result.native_convergence_tests(),
                    &[Test::AbsoluteGradient, Test::GradientOrthogonality]);
                assert_eq!(result.counts.residual_evals, 1);
                assert_eq!(result.counts.jacobian_evals, 1);

                let result = Executor::from_start(
                    Affine { scale: [1., 1.], target: [3., 0.] },
                    ($solver)
                        .with_damping(LmDamping::TrustRegion)
                        .with_absolute_gradient_infinity_tolerance(None)
                        .with_relative_model_reduction_tolerance(2.)
                        .with_relative_trial_step_tolerance(1.)
                        .with_relative_trust_radius_tolerance(2.),
                    ($vector_new)(&[1., 0.]),
                ).max_iter(1).run_with_solver().unwrap();
                assert_eq!(result.native_convergence_tests(), &[
                    Test::RelativeModelReduction,
                    Test::RelativeTrialStep,
                    Test::RelativeTrustRadius,
                ]);
                assert_eq!(result.counts.residual_evals, 2);
                assert_eq!(result.counts.jacobian_evals, 1);
                assert_eq!(result.iter(), 1);
                assert_eq!(result.report.stage, basin::TerminationStage::Step { completed: true });
                let basin::Termination::Converged(convergence) = &result.report.termination else { panic!("expected native report") };
                assert_eq!(convergence.criteria().len(), 3);
                let basin::ConvergenceEvidence::ModelReduction { actual, predicted, reference_cost, gain_ratio, tolerance } = convergence.criteria()[0].evidence else { panic!("expected model evidence") };
                assert_eq!(reference_cost, 2.);
                assert_eq!(actual, reference_cost - result.current_record().unwrap().cost.unwrap());
                assert!(actual.abs() <= tolerance * reference_cost);
                assert!(predicted <= tolerance * reference_cost);
                assert!(gain_ratio <= 2.);
                for criterion in &convergence.criteria()[1..] {
                    let basin::ConvergenceEvidence::FactoredUpperBound { value, bound, .. } = &criterion.evidence else { panic!("expected factored evidence") };
                    assert!(value.significand == 0. || (value.exponent, value.significand) <= (bound.exponent, bound.significand));
                }
            }

            #[test]
            fn trust_radius_uses_updated_radius_and_accepted_iterate() {
                for tolerance in [None, Some(0.), Some(1.), Some(1.5)] {
                    let result = Executor::from_start(
                        Affine { scale: [1., 1.], target: [3., 0.] },
                        ($solver)
                            .with_damping(LmDamping::TrustRegion)
                            .with_absolute_gradient_infinity_tolerance(None)
                            .with_relative_trust_radius_tolerance(tolerance),
                        ($vector_new)(&[1., 0.]),
                    )
                    .max_iter(1)
                    .run()
                    .unwrap();
                    // The accepted step is two, the updated radius is four,
                    // and the accepted iterate norm is three.
                    assert_eq!(result.report.code(), if tolerance == Some(1.5) {
                        TerminationCode::SolverConverged
                    } else {
                        TerminationCode::MaxIter
                    });
                    assert!((result.param()[0] - 3.).abs() < 16. * <$scalar>::EPSILON);
                    assert_eq!(result.state.counts().residual_evals, 2);
                    assert_eq!(result.state.counts().jacobian_evals, 1);
                }
            }

            #[test]
            fn trust_radius_uses_shrunk_radius_and_base_after_rejection() {
                struct Quadratic;

                impl basin::Constraints for Quadratic {
                    type Set = basin::NoConstraints;
                    fn constraints(
                        &self,
                    ) -> <Self::Set as basin::ConstraintDescription>::Borrowed<'_> {
                        basin::ConstraintSet::new()
                    }
                }
impl Residual for Quadratic {
                    type Param = $vector;
                    type Output = $vector;
                    type Error = Infallible;
                    fn residual(&self, x: &$vector) -> Result<$vector, Infallible> {
                        Ok(($vector_new)(&[x[0] * x[0] - 1., x[1]]))
                    }
                }
                impl Jacobian for Quadratic {
                    type Jacobian = $matrix;
                    fn jacobian(&self, x: &$vector) -> Result<$matrix, Infallible> {
                        Ok(($matrix_new)(&[2. * x[0], 0., 0., 1.]))
                    }
                }
                for (tolerance, converged) in [(0.5, false), (5., true)] {
                    let result = Executor::from_start(
                        Quadratic,
                        ($solver)
                            .with_damping(LmDamping::TrustRegion)
                            .with_absolute_gradient_infinity_tolerance(None)
                            .with_relative_trust_radius_tolerance(tolerance),
                        ($vector_new)(&[0.1, 0.]),
                    )
                    .max_iter(1)
                    .run_with_solver()
                    .unwrap();
                    // The rejected GN trial is 5.05. The radius shrinks to
                    // 0.099, while the base's scaled norm remains 0.02.
                    assert_eq!(result.report.code(), if converged {
                        TerminationCode::SolverConverged
                    } else {
                        TerminationCode::MaxIter
                    });
                    assert_eq!(result.native_convergence_tests(), if converged {
                        &[NativeConvergenceTest::RelativeTrustRadius][..]
                    } else { &[] });
                    assert_eq!(result.param()[0], 0.1);
                    assert_eq!(result.state.counts().residual_evals, 2);
                    assert_eq!(result.state.counts().jacobian_evals, 1);
                }
            }

            #[test]
            fn trust_radius_uses_current_monotone_scaling() {
                struct Quadratic;

                impl basin::Constraints for Quadratic {
                    type Set = basin::NoConstraints;
                    fn constraints(
                        &self,
                    ) -> <Self::Set as basin::ConstraintDescription>::Borrowed<'_> {
                        basin::ConstraintSet::new()
                    }
                }
impl Residual for Quadratic {
                    type Param = $vector;
                    type Output = $vector;
                    type Error = Infallible;
                    fn residual(&self, x: &$vector) -> Result<$vector, Infallible> {
                        Ok(($vector_new)(&[x[0] * x[0] - 4., x[1]]))
                    }
                }
                impl Jacobian for Quadratic {
                    type Jacobian = $matrix;
                    fn jacobian(&self, x: &$vector) -> Result<$matrix, Infallible> {
                        Ok(($matrix_new)(&[2. * x[0], 0., 0., 1.]))
                    }
                }
                for (tolerance, evaluations) in [(0.6, 3), (0.055, 4)] {
                    let result = Executor::from_start(
                        Quadratic,
                        ($solver)
                            .with_damping(LmDamping::TrustRegion)
                            .with_absolute_gradient_infinity_tolerance(None)
                            .with_relative_trust_radius_tolerance(tolerance),
                        ($vector_new)(&[1., 0.]),
                    ).max_iter(evaluations - 1).run().unwrap();
                    // Newton iterates are 2.5, 2.05, and about 2.00061.
                    // D grows from 4 to 25, then retains 25 as J shrinks.
                    assert_eq!(result.report.code(), TerminationCode::SolverConverged);
                    assert_eq!(result.state.counts().residual_evals, evaluations);
                    assert_eq!(result.state.counts().jacobian_evals, evaluations - 1);
                }
            }

            #[test]
            fn trust_radius_is_scaled_but_does_not_establish_recovery() {
                for scale in [1., (1. / <$scalar>::EPSILON).sqrt()] {
                    for (tolerance, converged) in [(0.1, false), (0.25, true)] {
                        let result = Executor::from_start(
                            Affine { scale: [1., 1. / scale], target: [1., scale] },
                            ($solver)
                                .with_damping(LmDamping::TrustRegion)
                                .with_initial_step_bound(0.1)
                                .with_absolute_gradient_infinity_tolerance(None)
                                .with_relative_trust_radius_tolerance(tolerance),
                            ($vector_new)(&[0., scale]),
                        )
                        .max_iter(1)
                        .run()
                        .unwrap();
                        assert_eq!(result.report.code(), if converged {
                            TerminationCode::SolverConverged
                        } else {
                            TerminationCode::MaxIter
                        });
                        assert!((result.param()[0] - 0.1).abs() < 0.02);
                        assert_eq!(result.param()[1], scale);
                    }
                }
            }

            #[test]
            fn trust_radius_is_inactive_with_nielsen_and_setters_replace() {
                for damping in [LmDamping::Nielsen, LmDamping::TrustRegion] {
                    for tolerance in [None, Some(1.5)] {
                        let result = Executor::from_start(
                            Affine { scale: [1., 1.], target: [3., 0.] },
                            ($solver)
                                .with_relative_trust_radius_tolerance(10.)
                                .with_damping(damping)
                                .with_relative_trust_radius_tolerance(tolerance)
                                .with_absolute_gradient_infinity_tolerance(None),
                            ($vector_new)(&[1., 0.]),
                        )
                        .max_iter(1)
                        .run()
                        .unwrap();
                        assert_eq!(result.report.code(), if damping == LmDamping::TrustRegion && tolerance.is_some() {
                            TerminationCode::SolverConverged
                        } else {
                            TerminationCode::MaxIter
                        });
                        assert_eq!(result.state.counts().residual_evals, 2);
                    }
                }
            }

            #[test]
            fn zero_step_does_not_imply_zero_radius() {
                for safeguard in [false, true] {
                    for tolerance in [None, Some(0.), Some(101.)] {
                        let result = Executor::from_start(
                            Affine { scale: [1., 1.], target: [1., 0.] },
                            ($solver)
                                .with_damping(LmDamping::TrustRegion)
                                .with_no_progress_check(safeguard)
                                .with_absolute_gradient_infinity_tolerance(None)
                                .with_relative_trust_radius_tolerance(tolerance),
                            ($vector_new)(&[1., 0.]),
                        )
                        .max_iter(1)
                        .run()
                        .unwrap();
                        assert_eq!(result.report.code(), if tolerance == Some(101.) {
                            TerminationCode::SolverConverged
                        } else if safeguard {
                            TerminationCode::NumericalNoProgress
                        } else {
                            TerminationCode::MaxIter
                        });
                        assert_eq!(result.state.counts().residual_evals, 2);
                    }
                }
            }

            #[test]
            fn orthogonality_normalizes_before_squaring() {
                let tiny: $scalar = $tiny;
                for scale in [tiny, 1., 1. / tiny] {
                    for tolerance in [None, Some(0.), Some(0.25), Some(2.)] {
                        for damping in [LmDamping::Nielsen, LmDamping::TrustRegion] {
                            let result = Executor::from_start(
                                Affine { scale: [scale, scale], target: [-1., -1.] },
                                ($solver)
                                    .with_damping(damping)
                                    .with_initial_step_bound(10. / tiny)
                                    .with_absolute_gradient_infinity_tolerance(0.)
                                    .with_gradient_orthogonality_tolerance(tolerance),
                                ($vector_new)(&[0., 0.]),
                            )
                            .max_iter(1)
                            .run()
                            .unwrap();
                            // Each column's cosine is 1/sqrt(2), at every scale.
                            let converged = tolerance == Some(2.);
                            assert_eq!(result.report.code(), if converged {
                                TerminationCode::SolverConverged
                            } else {
                                TerminationCode::MaxIter
                            }, "scale={scale}, tolerance={tolerance:?}, damping={damping:?}");
                            assert_eq!(result.state.counts().residual_evals, if converged { 1 } else { 2 });
                            if !converged {
                                assert!(result.param()[0] < -0.9);
                            }
                        }
                    }
                }
            }

            #[test]
            fn relative_step_survives_square_underflow_and_overflow() {
                let tiny: $scalar = $tiny;
                for scale in [tiny, 1. / tiny] {
                    let target = 1. / scale / scale;
                    for tolerance in [None, Some(0.), Some(0.5), Some(2.)] {
                        for damping in [LmDamping::Nielsen, LmDamping::TrustRegion] {
                            let result = Executor::from_start(
                                Affine { scale: [scale, scale], target: [target, target] },
                                ($solver)
                                    .with_damping(damping)
                                    .with_initial_step_bound(10. / tiny)
                                    .with_absolute_gradient_infinity_tolerance(None)
                                    .with_relative_trial_step_tolerance(tolerance),
                                ($vector_new)(&[0., 0.]),
                            )
                            .max_iter(1)
                            .run()
                            .unwrap();
                            // Starting at zero makes the accepted step and iterate identical.
                            assert_eq!(result.report.code(), if tolerance == Some(2.) {
                                TerminationCode::SolverConverged
                            } else {
                                TerminationCode::MaxIter
                            }, "scale={scale}, tolerance={tolerance:?}, damping={damping:?}");
                            assert!(result.param()[0] > 0.);
                            assert_eq!(result.state.counts().residual_evals, 2);
                        }
                    }
                }
            }

            #[test]
            fn tiny_tolerance_can_accept_a_step_beside_a_large_coordinate() {
                let tiny: $scalar = $tiny;
                let large = 1. / tiny / tiny;
                // The tolerance's square underflows, but tolerance * ||x|| is two.
                for (tolerance, converged) in [(tiny * tiny * 0.5, false), (tiny * tiny * 2., true)] {
                    let result = Executor::from_start(
                        Affine { scale: [1., 1.], target: [1., large] },
                        ($solver)
                            .with_absolute_gradient_infinity_tolerance(None)
                            .with_relative_trial_step_tolerance(tolerance),
                        ($vector_new)(&[0., large]),
                    )
                    .max_iter(1)
                    .run()
                    .unwrap();
                    assert_eq!(result.report.code(), if converged {
                        TerminationCode::SolverConverged
                    } else {
                        TerminationCode::MaxIter
                    });
                    assert!(result.param()[0] > 0.9);
                }
            }

            #[test]
            fn zero_residual_distinguishes_disabled_and_exact_zero_tests() {
                let tiny: $scalar = $tiny;
                for coordinate in [0., tiny * tiny, 1. / tiny / tiny] {
                    for check in 0..4 {
                        for tolerance in [None, Some(0.)] {
                            let mut solver = ($solver)
                                .with_no_progress_check(false)
                                .with_absolute_gradient_infinity_tolerance(None);
                            solver = match check {
                                0 => solver.with_absolute_gradient_infinity_tolerance(tolerance),
                                1 => solver.with_gradient_orthogonality_tolerance(tolerance),
                                2 => solver.with_relative_model_reduction_tolerance(tolerance),
                                _ => solver.with_relative_trial_step_tolerance(tolerance),
                            };
                            let result = Executor::from_start(
                                Affine { scale: [1., 1.], target: [coordinate, coordinate] },
                                solver,
                                ($vector_new)(&[coordinate, coordinate]),
                            )
                            .max_iter(1)
                            .run()
                            .unwrap();
                            assert_eq!(result.report.code(), if tolerance.is_some() {
                                TerminationCode::SolverConverged
                            } else {
                                TerminationCode::MaxIter
                            }, "coordinate={coordinate}, check={check}, tolerance={tolerance:?}");
                        }
                    }
                }
            }

            #[test]
            fn numerical_no_progress_is_enabled_by_default_and_can_be_disabled() {
                for damping in [LmDamping::Nielsen, LmDamping::TrustRegion] {
                    for enabled in [true, false] {
                        let mut solver = ($solver)
                            .with_damping(damping)
                            .with_absolute_gradient_infinity_tolerance(None);
                        if !enabled {
                            solver = solver.with_no_progress_check(false);
                        }
                        let result = Executor::from_start(
                            Affine { scale: [1., 1.], target: [1., 2.] },
                            solver,
                            ($vector_new)(&[1., 2.]),
                        )
                        .max_iter(4)
                        .run()
                        .unwrap();
                        assert_eq!(result.report.code(), if enabled {
                            TerminationCode::NumericalNoProgress
                        } else {
                            TerminationCode::MaxIter
                        });
                        assert_eq!(result.state.counts().residual_evals, if enabled { 2 } else { 5 });
                        assert_eq!(result.state.counts().jacobian_evals, 1);
                        assert_eq!(result.state.iter(), if enabled { 0 } else { 4 });
                        assert_eq!(result.current_record().unwrap().cost.unwrap(), 0.);
                        assert_eq!(result.param()[0], 1.);
                        assert_eq!(result.param()[1], 2.);
                    }
                }
            }

            #[test]
            fn unchanged_damped_trial_does_not_claim_parameter_recovery() {
                for damping in [LmDamping::Nielsen, LmDamping::TrustRegion] {
                    let result = Executor::from_start(
                        Affine { scale: [1., 1.], target: [2., 3.] },
                        ($solver)
                            .with_damping(damping)
                            .with_tau(1e20)
                            .with_initial_step_bound(1e-20)
                            .with_absolute_gradient_infinity_tolerance(0.)
                            .with_gradient_orthogonality_tolerance(0.)
                            .with_relative_model_reduction_tolerance(0.)
                            .with_relative_trial_step_tolerance(0.),
                        ($vector_new)(&[1., 2.]),
                    )
                    .max_iter(5)
                    .run()
                    .unwrap();
                    assert_eq!(result.report.code(), TerminationCode::NumericalNoProgress);
                    assert!(!result.report.code().is_failure());
                    assert_eq!(result.current_record().unwrap().cost.unwrap(), 1.);
                    assert_eq!(result.param()[0], 1.);
                    assert_eq!(result.param()[1], 2.);
                    assert_eq!(result.state.counts().residual_evals, 2);
                }
            }

            struct Quadratic;


            impl basin::Constraints for Quadratic {
                type Set = basin::NoConstraints;
                fn constraints(
                    &self,
                ) -> <Self::Set as basin::ConstraintDescription>::Borrowed<'_> {
                    basin::ConstraintSet::new()
                }
            }
impl Residual for Quadratic {
                type Param = $vector;
                type Output = $vector;
                type Error = Infallible;

                fn residual(&self, x: &$vector) -> Result<$vector, Infallible> {
                    Ok(($vector_new)(&[x[0] * x[0] - 2., x[1] * x[1] - 2.]))
                }
            }

            impl Jacobian for Quadratic {
                type Jacobian = $matrix;

                fn jacobian(&self, x: &$vector) -> Result<$matrix, Infallible> {
                    Ok(($matrix_new)(&[2. * x[0], 0., 0., 2. * x[1]]))
                }
            }

            #[test]
            fn rounded_fit_stops_without_claiming_convergence() {
                for damping in [LmDamping::Nielsen, LmDamping::TrustRegion] {
                    let root = (2. as $scalar).sqrt();
                    let result = Executor::from_start(
                        Quadratic,
                        ($solver)
                            .with_damping(damping)
                            .with_absolute_gradient_infinity_tolerance(0.)
                            .with_gradient_orthogonality_tolerance(0.),
                        ($vector_new)(&[root, root]),
                    )
                    .max_iter(20)
                    .run()
                    .unwrap();
                    assert_eq!(result.report.code(), TerminationCode::NumericalNoProgress);
                    assert!(result.current_record().unwrap().cost.unwrap() > 0.);
                    assert!(result.current_record().unwrap().cost.unwrap() <= 4. * <$scalar>::EPSILON.powi(2));
                    assert!((result.param()[0] - root).abs() <= <$scalar>::EPSILON);
                    assert!(result.state.counts().residual_evals < 20);
                }
            }

            #[test]
            fn rejected_distinct_trial_can_retry_and_fresh_run_resets() {
                use basin::{PointState, Problem, Solver};

                for damping in [LmDamping::Nielsen, LmDamping::TrustRegion] {
                    let mut solver = ($solver)
                        .with_damping(damping)
                        .with_absolute_gradient_infinity_tolerance(None);
                    let mut problem = Problem::new(Quadratic);
                    for _ in 0..2 {
                        let mut initial = PointState::new(($vector_new)(&[0.1, 0.1]));
                        assert!(solver.init(&mut problem, &mut initial).unwrap().is_ready());
                        let (_, reason) = solver.next_iter(&mut problem, &mut initial).unwrap().into_parts();
        let mut state = initial;
                        assert!(reason.is_none());
                        assert_eq!(state.param()[0], 0.1);
                        for _ in 0..20 {
                            let reason;
                            (_, reason) = solver.next_iter(&mut problem, &mut state).unwrap().into_parts();
                            assert!(reason.is_none());
                            if state.param()[0] != 0.1 {
                                break;
                            }
                        }
                        assert_ne!(state.param()[0], 0.1);
                    }
                }
            }

            #[test]
            fn exact_native_convergence_precedes_numerical_no_progress() {
                for damping in [LmDamping::Nielsen, LmDamping::TrustRegion] {
                    for check in 0..4 {
                        let mut solver = ($solver)
                            .with_damping(damping)
                            .with_absolute_gradient_infinity_tolerance(None);
                        solver = match check {
                            0 => solver.with_absolute_gradient_infinity_tolerance(0.),
                            1 => solver.with_gradient_orthogonality_tolerance(0.),
                            2 => solver.with_relative_model_reduction_tolerance(0.),
                            _ => solver.with_relative_trial_step_tolerance(0.),
                        };
                        let result = Executor::from_start(
                            Affine { scale: [1., 1.], target: [1., 2.] },
                            solver,
                            ($vector_new)(&[1., 2.]),
                        ).max_iter(4).run().unwrap();
                        assert_eq!(result.report.code(), TerminationCode::SolverConverged);
                        assert_eq!(result.state.counts().residual_evals, if check < 2 { 1 } else { 2 });
                    }
                }
            }
        }
    };
}

mod vec_f64 {
    use super::*;

    type F = f64;
    stopping_checks!(
        cholesky,
        f64,
        1e-100,
        Vec<F>,
        DenseMatrix<F>,
        |a: &[F]| a.to_vec(),
        |a| DenseMatrix::from_row_slice(2, 2, a),
        LevenbergMarquardt::new()
    );
    stopping_checks!(
        qr,
        f64,
        1e-100,
        Vec<F>,
        DenseMatrix<F>,
        |a: &[F]| a.to_vec(),
        |a| DenseMatrix::from_row_slice(2, 2, a),
        LevenbergMarquardtQr::<_, _, F>::new()
    );
}

mod vec_f32 {
    use super::*;

    type F = f32;
    stopping_checks!(
        qr,
        f32,
        1e-12,
        Vec<F>,
        DenseMatrix<F>,
        |a: &[F]| a.to_vec(),
        |a| DenseMatrix::from_row_slice(2, 2, a),
        LevenbergMarquardtQr::<_, _, F>::new()
    );
}

#[cfg(feature = "nalgebra_all")]
mod nalgebra_f64 {
    use super::*;
    use backend_aliases::nalgebra::{DMatrix, DVector};
    type F = f64;
    stopping_checks!(
        cholesky,
        f64,
        1e-100,
        DVector<F>,
        DMatrix<F>,
        DVector::from_column_slice,
        |a| DMatrix::from_row_slice(2, 2, a),
        LevenbergMarquardt::new()
    );
    stopping_checks!(
        qr,
        f64,
        1e-100,
        DVector<F>,
        DMatrix<F>,
        DVector::from_column_slice,
        |a| DMatrix::from_row_slice(2, 2, a),
        LevenbergMarquardtQr::<_, _, F>::new()
    );
}

#[cfg(feature = "nalgebra_all")]
mod nalgebra_f32 {
    use super::*;
    use backend_aliases::nalgebra::{DMatrix, DVector};
    type F = f32;
    stopping_checks!(
        qr,
        f32,
        1e-12,
        DVector<F>,
        DMatrix<F>,
        DVector::from_column_slice,
        |a| DMatrix::from_row_slice(2, 2, a),
        LevenbergMarquardtQr::<_, _, F>::new()
    );
}

#[cfg(feature = "ndarray_all")]
mod ndarray_f64 {
    use super::*;
    use backend_aliases::ndarray::{Array1, Array2};
    type F = f64;
    stopping_checks!(
        cholesky,
        f64,
        1e-100,
        Array1<F>,
        Array2<F>,
        |a: &[F]| Array1::from_vec(a.to_vec()),
        |a: &[F]| Array2::from_shape_vec((2, 2), a.to_vec()).unwrap(),
        LevenbergMarquardt::new()
    );
    stopping_checks!(
        qr,
        f64,
        1e-100,
        Array1<F>,
        Array2<F>,
        |a: &[F]| Array1::from_vec(a.to_vec()),
        |a: &[F]| Array2::from_shape_vec((2, 2), a.to_vec()).unwrap(),
        LevenbergMarquardtQr::<_, _, F>::new()
    );
}

#[cfg(feature = "ndarray_all")]
mod ndarray_f32 {
    use super::*;
    use backend_aliases::ndarray::{Array1, Array2};
    type F = f32;
    stopping_checks!(
        qr,
        f32,
        1e-12,
        Array1<F>,
        Array2<F>,
        |a: &[F]| Array1::from_vec(a.to_vec()),
        |a: &[F]| Array2::from_shape_vec((2, 2), a.to_vec()).unwrap(),
        LevenbergMarquardtQr::<_, _, F>::new()
    );
}

#[cfg(feature = "faer_all")]
mod faer_f64 {
    use super::*;
    use backend_aliases::faer::{Col, Mat};
    type F = f64;
    stopping_checks!(
        cholesky,
        f64,
        1e-100,
        Col<F>,
        Mat<F>,
        |a: &[F]| Col::from_fn(a.len(), |i| a[i]),
        |a: &[F]| Mat::from_fn(2, 2, |i, j| a[i * 2 + j]),
        LevenbergMarquardt::new()
    );
    stopping_checks!(
        qr,
        f64,
        1e-100,
        Col<F>,
        Mat<F>,
        |a: &[F]| Col::from_fn(a.len(), |i| a[i]),
        |a: &[F]| Mat::from_fn(2, 2, |i, j| a[i * 2 + j]),
        LevenbergMarquardtQr::<_, _, F>::new()
    );
}

#[cfg(feature = "faer_all")]
mod faer_f32 {
    use super::*;
    use backend_aliases::faer::{Col, Mat};
    type F = f32;
    stopping_checks!(
        qr,
        f32,
        1e-12,
        Col<F>,
        Mat<F>,
        |a: &[F]| Col::from_fn(a.len(), |i| a[i]),
        |a: &[F]| Mat::from_fn(2, 2, |i, j| a[i * 2 + j]),
        LevenbergMarquardtQr::<_, _, F>::new()
    );
}

#[cfg(feature = "nalgebra_all")]
mod nalgebra_sparse {
    use super::*;
    use backend_aliases::nalgebra::DVector;
    use backend_aliases::nalgebra_sparse::{CooMatrix, CscMatrix};

    stopping_checks!(
        cholesky,
        f64,
        1e-100,
        DVector<f64>,
        CscMatrix<f64>,
        DVector::from_column_slice,
        |a: &[f64]| {
            let mut coo = CooMatrix::new(2, 2);
            coo.push(0, 0, a[0]);
            coo.push(1, 1, a[3]);
            CscMatrix::from(&coo)
        },
        LevenbergMarquardt::new()
    );
}

#[cfg(feature = "faer_all")]
mod faer_sparse {
    use super::*;
    use backend_aliases::faer::Col;
    use backend_aliases::faer::sparse::{SparseColMat, Triplet};

    stopping_checks!(
        cholesky, f64, 1e-100, Col<f64>, SparseColMat<usize, f64>,
        |a: &[f64]| Col::from_fn(a.len(), |i| a[i]),
        |a: &[f64]| SparseColMat::try_new_from_triplets(2, 2, &[
            Triplet::new(0, 0, a[0]), Triplet::new(1, 1, a[3]),
        ]).unwrap(),
        LevenbergMarquardt::new()
    );
}
