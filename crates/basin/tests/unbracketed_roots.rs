use std::convert::Infallible;

use basin::{
    RootError, UnbracketedNewtonRoot,
    UnbracketedRootTerminationReason as Reason, UnbracketedSecantRoot,
};

fn ok<F>(value: F) -> Result<F, Infallible> {
    Ok(value)
}

#[test]
fn solves_an_even_multiplicity_root_from_same_sign_guesses() {
    let f = |x: f64| (x - 1.0).powi(2);
    let d = |x: f64| 2.0 * (x - 1.0);
    let solver = UnbracketedNewtonRoot::new(3.0);
    let separate = solver.solve(|x| ok(f(x)), |x| ok(d(x))).unwrap();
    let combined = solver.solve_combined(|x| ok((f(x), d(x)))).unwrap();
    let secant = UnbracketedSecantRoot::new(3.0, 2.0)
        .solve(|x| ok(f(x)))
        .unwrap();

    for result in [separate, combined, secant] {
        assert!(result.converged(), "{result:?}");
        assert!((result.root() - 1.0).abs() <= 1e-6);
        assert_eq!(result.value(), f(result.root()));
        assert!(result.value() <= 1e-12);
    }
    assert_eq!(separate.root(), combined.root());
    assert_eq!(separate.iterations() + 1, separate.function_evals());
    assert_eq!(separate.iterations(), separate.derivative_evals());
    assert_eq!(
        separate.function_evals() + separate.derivative_evals(),
        separate.callback_evals()
    );
    assert_eq!(combined.function_evals(), combined.derivative_evals());
    assert_eq!(combined.function_evals(), combined.callback_evals());
    assert_eq!(secant.iterations() + 2, secant.function_evals());
    assert_eq!(secant.function_evals(), secant.callback_evals());
    assert_eq!(secant.derivative_evals(), 0);
}

#[test]
fn solves_in_f32() {
    let f = |x: f32| ok(x * x - 2.0);
    let newton = UnbracketedNewtonRoot::new(2.0_f32)
        .with_absolute_residual_tolerance(1e-6)
        .solve(f, |x| ok(2.0 * x))
        .unwrap();
    let secant = UnbracketedSecantRoot::new(3.0_f32, 2.0)
        .with_absolute_residual_tolerance(1e-6)
        .solve(f)
        .unwrap();
    for result in [newton, secant] {
        assert!(result.converged(), "{result:?}");
        assert!((result.root() - 2.0_f32.sqrt()).abs() <= f32::EPSILON);
        assert_eq!(result.value(), f(result.root()).unwrap());
    }
}

#[test]
fn accepts_an_exact_root_on_the_last_trial() {
    let f = |x: f64| ok(x - 1.0);
    let newton = UnbracketedNewtonRoot::new(2.0)
        .with_absolute_residual_tolerance(0.0)
        .with_max_iter(1)
        .solve(f, |_| ok(1.0))
        .unwrap();
    let secant = UnbracketedSecantRoot::new(3.0, 2.0)
        .with_absolute_residual_tolerance(0.0)
        .with_max_iter(1)
        .solve(f)
        .unwrap();
    for result in [newton, secant] {
        assert!(result.converged());
        assert_eq!((result.root(), result.value()), (1.0, 0.0));
        assert_eq!(result.iterations(), 1);
    }
}

#[test]
fn secant_handles_widely_separated_guesses_and_values() {
    let result = UnbracketedSecantRoot::new(-f64::MAX, f64::MAX)
        .with_absolute_residual_tolerance(0.0)
        .solve(ok)
        .unwrap();
    assert!(result.converged());
    assert_eq!((result.root(), result.value()), (0.0, 0.0));
    assert_eq!(result.iterations(), 1);
}

#[test]
fn initialization_checks_residuals_even_with_zero_budget() {
    let newton = UnbracketedNewtonRoot::new(1.0)
        .with_absolute_residual_tolerance(0.25)
        .with_max_iter(0)
        .solve(|_| ok(-0.25), |_| panic!("unexpected derivative"))
        .unwrap();
    assert!(newton.converged());
    assert_eq!(newton.value(), -0.25);
    assert_eq!(newton.iterations(), 0);
    assert_eq!(newton.callback_evals(), 1);
    let newton = UnbracketedNewtonRoot::new(1.0)
        .with_max_iter(0)
        .solve(|_| ok(1.0), |_| panic!("unexpected derivative"))
        .unwrap();
    assert_eq!(newton.reason(), Reason::MaxIter);
    assert_eq!(newton.callback_evals(), 1);

    for (root, evaluations) in [(0.0, 1), (2.0, 2)] {
        let secant = UnbracketedSecantRoot::new(0.0, 2.0)
            .with_max_iter(0)
            .solve(|x| ok(x - root))
            .unwrap();
        assert!(secant.converged());
        assert_eq!(secant.root(), root);
        assert_eq!(secant.iterations(), 0);
        assert_eq!(secant.function_evals(), evaluations);
    }
    let secant = UnbracketedSecantRoot::new(0.0, 2.0)
        .with_max_iter(0)
        .solve(|x| ok(x + 1.0))
        .unwrap();
    assert_eq!(secant.reason(), Reason::MaxIter);
    assert_eq!((secant.root(), secant.value()), (2.0, 3.0));
}

#[test]
fn degenerate_or_rounded_steps_do_not_converge() {
    let newton = UnbracketedNewtonRoot::new(0.0);
    let flat = newton.solve(|_| ok(-1.0), |_| ok(0.0)).unwrap();
    assert_eq!(flat.reason(), Reason::ZeroDerivative);
    assert_eq!(flat.value(), -1.0);
    assert_eq!((flat.iterations(), flat.callback_evals()), (0, 2));
    let rounded = UnbracketedNewtonRoot::new(1.0)
        .solve_combined(|_| ok((1.0, 1e20)))
        .unwrap();
    assert_eq!(rounded.reason(), Reason::Stagnated);
    assert_eq!((rounded.iterations(), rounded.callback_evals()), (0, 1));

    let secant = UnbracketedSecantRoot::new(1.0, 2.0);
    let flat = secant.solve(|_| ok(1.0)).unwrap();
    assert_eq!(flat.reason(), Reason::ZeroSecantSlope);
    let rounded = secant
        .solve(|x| ok(if x == 1.0 { 1.0 } else { 1e20 }))
        .unwrap();
    assert_eq!(rounded.reason(), Reason::Stagnated);
    assert_eq!((rounded.iterations(), rounded.callback_evals()), (0, 2));
    for result in [flat, rounded] {
        assert!(!result.converged());
    }
}

#[test]
fn divergent_runs_stop_at_the_iteration_limit() {
    // Newton cycles between 0 and 1 for this polynomial.
    let f = |x: f64| x * x * x - 2.0 * x + 2.0;
    let newton = UnbracketedNewtonRoot::new(0.0)
        .with_max_iter(3)
        .solve(|x| ok(f(x)), |x| ok(3.0 * x * x - 2.0))
        .unwrap();
    assert_eq!(newton.reason(), Reason::MaxIter);
    assert_eq!((newton.root(), newton.value()), (1.0, f(1.0)));
    assert_eq!((newton.iterations(), newton.function_evals()), (3, 4));

    // With no zero to find, secant runs toward larger x on 1 + exp(-x).
    let secant = UnbracketedSecantRoot::new(0.0_f64, 1.0)
        .with_max_iter(2)
        .solve(|x| ok(1.0 + (-x).exp()))
        .unwrap();
    assert_eq!(secant.reason(), Reason::MaxIter);
    assert!(secant.root() > 3.0);
    assert_eq!(secant.value(), 1.0 + (-secant.root()).exp());
    assert_eq!((secant.iterations(), secant.function_evals()), (2, 4));
}

#[test]
fn rejects_non_finite_evaluations_and_preserves_callback_errors() {
    let newton = UnbracketedNewtonRoot::new(2.0);
    let error = newton.solve(|_| ok(1.0), |_| ok(f64::NAN)).unwrap_err();
    assert!(
        matches!(error, RootError::NonFiniteDerivative { x: 2.0, value } if value.is_nan())
    );
    assert_eq!(
        newton.solve_combined(|_| ok((1.0, f64::INFINITY))),
        Err(RootError::NonFiniteDerivative {
            x: 2.0,
            value: f64::INFINITY,
        })
    );
    let converged = newton.solve_combined(|_| ok((0.0, f64::NAN))).unwrap();
    assert!(converged.converged());

    let secant = UnbracketedSecantRoot::new(1.0, 2.0);
    assert_eq!(
        secant.solve(|x| ok(if x == 0.0 { f64::INFINITY } else { x })),
        Err(RootError::NonFiniteValue {
            x: 0.0,
            value: f64::INFINITY,
        })
    );
    assert_eq!(
        secant.solve(|_| Err("function failed")),
        Err(RootError::Evaluation("function failed"))
    );
    assert_eq!(
        newton.solve(|_| Ok(1.0), |_| Err("derivative failed")),
        Err(RootError::Evaluation("derivative failed"))
    );
}

#[test]
fn non_finite_proposals_are_never_evaluated() {
    let newton = UnbracketedNewtonRoot::new(0.0)
        .solve_combined(|x| {
            assert_eq!(x, 0.0);
            ok((f64::MAX, 0.5))
        })
        .unwrap();
    assert_eq!(newton.reason(), Reason::NonFiniteStep);
    assert_eq!(newton.function_evals(), 1);

    let secant = UnbracketedSecantRoot::new(0.0, f64::MAX)
        .solve(|x| {
            assert!(x == 0.0 || x == f64::MAX);
            ok(if x == 0.0 { 2.0 } else { 1.0 })
        })
        .unwrap();
    assert_eq!(secant.reason(), Reason::NonFiniteStep);
    assert_eq!(secant.function_evals(), 2);
}

#[test]
fn validates_guesses_before_calling_back() {
    let unused = |_| -> Result<f64, Infallible> { panic!("invalid guess") };
    assert!(matches!(
        UnbracketedNewtonRoot::new(f64::NAN).solve(unused, unused),
        Err(RootError::InvalidInitialGuess { x }) if x.is_nan()
    ));
    assert_eq!(
        UnbracketedSecantRoot::new(0.0, f64::INFINITY).solve(unused),
        Err(RootError::InvalidInitialGuess { x: f64::INFINITY })
    );
    assert_eq!(
        UnbracketedSecantRoot::new(0.0, -0.0).solve(unused),
        Err(RootError::IdenticalInitialGuesses { x: 0.0 })
    );
}
