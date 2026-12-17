use basin::root::{PolynomialRootError, cubic_roots};

fn check(coefficients: [f64; 4], expected: &[(f64, f64)], tolerance: f64) {
    let roots = cubic_roots(coefficients).unwrap();
    assert_eq!(roots.len(), expected.len());
    for (root, &(re, im)) in roots.iter().zip(expected) {
        assert!(
            (root.re - re).abs() <= tolerance * re.abs().max(f64::MIN_POSITIVE)
                && (root.im - im).abs()
                    <= tolerance * im.abs().max(f64::MIN_POSITIVE),
            "{coefficients:?}: {roots:?}, expected {expected:?}",
        );
    }
}

#[test]
fn solves_real_cubics_with_real_or_complex_roots() {
    check(
        [1.0, -6.0, 11.0, -6.0],
        &[(1.0, 0.0), (2.0, 0.0), (3.0, 0.0)],
        2e-15,
    );
    let imag = 0.75_f64.sqrt();
    check(
        [1.0, 0.0, 0.0, -1.0],
        &[(-0.5, -imag), (-0.5, imag), (1.0, 0.0)],
        2e-15,
    );
    let imag = 74.0_f64.sqrt();
    check(
        [1.0, -30.0, 299.0, -1980.0],
        &[(5.0, -imag), (5.0, imag), (20.0, 0.0)],
        2e-15,
    );
    check(
        [1.0, -3.0, 2.0, 0.0],
        &[(0.0, 0.0), (1.0, 0.0), (2.0, 0.0)],
        2e-15,
    );
    check(
        [1.0, 0.0, 1.0, 0.0],
        &[(0.0, -1.0), (0.0, 0.0), (0.0, 1.0)],
        2e-15,
    );
}

#[test]
fn preserves_multiplicity_and_distinguishes_nearby_pairs() {
    check([1.0, -3.0, 3.0, -1.0], &[(1.0, 0.0); 3], 2e-15);
    check([27.0, -27.0, 9.0, -1.0], &[(1.0 / 3.0, 0.0); 3], 2e-15);
    check(
        [1.0, -4.0, 5.0, -2.0],
        &[(1.0, 0.0), (1.0, 0.0), (2.0, 0.0)],
        2e-15,
    );
    let gap = 2.0_f64.powi(-20);
    let perturbation = gap * gap;
    // (x + 1) ((x - 1)^2 ± gap^2).
    check(
        [1.0, -1.0, -1.0 - perturbation, 1.0 - perturbation],
        &[(-1.0, 0.0), (1.0 - gap, 0.0), (1.0 + gap, 0.0)],
        2e-15,
    );
    check(
        [1.0, -1.0, -1.0 + perturbation, 1.0 + perturbation],
        &[(-1.0, 0.0), (1.0, -gap), (1.0, gap)],
        2e-15,
    );
}

#[test]
fn isolates_a_simple_root_next_to_an_exact_double_root() {
    // Expanded (x + 15)^2 * (x + 14). Ordinary Horner evaluation
    // can stop Newton prematurely and split the remaining double root.
    check(
        [1.0, 44.0, 645.0, 3150.0],
        &[(-15.0, 0.0), (-15.0, 0.0), (-14.0, 0.0)],
        2e-15,
    );
    check(
        [18.0, -21.0, 8.0, -1.0],
        &[(1.0 / 3.0, 0.0), (1.0 / 3.0, 0.0), (0.5, 0.0)],
        2e-15,
    );
}

#[test]
fn reduces_degree_only_for_exact_zeros() {
    check([0.0, 2.0, -4.0, 2.0], &[(1.0, 0.0); 2], 0.0);
    check([-0.0, 1.0, 0.0, 1.0], &[(0.0, -1.0), (0.0, 1.0)], 0.0);
    check([0.0, 0.0, 2.0, 4.0], &[(-2.0, 0.0)], 0.0);
    check([0.0, 0.0, 0.0, -1.0], &[], 0.0);
    check(
        [1e-14, 1.0, 0.0, -1.0],
        &[(-1e14, 0.0), (-1.0, 0.0), (1.0, 0.0)],
        1e-14,
    );
}

#[test]
fn handles_coefficient_and_root_scales() {
    for power in [-1074, -900, 0, 900, 1019] {
        let scale = if power == -1074 {
            f64::from_bits(1)
        } else {
            2.0_f64.powi(power)
        };
        check(
            [1.0, -6.0, 11.0, -6.0].map(|x| -x * scale),
            &[(1.0, 0.0), (2.0, 0.0), (3.0, 0.0)],
            2e-15,
        );
    }
    let large = 2.0_f64.powi(600);
    let small = 1.0 / large;
    check(
        [1.0, -large, -small, 1.0],
        &[(-small.sqrt(), 0.0), (small.sqrt(), 0.0), (large, 0.0)],
        2e-15,
    );
    check(
        [1.0, 0.0, large, -1.0],
        &[
            (-0.5 * small, -large.sqrt()),
            (-0.5 * small, large.sqrt()),
            (small, 0.0),
        ],
        2e-15,
    );
}

#[test]
fn supports_single_precision() {
    let roots = cubic_roots([1.0_f32, 0.0, 0.0, 1.0]).unwrap();
    assert_eq!(roots[0].re, -1.0);
    assert_eq!(roots[0].im, 0.0);
    assert_eq!(roots[1].re, 0.5);
    assert_eq!(roots[1].im, -0.75_f32.sqrt());
    assert_eq!(roots[1].conj(), roots[2]);
}

#[test]
fn reports_invalid_inputs_and_unrepresentable_roots() {
    assert_eq!(
        cubic_roots([0.0_f64; 4]),
        Err(PolynomialRootError::ZeroPolynomial)
    );
    for (index, value) in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY]
        .into_iter()
        .enumerate()
    {
        let mut coefficients = [1.0; 4];
        coefficients[index] = value;
        assert_eq!(
            cubic_roots(coefficients),
            Err(PolynomialRootError::NonFiniteCoefficient { index })
        );
    }
    assert_eq!(
        cubic_roots([0.0, 0.0, 0.5, f64::MAX]),
        Err(PolynomialRootError::OutOfRange)
    );
    assert_eq!(
        cubic_roots([0.0, 0.0, 2.0, f64::from_bits(1)]),
        Err(PolynomialRootError::OutOfRange)
    );
    assert_eq!(
        cubic_roots([0.0, 0.0, 0.5_f32, f32::MAX]),
        Err(PolynomialRootError::OutOfRange)
    );
}
