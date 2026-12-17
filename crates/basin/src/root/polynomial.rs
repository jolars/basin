use crate::core::math::Scalar;
pub use num_complex::Complex;

/// Failure to compute the roots of a polynomial.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum PolynomialRootError {
    /// An input coefficient was infinite or NaN.
    NonFiniteCoefficient {
        /// Index in the coefficient array, starting at the cubic coefficient.
        index: usize,
    },
    /// Every coefficient is zero, so every number is a root.
    ZeroPolynomial,
    /// A root component overflowed or a nonzero component rounded to zero.
    OutOfRange,
    /// The iteration failed to isolate a real cubic root.
    NoConvergence,
}

impl std::fmt::Display for PolynomialRootError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::NonFiniteCoefficient { index } => {
                write!(
                    f,
                    "polynomial coefficient at index {index} must be finite"
                )
            }
            Self::ZeroPolynomial => {
                f.write_str("the zero polynomial has infinitely many roots")
            }
            Self::OutOfRange => {
                f.write_str("a polynomial root component is out of range")
            }
            Self::NoConvergence => {
                f.write_str("failed to isolate a real cubic root")
            }
        }
    }
}

impl std::error::Error for PolynomialRootError {}

/// Compute all roots of `a*x^3 + b*x^2 + c*x + d` from `[a, b, c, d]`.
///
/// The returned roots include complex conjugate pairs and count repeated
/// roots with multiplicity. They are sorted by real part, then imaginary
/// part. Real roots have a zero imaginary part. Exactly zero leading
/// coefficients reduce the degree. A nonzero constant has an empty root list.
///
/// Ill-conditioned roots can lose accuracy, and rounding near a multiple
/// root can affect whether a pair is returned as real or complex.
///
/// # Errors
///
/// Returns [`PolynomialRootError`] for non-finite coefficients, the zero
/// polynomial, a root component outside the representable range, or failure
/// of the real-root iteration.
///
/// # Backends
///
/// Scalar `f32` and `f64`, with internal arithmetic in `f64`.
///
/// # Example
///
/// ```
/// use basin::cubic_roots;
///
/// let roots = cubic_roots([1.0_f64, 0.0, 0.0, -1.0]).unwrap();
/// assert_eq!(roots.len(), 3);
/// assert_eq!(roots[0].conj(), roots[1]);
/// assert_eq!(roots[2].re, 1.0);
/// assert_eq!(roots[2].im, 0.0);
/// ```
///
/// # References
///
/// William Kahan, [*To Solve a Real Cubic Equation*](https://people.eecs.berkeley.edu/~wkahan/Math128/Cubic.pdf),
/// 1986, sections 3, 4, and 8. The method scales the variable by a power of
/// two, isolates a real root by Newton iteration, then solves a quadratic
/// obtained by deflation.
pub fn cubic_roots<F: Scalar>(
    coefficients: [F; 4],
) -> Result<Vec<Complex<F>>, PolynomialRootError> {
    let mut scaled = [Scaled::ZERO; 4];
    for (index, (coefficient, target)) in
        coefficients.into_iter().zip(&mut scaled).enumerate()
    {
        if !coefficient.is_finite() {
            return Err(PolynomialRootError::NonFiniteCoefficient { index });
        }
        let value = coefficient
            .to_f64()
            .filter(|value| {
                value.is_finite() && (*value != 0.0 || coefficient.is_zero())
            })
            .ok_or(PolynomialRootError::OutOfRange)?;
        *target = Scaled::new(value, 0);
    }
    let [a, b, c, d] = scaled;
    if !a.is_zero() {
        collect_roots(solve_cubic(a, b, c, d)?)
    } else if !b.is_zero() {
        collect_roots(quadratic(b, c, d))
    } else if !c.is_zero() {
        Ok(vec![convert(real(d.negate().divide(c)))?])
    } else if !d.is_zero() {
        Ok(Vec::new())
    } else {
        Err(PolynomialRootError::ZeroPolynomial)
    }
}

fn collect_roots<F: Scalar, const N: usize>(
    roots: [Complex<Scaled>; N],
) -> Result<Vec<Complex<F>>, PolynomialRootError> {
    let mut converted = [Complex::new(F::zero(), F::zero()); N];
    for (root, output) in roots.into_iter().zip(&mut converted) {
        *output = convert(root)?;
    }
    converted.sort_by(|left, right| {
        left.re
            .partial_cmp(&right.re)
            .unwrap()
            .then_with(|| left.im.partial_cmp(&right.im).unwrap())
    });
    Ok(Vec::from(converted))
}

// Keep coefficient exponents separate through deflation and division. The
// quadratic factor can have representable roots even if its coefficients
// cannot all be stored together at the original or scaled cubic's magnitude.
#[derive(Clone, Copy)]
struct Scaled {
    fraction: f64,
    exponent: i32,
}

impl Scaled {
    const ZERO: Self = Self {
        fraction: 0.0,
        exponent: 0,
    };

    fn new(value: f64, exponent: i32) -> Self {
        if value == 0.0 {
            return Self::ZERO;
        }
        let (fraction, adjustment) = libm::frexp(value);
        Self {
            fraction,
            exponent: exponent + adjustment,
        }
    }

    fn is_zero(self) -> bool {
        self.fraction == 0.0
    }

    fn at(self, exponent: i32) -> f64 {
        libm::scalbn(self.fraction, self.exponent - exponent)
    }

    fn negate(self) -> Self {
        Self {
            fraction: -self.fraction,
            ..self
        }
    }

    fn divide(self, divisor: Self) -> Self {
        Self::new(
            self.fraction / divisor.fraction,
            self.exponent - divisor.exponent,
        )
    }

    fn multiply(self, factor: Self) -> Self {
        Self::new(
            self.fraction * factor.fraction,
            self.exponent + factor.exponent,
        )
    }

    fn mul_add(self, factor: Self, addend: Self) -> Self {
        if self.is_zero() || factor.is_zero() {
            return addend;
        }
        if addend.is_zero() {
            return self.multiply(factor);
        }
        let product_exponent = self.exponent + factor.exponent;
        let exponent = product_exponent.max(addend.exponent);
        Self::new(
            libm::scalbn(self.fraction, product_exponent - exponent)
                .mul_add(factor.fraction, addend.at(exponent)),
            exponent,
        )
    }

    fn abs_gt(self, other: Self) -> bool {
        if self.is_zero() || other.is_zero() {
            return !self.is_zero();
        }
        (self.exponent, self.fraction.abs())
            > (other.exponent, other.fraction.abs())
    }

    // Two binary64 significands and the small integer factor fit in u128.
    // Remove common powers of two so equality is exact across exponents.
    fn exact_product(self, other: Self, factor: u128) -> (u128, i32, bool) {
        let (left, left_power, left_sign) =
            num_traits::Float::integer_decode(self.fraction);
        let (right, right_power, right_sign) =
            num_traits::Float::integer_decode(other.fraction);
        let significand = u128::from(left) * u128::from(right) * factor;
        if significand == 0 {
            return (0, 0, false);
        }
        let shift = significand.trailing_zeros();
        (
            significand >> shift,
            self.exponent
                + other.exponent
                + i32::from(left_power)
                + i32::from(right_power)
                + shift as i32,
            left_sign != right_sign,
        )
    }
}

fn real(value: Scaled) -> Complex<Scaled> {
    Complex::new(value, Scaled::ZERO)
}

fn convert<F: Scalar>(
    root: Complex<Scaled>,
) -> Result<Complex<F>, PolynomialRootError> {
    fn component<F: Scalar>(value: Scaled) -> Result<F, PolynomialRootError> {
        F::from_f64(value.at(0))
            .filter(|&x| x.is_finite() && (!x.is_zero() || value.is_zero()))
            .ok_or(PolynomialRootError::OutOfRange)
    }
    Ok(Complex::new(component(root.re)?, component(root.im)?))
}

// With x = 2^scale * y, each non-leading coefficient of the
// transformed polynomial is at most one in magnitude.
fn variable_scale<const N: usize>(
    leading: Scaled,
    remainder: [Scaled; N],
) -> i32 {
    remainder
        .iter()
        .enumerate()
        .filter(|(_, term)| !term.is_zero())
        .map(|(index, term)| {
            let power = index as i32 + 1;
            (term.exponent - leading.exponent + power - 1).div_euclid(power)
        })
        .max()
        .unwrap_or(0)
}

fn quadratic(a: Scaled, b: Scaled, c: Scaled) -> [Complex<Scaled>; 2] {
    if c.is_zero() {
        return [real(Scaled::ZERO), real(b.negate().divide(a))];
    }
    let scale = variable_scale(a, [b, c]);
    let a_normal = a.fraction;
    let b_normal = b.at(a.exponent + scale);
    let c_normal = c.at(a.exponent + 2 * scale);
    let center = -0.5 * b_normal;
    let ac = a_normal * c_normal;
    // Recover the rounding error in a*c before comparing the two products.
    let discriminant =
        center.mul_add(center, -ac) + (-a_normal).mul_add(c_normal, ac);
    if discriminant <= 0.0 {
        let midpoint = Scaled::new(-b.fraction * 0.5, b.exponent).divide(a);
        let imaginary =
            Scaled::new((-discriminant).sqrt() / a_normal.abs(), scale);
        return [
            Complex::new(midpoint, imaginary.negate()),
            Complex::new(midpoint, imaginary),
        ];
    }
    // Choose the sum of like signs and obtain the other root by Vieta's rule.
    let numerator = center + discriminant.sqrt().copysign(center);
    let numerator = Scaled::new(numerator, a.exponent + scale);
    [real(c.divide(numerator)), real(numerator.divide(a))]
}

fn solve_cubic(
    a: Scaled,
    b: Scaled,
    c: Scaled,
    d: Scaled,
) -> Result<[Complex<Scaled>; 3], PolynomialRootError> {
    if d.is_zero() {
        let [first, second] = quadratic(a, b, c);
        return Ok([real(Scaled::ZERO), first, second]);
    }
    // A triple root is the inflection point. Check the coefficient
    // identities exactly because a rounded inflection can have a nonzero
    // computed residual even for a perfect cube.
    if b.exact_product(b, 1) == a.exact_product(c, 3)
        && b.exact_product(c, 1) == a.exact_product(d, 9)
    {
        let root = Scaled::new(
            -b.fraction / (3.0 * a.fraction),
            b.exponent - a.exponent,
        );
        return Ok([real(root); 3]);
    }
    let scale = variable_scale(a, [b, c, d]);
    let coefficients = [
        a.fraction,
        b.at(a.exponent + scale),
        c.at(a.exponent + 2 * scale),
        d.at(a.exponent + 3 * scale),
    ];
    let root = isolate_real_root(coefficients)?;
    let root = if root.abs() <= f64::EPSILON
        && !coefficients[3].is_normal()
        && !c.is_zero()
    {
        // The normalized constant lost precision to underflow. At this
        // scale the linear terms determine the isolated root near zero.
        d.negate().divide(c)
    } else {
        Scaled::new(root, scale)
    };
    if root.is_zero() {
        return Err(PolynomialRootError::NoConvergence);
    }

    // Choose the direction of synthetic division that reduces cancellation
    // for the isolated real root's magnitude.
    let product = d.negate().divide(root);
    let (b1, c1) = if a.multiply(root).multiply(root).abs_gt(product) {
        let difference = c.mul_add(Scaled::new(-1.0, 0), product);
        (difference.divide(root), product)
    } else {
        let b1 = a.mul_add(root, b);
        (b1, b1.mul_add(root, c))
    };
    let [first, second] = quadratic(a, b1, c1);
    Ok([real(root), first, second])
}

fn isolate_real_root(
    [a, b, c, d]: [f64; 4],
) -> Result<f64, PolynomialRootError> {
    let compensated = |x: f64| {
        let mut value = a;
        let mut derivative = 0.0_f64;
        let mut correction = 0.0_f64;
        for coefficient in [b, c, d] {
            derivative = derivative.mul_add(x, value);
            let product = value * x;
            let sum = product + coefficient;
            // Recover each Horner operation's rounding error. Near a
            // multiple root, an inaccurate residual can stall Newton early.
            let product_error = value.mul_add(x, -product);
            let part = sum - product;
            let sum_error = (product - (sum - part)) + (coefficient - part);
            correction = correction.mul_add(x, product_error + sum_error);
            value = sum;
        }
        (value + correction, derivative)
    };

    let inflection = -b / (3.0 * a);
    let (value, slope) = compensated(inflection);
    let direction = (value / a).signum();
    let mut radius = (value / a).abs().cbrt();
    if slope / a < 0.0 {
        radius = 1.324_717_957_244_746 * radius.max((-slope / a).sqrt());
    }
    let mut root = inflection - direction * radius;
    if root == inflection {
        return Ok(root);
    }
    let mut use_compensation = false;
    for _ in 0..128 {
        let (value, slope) = if use_compensation {
            compensated(root)
        } else {
            let linear = a.mul_add(root, b);
            let constant = linear.mul_add(root, c);
            let value = constant.mul_add(root, d);
            let slope = a.mul_add(root, linear).mul_add(root, constant);
            // The scaled coefficients have magnitude at most one, so
            // (1 + |x|)^3 bounds the absolute terms of both Horner evaluations.
            // Switch to compensation for the remaining steps near cancellation.
            let margin = f64::EPSILON.sqrt() * (1.0 + root.abs()).powi(3);
            if value.abs().min(slope.abs()) > margin {
                (value, slope)
            } else {
                use_compensation = true;
                compensated(root)
            }
        };
        if value == 0.0 || slope == 0.0 {
            return Ok(root);
        }
        let next = root - (value / slope) / (1.0 + f64::EPSILON);
        if !next.is_finite() {
            return Err(PolynomialRootError::NoConvergence);
        }
        if direction * (next - root) <= 0.0 {
            return Ok(root);
        }
        root = next;
    }
    Err(PolynomialRootError::NoConvergence)
}
