/// Fill both triangles of a square Gram matrix using LP64 Fortran BLAS.
/// The symmetric output has the same flat representation in either order.
pub(super) fn gram(
    rows: usize,
    cols: usize,
    input: &[f64],
    output: &mut [f64],
    row_major: bool,
) -> bool {
    if rows == 0
        || cols == 0
        || rows.checked_mul(cols) != Some(input.len())
        || cols.checked_mul(cols) != Some(output.len())
        || i32::try_from(input.len().max(output.len())).is_err()
    {
        return false;
    }

    let n = cols as i32;
    let k = rows as i32;
    // A row-major Jacobian is its transpose in column-major storage.
    let (transpose, stride) = if row_major { (b'N', n) } else { (b'T', k) };
    // SAFETY: The slices are disjoint, and the length checks establish the
    // input and output extents for these dimensions and leading strides.
    unsafe {
        blas::dsyrk(b'L', transpose, n, k, 1.0, input, stride, 0.0, output, n);
    }
    // A non-finite diagonal also catches non-finite input. Let the existing
    // backend handle it, since BLAS kernels can skip products by zero.
    if !output.iter().step_by(cols + 1).all(|x| x.is_finite()) {
        return false;
    }
    for i in 0..cols {
        for j in i + 1..cols {
            output[j * cols + i] = output[i * cols + j];
        }
    }
    true
}
