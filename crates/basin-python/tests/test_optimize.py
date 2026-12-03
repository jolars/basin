import math
import traceback
import unittest
from concurrent.futures import ThreadPoolExecutor
from importlib.metadata import version

import basin
import numpy as np
from numpy.testing import assert_allclose, assert_array_equal


class MinimizeTests(unittest.TestCase):
    def test_bfgs_with_analytic_gradient(self):
        objective_calls = gradient_calls = 0

        def fun(x, weight):
            nonlocal objective_calls
            objective_calls += 1
            return (1 - x[0]) ** 2 + weight * (x[1] - x[0] ** 2) ** 2

        def jac(x, weight):
            nonlocal gradient_calls
            gradient_calls += 1
            delta = x[1] - x[0] ** 2
            return [2 * (x[0] - 1) - 4 * weight * x[0] * delta, 2 * weight * delta]

        result = basin.minimize(fun, [-1.2, 1], args=(100,), method="BFGS", jac=jac)
        self.assertIsInstance(result, basin.OptimizeResult)
        self.assertTrue(result.success, result.message)
        assert_allclose(result.x, [1, 1], atol=1e-6, rtol=0)
        self.assertLess(result.fun, 1e-12)
        self.assertEqual(result.nfev, objective_calls)
        self.assertEqual(result.njev, gradient_calls)

    def test_numerical_gradient_and_owned_callback_arrays(self):
        start = np.array([4.0, 0.0, -3.0, 0.0])[::2]
        seen = []

        def fun(x):
            self.assertEqual(x.dtype, np.float64)
            seen.append(x)
            value = np.sum((x - [1.0, 2.0]) ** 2)
            x[:] = np.nan
            return value

        result = basin.minimize(fun, start)
        self.assertTrue(result.success, result.message)
        assert_allclose(result.x, [1, 2], atol=1e-7, rtol=0)
        assert_array_equal(start, [4, -3])
        self.assertEqual(result.nfev, len(seen))
        self.assertGreater(result.nfev, result.njev)
        self.assertEqual(len({id(x) for x in seen}), len(seen))

    def test_lbfgsb_projects_the_start_and_keeps_probes_feasible(self):
        seen = []

        def fun(x):
            seen.append(x.copy())
            self.assertTrue(0 <= x[0] <= 1)
            self.assertEqual(x[2], 0.5)
            return np.sum((x - [2.0, 2.0, 0.5]) ** 2)

        result = basin.minimize(
            fun, [-1, -3, -99], bounds=[(0, 1), (None, None), (0.5, 0.5)]
        )
        self.assertTrue(result.success, result.message)
        assert_array_equal(seen[0], [0, -3, 0.5])
        assert_allclose(result.x, [1, 2, 0.5], atol=1e-7, rtol=0)
        self.assertEqual(result.nfev, len(seen))

    def test_explicit_lbfgsb_and_nelder_mead(self):
        def fun(x):
            return (x[0] - 2) ** 2

        for method, jac, options in (
            ("L-BFGS-B", lambda x: [2 * (x[0] - 2)], {"gtol": 1e-7}),
            ("Nelder-Mead", None, {"xatol": 1e-7, "fatol": 1e-12}),
        ):
            with self.subTest(method=method):
                result = basin.minimize(
                    fun, [0], method=method, jac=jac, options=options
                )
                self.assertTrue(result.success, result.message)
                assert_allclose(result.x, [2], atol=2e-7, rtol=0)
                if method == "Nelder-Mead":
                    self.assertEqual(result.njev, 0)

    def test_iteration_limit_preserves_the_evaluated_point(self):
        result = basin.minimize(lambda x: x[0] ** 2, [3], options={"maxiter": 0})
        self.assertFalse(result.success)
        self.assertEqual(result.status, 0)
        self.assertIn("iterations", result.message)
        self.assertEqual(result.nit, 0)
        assert_array_equal(result.x, [3])
        self.assertEqual(result.fun, 9)

    def test_invalid_inputs(self):
        def fun(x):
            return 0.0

        for x0 in ([], [np.nan], [np.inf], [[0]]):
            with self.subTest(x0=x0), self.assertRaisesRegex(ValueError, "x0"):
                basin.minimize(fun, x0)
        for bounds in ([], [(1, 0)], [(None, -np.inf)], [(np.nan, None)]):
            with (
                self.subTest(bounds=bounds),
                self.assertRaisesRegex(ValueError, "bounds"),
            ):
                basin.minimize(fun, [0], bounds=bounds)
        with self.assertRaisesRegex(ValueError, "jac.*length"):
            basin.minimize(fun, [0], jac=lambda x: [0, 1])
        with self.assertRaisesRegex(ValueError, "scalar"):
            basin.minimize(lambda x: [0.0], [0])
        with self.assertRaisesRegex(TypeError, "real"):
            basin.minimize(lambda x: np.complex64(0.0j), [0])
        with self.assertRaisesRegex(ValueError, "unknown method"):
            basin.minimize(fun, [0], method="unknown")
        with self.assertRaisesRegex(ValueError, "options"):
            basin.minimize(fun, [0], options={"xatol": 0.1})
        with self.assertRaisesRegex(ValueError, "gtol"):
            basin.minimize(fun, [0], options={"gtol": -1})
        with self.assertRaisesRegex(ValueError, "maxiter"):
            basin.minimize(fun, [0], options={"maxiter": -1})


class LeastSquaresTests(unittest.TestCase):
    def test_dense_analytic_fit_and_counts(self):
        design = np.column_stack((np.ones(5), np.arange(5)))[:, ::-1]
        observed = design @ [2.0, -1.0]
        residual_calls = jacobian_calls = 0

        def fun(x, design, observed):
            nonlocal residual_calls
            residual_calls += 1
            return design @ x - observed

        def jac(x, design, observed):
            nonlocal jacobian_calls
            jacobian_calls += 1
            return design

        result = basin.least_squares(fun, [0, 0], jac=jac, args=(design, observed))
        self.assertIsInstance(result, basin.LeastSquaresResult)
        self.assertTrue(result.success, result.message)
        assert_allclose(result.x, [2, -1], atol=1e-8, rtol=0)
        assert_allclose(result.fun, design @ result.x - observed, atol=1e-14, rtol=0)
        self.assertAlmostEqual(result.cost, 0.5 * (result.fun @ result.fun))
        self.assertEqual(result.nfev, residual_calls)
        self.assertEqual(result.njev, jacobian_calls)

    def test_bound_aware_jacobian_and_fixed_coordinate(self):
        calls = []

        def fun(x):
            self.assertTrue(0 <= x[0] <= 1)
            self.assertEqual(x[1], 3)
            calls.append(x.copy())
            return [x[0] - 2, x[1] - 3]

        result = basin.least_squares(fun, [0, 3], bounds=([0, 3], [1, 3]))
        self.assertTrue(result.success, result.message)
        assert_allclose(result.x, [1, 3], atol=1e-7, rtol=0)
        assert_array_equal(result.fun, result.x - [2, 3])
        self.assertEqual(result.nfev, len(calls))
        self.assertGreater(result.nfev, result.njev)

    def test_all_fixed_and_no_representable_interior(self):
        def jac(x):
            self.fail("A fixed problem must not request a Jacobian")

        fixed = basin.least_squares(lambda x: [x[0]], [1], bounds=(1, 1), jac=jac)
        self.assertTrue(fixed.success, fixed.message)
        assert_array_equal(fixed.fun, [1])
        self.assertEqual((fixed.nfev, fixed.njev), (1, 0))

        def fun(x):
            self.fail("No strictly interior float is available")

        adjacent = basin.least_squares(fun, [1], bounds=(1, np.nextafter(1.0, 2.0)))
        self.assertFalse(adjacent.success)
        self.assertIsNone(adjacent.fun)
        self.assertEqual(adjacent.nfev, 0)

    def test_rejected_trials_keep_the_residual_at_the_published_point(self):
        result = basin.least_squares(
            lambda x: [1 + abs(x[0])], [0], jac=lambda x: [[1]]
        )
        self.assertFalse(result.success)
        self.assertGreater(result.nfev, 1)
        assert_array_equal(result.x, [0])
        assert_array_equal(result.fun, [1])
        self.assertEqual(result.cost, 0.5)

    def test_invalid_shapes_and_infeasible_start(self):
        with self.assertRaisesRegex(ValueError, "inside the bounds"):
            basin.least_squares(lambda x: [0], [2], bounds=(0, 1))
        with self.assertRaisesRegex(ValueError, "shape"):
            basin.least_squares(lambda x: [1, 2], [0], jac=lambda x: [[0, 0]])
        with self.assertRaisesRegex(ValueError, "at least one residual"):
            basin.least_squares(lambda x: [], [0])
        with self.assertRaisesRegex(ValueError, "changed the number"):
            basin.least_squares(lambda x: [1, 1] if x[0] == 0 else [1], [0])


class RootTests(unittest.TestCase):
    def test_root_counts_and_bracket(self):
        points = []

        def fun(x, value):
            points.append(x)
            return x * x - value

        result = basin.root_scalar(fun, args=(2,), bracket=[0, 2], xtol=1e-12)
        self.assertIsInstance(result, basin.RootResult)
        self.assertTrue(result.converged, result.flag)
        self.assertAlmostEqual(result.root, math.sqrt(2), places=11)
        self.assertEqual(result.value, result.root * result.root - 2)
        self.assertLessEqual(result.bracket[0], result.root)
        self.assertLessEqual(result.root, result.bracket[1])
        self.assertEqual(result.function_calls, len(points))

    def test_endpoint_and_iteration_limit(self):
        endpoint = basin.root_scalar(lambda x: x, bracket=(0, 2), maxiter=0)
        self.assertTrue(endpoint.converged)
        self.assertEqual(endpoint.function_calls, 1)
        limited = basin.root_scalar(lambda x: x * x - 2, bracket=(0, 2), maxiter=0)
        self.assertFalse(limited.converged)
        self.assertEqual(limited.iterations, 0)
        self.assertEqual(limited.function_calls, 2)

    def test_invalid_bracket_and_tolerances(self):
        with self.assertRaisesRegex(ValueError, "not bracketed"):
            basin.root_scalar(lambda x: x * x + 1, bracket=(-1, 1))
        with self.assertRaisesRegex(ValueError, "interval"):
            basin.root_scalar(lambda x: x, bracket=(1, 0))
        with self.assertRaisesRegex(ValueError, "non-finite"):
            basin.root_scalar(lambda x: np.inf, bracket=(-1, 1))
        with self.assertRaisesRegex(ValueError, "rtol"):
            basin.root_scalar(lambda x: x, bracket=(-1, 1), rtol=0)


class BindingTests(unittest.TestCase):
    def test_distribution_version(self):
        self.assertEqual(basin.__version__, version("basin-opt"))

    def test_original_exception_and_traceback(self):
        class CallbackError(Exception):
            pass

        fits = (
            lambda callback: basin.minimize(callback, [0]),
            lambda callback: basin.minimize(callback, [0], bounds=[(0, None)]),
            lambda callback: basin.least_squares(lambda x: [1], [0], jac=callback),
            lambda callback: basin.root_scalar(callback, bracket=(-1, 1)),
        )
        for solve in fits:
            expected = CallbackError("failure in Python")

            def failing_callback(x, expected=expected):
                raise expected

            try:
                solve(failing_callback)
            except CallbackError as actual:
                self.assertIs(actual, expected)
                self.assertEqual(
                    traceback.extract_tb(actual.__traceback__)[-1].name,
                    "failing_callback",
                )
            else:
                self.fail("The solver must propagate callback errors")

    def test_concurrent_solves(self):
        def solve(target):
            return basin.minimize(lambda x: (x[0] - target) ** 2, [0])

        with ThreadPoolExecutor(max_workers=2) as pool:
            results = list(pool.map(solve, [2, 7]))
        self.assertTrue(all(result.success for result in results))
        assert_allclose([result.x[0] for result in results], [2, 7], atol=1e-7, rtol=0)

    def test_unaligned_arrays(self):
        def unaligned(shape, values):
            data = bytearray(1 + math.prod(shape) * 8)
            array = np.ndarray(shape, dtype=np.float64, buffer=data, offset=1)
            array[:] = values
            self.assertFalse(array.flags.aligned)
            return array

        result = basin.least_squares(
            lambda x: unaligned((2,), [x[0] - 3, 2 * (x[0] - 3)]),
            unaligned((1,), [1]),
            jac=lambda x: unaligned((2, 1), [[1], [2]]),
        )
        self.assertTrue(result.success, result.message)
        assert_allclose(result.x, [3], atol=1e-8, rtol=0)
