# Benchmarks

Compare solver implementations on shared problems, or compare [linear-algebra backends](./backends/) for a fixed solver and problem.

## Smooth unconstrained optimization

- [Gradient descent](../solvers/first-order/gradient-descent/#benchmarks)
- [Nonlinear conjugate gradient](../solvers/first-order/nonlinear-cg/#benchmarks)
- [BFGS](../solvers/quasi-newton/bfgs/#benchmarks)
- [L-BFGS](../solvers/quasi-newton/l-bfgs/#benchmarks)
- [Trust-region Steihaug](../solvers/trust-region/trust-region-newton/#steihaug-against-argmin)
- [Trust-region dogleg](../solvers/trust-region/trust-region-newton/#dogleg-against-argmin)

## Constrained optimization

- [Projected gradient descent](../solvers/first-order/projected-gradient-descent/#benchmarks)
- [L-BFGS-B](../solvers/quasi-newton/l-bfgs-b/#benchmarks)
- [BOBYQA](../solvers/derivative-free/bobyqa/#benchmarks)
- [SLSQP](../solvers/general-constrained/slsqp/#benchmarks)
- [Barrier method](../solvers/general-constrained/barrier-method/#benchmarks)
- [Augmented Lagrangian](../solvers/general-constrained/augmented-lagrangian-method/#benchmarks)
- [COBYLA](../solvers/derivative-free/cobyla/#benchmarks)

## Derivative-free and global search

- [Nelder–Mead](../solvers/derivative-free/nelder-mead/#benchmarks)
- [NEWUOA](../solvers/derivative-free/newuoa/#benchmarks)
- [DIRECT](../solvers/global-and-stochastic/direct/#benchmarks)
- [Active CMA-ES](../solvers/global-and-stochastic/cma-es/#benchmarks)
- [Differential evolution](../solvers/global-and-stochastic/de/#benchmarks)
- [Particle swarm](../solvers/global-and-stochastic/global-best-pso/#benchmarks)

## Nonlinear least squares

- [Gauss–Newton](../solvers/nonlinear-least-squares/gauss-newton/#benchmarks)
- [Levenberg–Marquardt](../solvers/nonlinear-least-squares/levenberg-marquardt/#benchmarks)
- [Powell dogleg](../solvers/trust-region/trust-region-newton/#powell-dogleg)
- [Trust-region reflective](../solvers/nonlinear-least-squares/trust-region-reflective/#benchmarks)

## Scalar methods

[Brent minimization, golden-section search, and Brent root finding against argmin](./scalar/)
