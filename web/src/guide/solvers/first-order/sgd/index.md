<script setup lang="ts">
    import References from "#lib/docs/References.vue";
</script>

# Stochastic gradient descent

Stochastic gradient descent (SGD) is useful when computing the gradient means
going through a large dataset. It uses a batch of observations to estimate a
gradient and updates the parameters after each batch.

[API reference](https://docs.rs/basin/latest/basin/solver/sgd/struct.Sgd.html)

| Property | Requirement |
| --- | --- |
| Objective | An average of differentiable per-sample losses |
| Evaluations | `CostFunction` and `MiniBatchGradient` |
| Search | Local, from one starting point, with seeded batch shuffling |
| Constraints | Unconstrained |
| Parameters | All four dense vector backends, with `f32` or `f64` |

## When to use it

Batch size trades off the cost of each update against the variation in its
direction. When full gradients are affordable and you need a precise
solution, [L-BFGS](../../quasi-newton/l-bfgs/) can make better use of each
gradient evaluation. [Bottou (2012)](#ref-bottou-2012)

## How it works

Suppose you are fitting a model to a million observations. One full
gradient would use all million before you could update the model. With
SGD, you can make an update after only a batch. Write
$\ell_1,\ldots,\ell_n$ for the individual losses and $B_k$ for the
indices in the current batch. Basin averages the gradients for those
observations and takes a step with learning rate $\alpha$.

$$
g_k = \frac{1}{|B_k|}\sum_{i\in B_k}\nabla \ell_i(x_k),
\qquad x_{k+1} = x_k - \alpha g_k.
$$

This is a fixed-rate form of stochastic approximation
([Robbins and Monro, 1951](#ref-robbins-monro-1951)). Each epoch uses a shuffled
ordering of the samples. Basin draws full batches from it and drops any short
batch at the end.

With [Polyak momentum (1964)](#ref-polyak-1964), the update uses
$v_{k+1} = \beta v_k - \alpha g_k$ and $x_{k+1}=x_k+v_{k+1}$, starting from
$v_0=0$.

## Example

Fit a constant to four observations by minimizing their mean squared error.
The best constant is the sample mean, $2$. The example uses two observations
per step.

<<< ../../../../../../crates/basin/examples/solver_guides/sgd.rs

[View `sgd.rs` on GitHub](https://github.com/jolars/basin/blob/main/crates/basin/examples/solver_guides/sgd.rs)

## Practical considerations

Near a minimum, one batch may pull a parameter in one direction and
the next batch may pull it back. If the iterates keep moving more
than you want at the end of the run, try a smaller learning rate or
a larger batch. A smaller rate also slows progress earlier in the run,
and a larger batch costs more per update.

Basin uses full batches. For example, a batch size of 50 uses all 1,000
observations in an epoch. With a batch size of 64, the last 40 are
skipped after shuffling.

## Implementation

Basin evaluates the full objective at the start and after each epoch by
default. `PointState` shows the most recent point with a full objective
evaluation. To see the latest mini-batch iterate, use `Executor::run_with_solver`
and read `Sgd::working_param`. To publish an evaluated point after every batch,
set `with_cost_eval_every(1)`.

<References :entries='["robbins-monro-1951", "polyak-1964", "bottou-2012"]' />
