# Credibility losses: design

This page describes how `loss = :cred_std` and `loss = :cred_var` are defined and computed. For an
illustrated walkthrough, see the [credibility loss tutorial](tutorials/cred-loss.md).

Notation: for a node `I` with rows `i`, weights `w_i ≥ 0`, total weight `w = sum_i w_i`, and
residuals `d_i = y_i - p_i`:

```
m1 = sum_i w_i d_i       μ = m1 / w
m2 = sum_i w_i d_i^2     var = max(0, m2 / w - μ^2)
```

For a split of parent `P` into left and right children `L`, `R`, let `var_P` and `σ_P = sqrt(var_P)`
be the parent residual variance and standard deviation.

## Motivation

Standard `:mse` split gain scales as `w μ^2` and is invariant to local residual dispersion: two
candidate splits with the same mean shift receive the same gain even if one sits in a low-noise
regime and the other in a high-noise regime.

Two-parameter MLE losses (`:gaussian_mle`, `:student_mle`) address heteroscedasticity by fitting
both location `μ(x)` and scale `σ(x)` jointly, but a shared tree must then divide its splits
between location and scale. The credibility losses keep the entire tree structure focused on
predicting `μ(x)` (single-output `K = 1` per target), using local residual volatility solely to
prioritise higher signal-to-noise splits.

## Credibility and variance stabilization

Drawing on Bühlmann credibility, each node combines two moments:

- **VHM** (variance of hypothetical means): `μ^2`
- **EVPV** (expected value of process variance): within-node residual variance `var`, shrunk toward
  the parent variance `var_P`:

```
ν0   = min(0.5, 0.05 * w_P)
EVPV = (w * var + ν0 * var_P) / (w + ν0)
```

Shrinking child variance toward `var_P` with a small prior weight `ν0` solves two problems that an
absolute `max(ϵ, var)` floor cannot:

1. **Small-leaf and tie stability**: for `w = 1` or a child with identical residuals (`var = 0`),
   the unregularised variance collapses to `0` and would assign full credibility `Z = 1` even to a
   near-zero residual. Shrinking toward `var_P` keeps `EVPV` positive and smooth.
2. **Scale equivariance and CPU/GPU parity**: `EVPV` scales strictly as `c^2` when the target is
   scaled by `c`, avoiding distortion on small-scale targets (e.g. `y ~ 1e-5`) where a fixed device
   floor such as `1e-8` would otherwise dominate `var`.

The two credibility ratios are:

```
Z_std = |μ| / (|μ| + sqrt(EVPV))     (:cred_std)
Z_var = μ^2 / (μ^2 + EVPV)           (:cred_var)
```

## Split gain

With regularisation denominator `d(w) = max(ϵ, 1 + lambda + L2 / w)`, the node score is:

```
T_std(I) = Z_std * |m1| / d(w)       = (w / d(w)) * μ^2 / (|μ| + sqrt(EVPV))
T_var(I) = Z_var * w * σ_P / d(w)    = (w / d(w)) * σ_P * μ^2 / (μ^2 + EVPV)
```

and the net split gain is `T(L) + T(R) - T(P)`.

### Why `:cred_var` uses `w * σ_P` instead of `|m1|`

In boosting, most splits after the initial rounds operate in the low-SNR regime (`|μ| << σ`):

| Loss        | Low-SNR node score (`|μ| << σ`) | Volatility penalty |
|:------------|:--------------------------------|:-------------------|
| `:mse`      | `w * μ^2 / 4`                   | none (`σ^0`)       |
| `:cred_std` | `w * μ^2 / σ`                   | linear (`1 / σ`)   |
| `:cred_var` | `σ_P * w * μ^2 / σ^2`           | quadratic (`1/σ^2`)|

Both `T_std` and `T_var` are quadratic in `μ` and linear in `w` at low SNR. Under pure sampling
noise (`|μ| ~ σ / sqrt(w)`), `w * μ^2` is independent of leaf size `w`, preserving `:mse`'s
split-balance geometry under homoscedastic noise. Multiplying `Z_var` by `|m1| = w |μ|` instead
would yield `w |μ|^3 / σ^2 ~ σ / sqrt(w)` under noise, which diverges as `w -> 1` and creates a
severe corner-split overfitting bias.

Multiplying `w * Z_var` by `σ_P` does not change which split wins within a binary node (since `σ_P`
is constant across all candidates of parent `P`), while keeping `:cred_var` in the same target-scale
units as `:cred_std` so `gamma`, oblivious-tree depth sums, and feature `importance` behave
consistently across both losses.

Both `T_std` and `T_var` are jointly convex in `(μ, m2 / w)` when `L2 = 0`, so `T(L) + T(R) >= T(P)`
and `L2 > 0` naturally prunes weak or noisy splits via the parent term `T(P)`.

## Leaf predictions and evaluation metric

Leaf updates use the unshrunk regularised mean residual, identical to `:mse` (up to the factor of 2
in `:mse`'s Hessian):

```
p_leaf = (eta / bagging_size) * m1 / max(ϵ, w + lambda * w + L2)
```

Credibility `Z` is intentionally **not** applied to leaf values: shrinking leaves by `Z` pulls
updates toward zero in noisy regimes where `|μ| << σ`, slowing convergence and producing weak
updates. Because bias initialisation (`mean(y)`), residuals (`y - p`), and leaf updates all target
the conditional mean, the default evaluation metric is `:mse`.

## Choosing between `:cred_std` and `:cred_var`

- **`:cred_var`** (`1 / σ^2`, Fisher/WLS-like precision weighting): preferred when heteroscedasticity
  or skewness is strong and structured (distinct volatility regimes, heavy right-skewed noise).
- **`:cred_std`** (`1 / σ`): more conservative departure from `:mse`; preferred when local variance
  estimates are noisy (small leaves or small datasets) or targets are zero-inflated with many exact
  ties where `1 / σ^2` can over-concentrate splits on near-constant pockets.

## Monotone constraints, multi-target, and GPU parity

Monotone constraints check `m1 / max(ϵ, w + lambda * w + L2)` on both CPU and GPU (matching leaf
predictions). Multi-target (`K > 1`) sums the per-target node scores independently, just as for
`:mse`. Both CPU and GPU execute the same `cred_grad_hess`, `node_gain`, `split_gain`, and
`pred_leaf_cpu!` implementations.
