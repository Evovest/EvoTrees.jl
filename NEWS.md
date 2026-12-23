# NEWS

## v0.20.2

Saved v0.20.0 / v0.20.1 models remain compatible: the `EvoTree` struct layout is unchanged.

### Internal target scaling (`scale_target`)
- Added `scale_target::Bool = true` on `EvoTreeRegressor`, `EvoTreeMLE`, and `EvoTreeGaussian` (CPU and GPU, single- and multi-target), normalizing targets internally during training so hyperparameters (`L2`, `lambda`, `gamma`, `ctrl_lambda`) behave consistently regardless of target scale:
  - Weighted mean 0 / std 1 for `:mse`, `:mae`, `:quantile`, `:multiquantile`, `:cred_std`, `:cred_var`, `:gaussian_mle`, and `:logistic_mle`.
  - Median and MAD-based scale for `:student_mle` to preserve outlier and heavy-tail robustness.
  - Zero-shift multiplicative scaling by weighted mean for `:gamma` and `:tweedie`.
  - Unchanged (no-op) for `:logloss`, `:mlogloss`, `:poisson`, `:lambdarank`, `:xendcg`, and `:pearson`.
- Predictions, evaluation metrics, `ctrl_lambda` evaluation penalties, `shap` attributions, and `treeplot` leaf labels are automatically unscaled back to original target units (including offset models).
- **Behavioral note:** when `scale_target = true`, `m.bias` and `m.trees[i].pred` are stored in normalized link space, and previously tuned `gamma`, `ctrl_lambda`, or `MLE2P` / `tweedie` `L2` and `lambda` values on non-unit-scale targets will yield different fits. Set `scale_target = false` to restore unscaled training.

### Tweedie power parameter `rho`
- Added `rho` (default `1.5`, strictly in `(1, 2)`) to `EvoTreeRegressor` for `:tweedie` training, evaluation, and decorrelation penalty. The fitted value is persisted in `m.info[:rho]`.

### Multi-output SHAP
- `EvoTrees.shap(m, data)` now supports models with `K > 1` outputs (`EvoTreeClassifier`, `EvoTreeGaussian`, `EvoTreeMLE`, multi-target models, and `:multiquantile`), returning an array of size `[nobs, features, K]`.

### Credibility & Quantile losses
- Stabilized `:cred_std` and `:cred_var` split gains via parent-variance shrinkage for small leaves and zero-variance ties, applied `lambda` consistently in credibility gains and leaves, and changed their default `metric` to `:mse`.
- `:quantile` and `:multiquantile` now use exact weighted quantiles for both bias initialization and leaf values, and reject unsupported `monotone_constraints` (as well as multi-target `:multiquantile`).

### Other fixes
- Computed the `:gini` metric in closed form.
- Validated `monotone_constraints` feature indices and constraint values (`-1`, `0`, `1`) at initialization.
- Clamped `:logloss` offsets before round 0 to match prediction bounds and prevent `Inf` / `NaN` on Float32 boundary probabilities.

## v0.20.1

### Student-t MLE loss (`:student_mle`)
- Added `loss = :student_mle` and `nu` (default `4.0`, `nu > 0`) on `EvoTreeMLE` for robust heavy-tailed probabilistic regression (including $\nu \le 2$), using Fisher information Hessians and median/MAD initialization on CPU and GPU.

### Performance & memory
- `predict` now bins and scores blocks of rows at a time (`PREDICT_BLOCK_ROWS`), avoiding materializing a full binned matrix for large inputs.
- Threaded `predict!` row loops only above `PREDICT_THREAD_MIN` rows, speeding up small-batch inference.
- Allocated per-node split `gains` buffers only when `tree_type = :oblivious`.

### Fixes
- Made `:gini` independent of the order of tied predictions.
- Redrew empty grouped row subsamples instead of aborting the fit.
- Averaged `:pearson_mse` across target columns for multi-target models.
- Passed evaluation metric parameters directly from the learner instead of callback overrides.

## v0.20.0

### Decorrelation penalty
- `ctrl_lambda` penalises the dependence between the predictions and one or more control variables, measured by distance covariance, which also captures nonlinear dependence. Pass the controls to `EvoTrees.fit` with `ctrl_name` on a table or `ctrl_train` alongside `x_train`, and their relative weights with `ctrl_weights`.
- `ctrl_within_group = true` computes the penalty within each group of `group_name` / `group_train`.
- Available for `:mse`, `:logloss`, `:poisson`, `:gamma`, `:tweedie` and `:gaussian_mle` (on the location), on CPU and GPU.
- With evaluation data, the loss's own metric includes the penalty, so early stopping follows the penalised objective. The evaluation data then needs the same controls.
- `ctrl_lambda` scales with the target. Past some `ctrl_lambda * eta` the fit oscillates between rounds, so a larger weight needs a smaller `eta`.

```julia
config = EvoTreeRegressor(; loss=:mse, ctrl_lambda=10.0, ctrl_within_group=true)
m = fit(config, dtrain; target_name="y", group_name="group", ctrl_name=["c1", "c2"])
```

### Model structure
- The intercept is stored on `EvoTree` as `bias::Vector{Float32}` (unconstrained / link space). `trees` holds only boosting rounds, so `length(m.trees) == nrounds * bagging_size` (and is empty when `nrounds = 0`).
- `predict` always applies `bias`, then the first `ntree_limit` trees. `ntree_limit=0` is bias only.
- `treeplot` defaults to `n=1` (the first learned tree).
- `max_depth` is the maximum number of splits on a leaf path (`1` is a split with 2 leaves).

### Plotting
- Tree plots now use a **Makie recipe** instead of Plots.jl / RecipesBase. Load a backend (`CairoMakie` or `GLMakie`) and call `treeplot(model)` or `plot(model, 1)`.
- `RecipesBase` and `NetworkLayout` are no longer dependencies. Layout is computed in EvoTrees; the recipe is a package extension loaded with Makie.
- Split labels show the comparison (`≤` for numeric/ordered features, `=` for unordered categoricals). Multi-output leaves show every predicted parameter.

### XE-NDCG ranking loss
- `loss=:xendcg`: the XE-NDCG listwise ranking loss (Bruch, WWW 2021), linear in the size of each group. `metric` defaults to `:xendcg`, the same loss on the evaluation groups.
- `:lambdarank` and `:xendcg` reject a multi-column target, which `:lambdarank` used to fit on the wrong values.

### Pearson loss
- `loss=:pearson` fits the Pearson correlation between the predictions and the target within each group of `group_name` / `group_train`, so it is only available through `EvoTrees.fit`. `metric` defaults to `:pearson`. A matrix target fits one output per column.
- `loss=:pearson` takes the decorrelation penalty within groups (`ctrl_within_group=true`). The default metric `:pearson` does not include the penalty; `metric=:pearson_mse`, the loss's objective, does.

## v0.18.8

Saved `:gaussian_mle` / `:logistic_mle` models from ≤0.18.7 remain compatible: the unconstrained scale is still `exp(x)`.

### Behavioral changes
- **Multiclass Hessian.** `:mlogloss` now uses the softmax diagonal `p(1-p)`. Retraining a classifier can yield different trees; already-saved models still predict as before.
- **Invalid input now errors** instead of logging and continuing. In particular: a single-level classification target, a non-positive target under `:gamma`, an empty row subsample, and `L2` / `bagging_size` / `early_stopping_rounds` outside their valid ranges.
- **Classification eval labels** are encoded against the training levels. `y_eval` must only contain classes seen in `y_train`; a different level order no longer silently scores the wrong prediction columns.
- **MLJ `update`** continues an existing fit only when `nrounds` is the sole hyper-parameter change (and is not reduced). Any other change triggers a full refit.

### MLE losses: Fisher information
- `:gaussian_mle` and `:logistic_mle` now take Newton steps with the **Fisher information** (expected Hessian) rather than the observed Hessian. The Fisher matrix is diagonal and positive definite for these location-scale families, which stabilizes split finding and leaf weights.
- The unconstrained scale parameter remains `exp(x)`. `predict` still returns the positive scale (`σ` / `s`). User-facing offsets remain the positive scale and are mapped internally with `log`.

### Multi-target regression
- Several losses can now be fit jointly on a vector of targets, with shared tree structure and a vector-valued leaf. Pass a matrix `y_train` of size `(nobs, n_targets)`, matching `x_train`'s `(nobs, nfeats)`, or `target_name=["y1", "y2", ...]` on a table.
- Supported: `:mse`, `:logloss`, `:poisson`, `:gamma`, `:tweedie`, `:mae`, `:quantile`, `:cred_std`, `:cred_var`, `:gaussian_mle`, `:logistic_mle`. Not supported: `:mlogloss`, `:multiquantile`.
- Predictions are `(nobs, n_targets)`. MLE losses return `(nobs, 2 * n_targets)` with interleaved location and positive scale per target.

```julia
config = EvoTreeRegressor(; loss=:mse, nrounds=200)
m = fit(config, dtrain; target_name=["y", "y2"])
pred = m(dtrain)  # size (nobs, 2)
```

### GPU: KernelAbstractions, AMD and Metal
- GPU training is fully on `KernelAbstractions.jl`, sharing loss, metric and split-scan math with the CPU path. Oblivious trees (`tree_type=:oblivious`) are supported on GPU.
- New backends besides NVIDIA/CUDA: AMD/ROCm (`AMDGPU.jl`) and Apple Metal (`Metal.jl`). Load the corresponding package, then set `device` on the learner.
- `device` accepts `:cpu`, `:gpu` / `:cuda` (NVIDIA), `:rocm` / `:amd`, and `:metal`. `:gpu` remains an alias for CUDA.

### Other
- `early_stopping_tolerance`: eval metric must improve by more than this value to reset the early-stopping counter (default `0.0`).
- `EvoTrees.predict_leaf_idx(m, data)`: leaf index of each observation in each tree (`Matrix{UInt32}` of size `(nobs, ntrees)`).
- Quantile eval metric now uses the model's `alpha`. `:logistic_mle` and `:gini` eval metrics match their intended definitions.
- `importance` returns zeros when a model has no splits.

## v0.18


## Refactor of GPU training backend
- Computations are now done through `KernelAbstractions.jl` instead of CUDA specific kernels. Objective is to eventually have full support for AMD / ROCm in addition to current NVIDIA / CUDA devices.
- Important performance increase, notably for larger max depth. Training time is now closely increase linearly with depth. 

### Breaking change: improved reproducibility
- Training returns exactly the same fitted  model for a given learner (ex: `EvoTreeRegressor`). 
- Reproducibility is respected for both `cpu` and `gpu`. However, results may differ between `cpu` and `gpu`. Ie: reproducibility is guaranteed only within the same device type.
- The learner / model constructor (ex: `EvoTreeRegressor`) now has a `seed::Int` argument to set the random seed. Legacy `rng` kwarg will now be ignored.
- The internal random generator is now `Random.Xoshiro` (was previously `Random.MersenneTwister` with `rng::Int`).

### Added node weight information in fitted trees 
- The train weight reaching each of the split/leaf nodes is now stored in the fitted trees. This is accessible via `model.trees[i].w` for the i-th tree in the fitted model. This is notably inteded to support SHAP value computations.

```julia
config = EvoTreeRegressor(; max_depth=3)
m = fit(config; x_train, y_train)
m.trees[2].w

7-element Vector{Float32}:
 8000.0
 5000.0
 3000.0
  750.0
 4250.0
 1250.0
 1750.0
```
