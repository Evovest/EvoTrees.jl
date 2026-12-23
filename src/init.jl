"""
    _student_init(y, ν)

Robust starting point for StudentMLE: (median, log σ0) with σ0 from the MAD.
If X ~ μ + σ·t(ν), then MAD(X) = σ·q, q = quantile(TDist(ν), 0.75) (by symmetry), so
σ0 = MAD / q. Valid for every ν > 0 (no finite-variance requirement) and insensitive to
the outliers the t loss is meant to absorb. q ≈ 0.741 at ν=4, 1 at ν=1, → 0.6745 as ν → ∞.
Shared by the CPU and GPU init (y is still a host array at that point on GPU).
"""
function _student_init(y::AbstractVector{T}, ν) where {T}
    isempty(y) && return zero(T), zero(T)
    ymin, ymax = extrema(y)
    ymin == ymax && return T(ymin), zero(T)
    m = median(y)
    mad = median(abs.(y .- m))
    if mad > 0
        σ0 = mad / Distributions.quantile(Distributions.TDist(ν), 0.75)
    else
        # ≥ 50% of targets tied at the median: MAD is 0 and log σ0 would be -Inf.
        sd = length(y) > 1 ? std(y) : zero(T)
        σ0 = sd > 0 ? sd : one(T)
    end
    return T(m), T(log(σ0))
end

"""
    orient_matrix_target(y, nobs)

Bring a matrix target to the internal layout `(n_targets, nobs)`.

The public matrix `fit` API takes `y` as `(nobs, n_targets)`, matching `x_train`
`(nobs, nfeats)`. Gradients are stored `(K, nobs)`, so this permutes once at the
boundary. A matrix that is already `(n_targets, nobs)` (second dim equals `nobs`,
first does not) is left as-is. Vectors are returned unchanged.
"""
function orient_matrix_target(y::AbstractVector, nobs::Integer)
    length(y) == nobs || error(
        "`y` has length $(length(y)) but there are $nobs observations. They must match."
    )
    return y
end
function orient_matrix_target(y::AbstractMatrix, nobs::Integer)
    nrows, ncols = size(y)
    if nrows == nobs
        return permutedims(y)
    elseif ncols == nobs
        return y
    else
        error(
            "`y` has size $(size(y)); one dimension must equal the number of observations ($nobs). " *
            "Pass `(nobs, n_targets)` to match `x_train`."
        )
    end
end

_supports_target_scaling(::Type{L}) where {L} =
    L <: Union{MSE,MAE,QuantileLoss,Cred,MLE2P,Gamma,Tweedie}

_use_target_scaling(::Type{L}, params::EvoTypes) where {L} =
    hasproperty(params, :scale_target) && params.scale_target && _supports_target_scaling(L)

_valid_f32_scale(s::Float64) =
    isfinite(s) && Float64(floatmin(Float32)) <= s <= Float64(floatmax(Float32))

# Weighted mean and standard deviation in Float64.
# Reduces to Statistics.std when weights are uniform and stays invariant to uniform weight scaling.
function _target_mean_std(y::AbstractVector, w::AbstractVector)
    n = length(y)
    n == 0 && return 0.0, 1.0
    sw = sum(Float64, w)
    m = sum(Float64(wi) * Float64(yi) for (yi, wi) in zip(y, w)) / sw
    m = isfinite(Float32(m)) ? m : 0.0
    ymin, ymax = extrema(y)
    (n < 2 || ymin == ymax) && return m, 1.0
    v = sum(Float64(wi) * (Float64(yi) - m)^2 for (yi, wi) in zip(y, w))
    sd = sqrt(v / (sw * (n - 1) / n))
    return m, (_valid_f32_scale(sd) ? sd : 1.0)
end

function _target_mean(y::AbstractVector, w::AbstractVector)
    m = sum(Float64(wi) * Float64(yi) for (yi, wi) in zip(y, w)) / sum(Float64, w)
    return _valid_f32_scale(m) ? m : 1.0
end

function _student_shift_scale(y::AbstractVector, ν)
    m0, ls0 = _student_init(Float64.(y), Float64(ν))
    s = exp(ls0)
    m = isfinite(Float32(m0)) ? m0 : 0.0
    return m, (_valid_f32_scale(s) ? s : 1.0)
end

function _compute_target_scaler(::Type{L}, y_train, w::AbstractVector, params::EvoTypes) where {L}
    _use_target_scaling(L, params) || return nothing
    Y = y_train isa AbstractVector ? 1 : size(y_train, 1)
    shift = zeros(Float64, Y)
    scale = ones(Float64, Y)
    for t in 1:Y
        yt = y_train isa AbstractVector ? y_train : view(y_train, t, :)
        if L <: Union{Gamma,Tweedie}
            shift[t] = 0.0
            scale[t] = _target_mean(yt, w)
        elseif L == StudentMLE
            shift[t], scale[t] = _student_shift_scale(yt, params.nu)
        else
            shift[t], scale[t] = _target_mean_std(yt, w)
        end
    end
    return (shift, scale)
end

function _scale_target(y_train::AbstractVector, shift::Vector{Float64}, scale::Vector{Float64}, ::Type{T}) where {T}
    shift1, scale1 = shift[1], scale[1]
    y = Vector{T}(undef, length(y_train))
    @inbounds for i in eachindex(y_train)
        y[i] = T((Float64(y_train[i]) - shift1) / scale1)
    end
    return y
end

function _scale_target(y_train::AbstractMatrix, shift::Vector{Float64}, scale::Vector{Float64}, ::Type{T}) where {T}
    Y, nobs = size(y_train)
    y = Matrix{T}(undef, Y, nobs)
    @inbounds for i in 1:nobs, t in 1:Y
        y[t, i] = T((Float64(y_train[t, i]) - shift[t]) / scale[t])
    end
    return y
end

# Transform an offset array in place into the model's internal (link + scaled) space.
function _transform_offset!(offset::AbstractArray{T}, ::Type{L}, scaler) where {T,L}
    if L == LogLoss
        offset .= offset_logit.(offset)
    elseif L == Poisson || L == MLogLoss
        offset .= log.(offset)
    elseif L <: Union{Gamma,Tweedie}
        if isnothing(scaler)
            offset .= log.(offset)
        else
            _, scale = scaler
            if offset isa AbstractVector
                offset .= log.(offset) .- T(log(scale[1]))
            else
                for k in axes(offset, 2)
                    @views offset[:, k] .= log.(offset[:, k]) .- T(log(scale[k]))
                end
            end
        end
    elseif L <: MLE2P
        if isnothing(scaler)
            unconstrain_mle_scale!(offset)
        else
            shift, scale = scaler
            for t in eachindex(scale)
                @views offset[:, 2t-1] .= (offset[:, 2t-1] .- T(shift[t])) ./ T(scale[t])
                @views offset[:, 2t] .= log.(offset[:, 2t]) .- T(log(scale[t]))
            end
        end
    elseif !isnothing(scaler)
        shift, scale = scaler
        if offset isa AbstractVector
            offset .= (offset .- T(shift[1])) ./ T(scale[1])
        else
            for k in axes(offset, 2)
                idx = L == MultiQuantile ? 1 : k
                @views offset[:, k] .= (offset[:, k] .- T(shift[idx])) ./ T(scale[idx])
            end
        end
    end
    return offset
end

function _model_scaler(m::EvoTree)
    haskey(m.info, :target_scale) || return nothing
    shift = convert(Vector{Float32}, m.info[:target_shift])
    scale = convert(Vector{Float32}, m.info[:target_scale])
    return (shift, scale)
end

# Response-space unscaling `(shift, scale)` of length K, applied right after `apply_prediction_link!`.
function _pred_unscale_params(m::EvoTree{L,K}) where {L,K}
    scaler = _model_scaler(m)
    isnothing(scaler) && return nothing, nothing
    target_shift, target_scale = scaler
    has_offset = Bool(get(m.info, :has_offset, false))
    k = Int(K)
    if L <: Union{Gamma,Tweedie}
        shift = zeros(Float32, k)
        scale = has_offset ? ones(Float32, k) : copy(target_scale)
    elseif L <: MLE2P
        shift = zeros(Float32, k)
        scale = ones(Float32, k)
        for t in eachindex(target_scale)
            shift[2t-1] = has_offset ? 0.0f0 : target_shift[t]
            scale[2t-1] = target_scale[t]
            scale[2t] = has_offset ? 1.0f0 : target_scale[t]
        end
    elseif L == MultiQuantile
        shift = has_offset ? zeros(Float32, k) : fill(target_shift[1], k)
        scale = fill(target_scale[1], k)
    else
        shift = has_offset ? zeros(Float32, k) : copy(target_shift)
        scale = copy(target_scale)
    end
    return shift, scale
end

# Link-space unscaling `(link_shift, link_scale)` of length K, used by `CallBack`, `shap`, and `plot`.
function _link_unscale_params(m::EvoTree{L,K}) where {L,K}
    scaler = _model_scaler(m)
    isnothing(scaler) && return nothing, nothing
    target_shift, target_scale = scaler
    k = Int(K)
    if L <: Union{Gamma,Tweedie}
        shift = log.(target_scale)
        scale = ones(Float32, k)
    elseif L <: MLE2P
        shift = zeros(Float32, k)
        scale = ones(Float32, k)
        for t in eachindex(target_scale)
            shift[2t-1] = target_shift[t]
            shift[2t] = log(target_scale[t])
            scale[2t-1] = target_scale[t]
        end
    elseif L == MultiQuantile
        shift = fill(target_shift[1], k)
        scale = fill(target_scale[1], k)
    else
        shift = copy(target_shift)
        scale = copy(target_scale)
    end
    return shift, scale
end

"""
    check_features(data, feature_names)

Reject a NaN in any floating-point feature. NaN sorts above every number, so it would be
binned with the largest values: `get_edges` only fails when a NaN lands in its row sample,
leaving fit to error or train silently depending on the sample, and predict bins it silently.
"""
function check_features(x::AbstractMatrix, feature_names)
    eltype(x) <: AbstractFloat || return nothing
    rows = zeros(Int, size(x, 2))
    @threads for j in axes(x, 2)
        i = findfirst(isnan, view(x, :, j))
        rows[j] = isnothing(i) ? 0 : i
    end
    j = findfirst(>(0), rows)
    isnothing(j) || _nan_feature_error(get(feature_names, j, j), rows[j])
    return nothing
end
function check_features(data, feature_names)
    cols = Tables.columns(data)
    rows = zeros(Int, length(feature_names))
    @threads for j in eachindex(feature_names)
        col = Tables.getcolumn(cols, feature_names[j])
        if eltype(col) <: AbstractFloat
            i = findfirst(isnan, col)
            rows[j] = isnothing(i) ? 0 : i
        end
    end
    j = findfirst(>(0), rows)
    isnothing(j) || _nan_feature_error(feature_names[j], rows[j])
    return nothing
end

_nan_feature_error(name, i) = error(
    "Feature $name is NaN at row $i. NaN sorts above every value, so it would be binned with " *
    "the largest ones; impute missing values or flag them in a separate column."
)

"""
    _init_target(::Type{L}, y_train, w, params, offset, ::Type{T})

Shared (device-agnostic) target/bias initialization: validates the target,
derives the output dimension `K`, the converted (and optionally normalized) target `y`
(host arrays; device inits copy to their backend afterwards), the initial bias `μ`,
and the target scaler `(shift, scale)` (or `nothing`).
Mutates `offset` in place into internal link space when provided. Single source of
truth for CPU (`src/init.jl`) and GPU (`ext/.../init.jl`) initialization.
"""
function _init_target(::Type{L}, y_train, w, params, offset, ::Type{T}) where {L,T}
    if (y_train isa AbstractMatrix) && !(L <: Union{GradientRegression, MLE2P, MAE, Quantile, Cred})
        error("Multi-target (matrix target) is supported for gradient-regression losses " *
              "(mse, logloss, poisson, gamma, tweedie), mae, quantile, the MLE losses " *
              "(gaussian_mle, logistic_mle), and credibility losses (cred_var, cred_std). " *
              "Got loss $(params.loss).")
    end
    if L <: QuantileLoss && hasproperty(params, :monotone_constraints) && any(!iszero, values(params.monotone_constraints))
        error("`monotone_constraints` is not supported for `loss = :$(params.loss)`.")
    end
    if eltype(y_train) <: Real
        i = findfirst(!isfinite, y_train)
        isnothing(i) || error(
            "Target must be finite, got $(y_train[i]) at index $i. A non-finite target " *
            "propagates through the initial bias into every gradient and leaf, leaving a " *
            "model that predicts NaN everywhere."
        )
    end
    target_levels = nothing
    target_isordered = false
    @assert (size(y_train, ndims(y_train)) == length(w) && !isempty(w) && minimum(w) > 0)
    scaler = nothing
    if L == LogLoss
        @assert eltype(y_train) <: Real && minimum(y_train) >= 0 && maximum(y_train) <= 1
        if y_train isa AbstractVector
            K = 1
            y = T.(y_train)
            μ = T[logit(mean(y))]
        else
            K = size(y_train, 1)
            y = T.(y_train)
            μ = T[logit(mean(view(y, k, :))) for k in 1:K]
        end
    elseif L in [Poisson, Gamma, Tweedie]
        @assert eltype(y_train) <: Real
        if L == Gamma
            ymin = minimum(y_train)
            ymin <= 0 && error(
                "Gamma regression requires a strictly positive target, got a minimum of $ymin. " *
                "The gamma deviance is undefined at 0."
            )
        elseif L == Tweedie
            ymin = minimum(y_train)
            ymin < 0 && error(
                "Tweedie regression requires a non-negative target, got a minimum of $ymin. " *
                "The tweedie deviance is undefined below 0."
            )
        elseif L == Poisson
            ymin = minimum(y_train)
            ymin < 0 && error(
                "Poisson regression requires a non-negative target, got a minimum of $ymin. " *
                "The poisson deviance is undefined below 0."
            )
        end
        scaler = _compute_target_scaler(L, y_train, w, params)
        y = isnothing(scaler) ? T.(y_train) : _scale_target(y_train, scaler..., T)
        if y isa AbstractVector
            K = 1
            μ = T[log(mean(y))]
        else
            K = size(y, 1)
            μ = T[log(mean(view(y, k, :))) for k in 1:K]
        end
    elseif L == MLogLoss
        if eltype(y_train) <: CategoricalValue
            target_levels = CategoricalArrays.levels(y_train)
            target_isordered = isordered(y_train)
            y = UInt32.(CategoricalArrays.levelcode.(y_train))
        elseif eltype(y_train) <: Integer || eltype(y_train) <: Bool || eltype(y_train) <: String || eltype(y_train) <: Char
            yc = categorical(y_train, levels=sort(unique(y_train)), ordered=false)
            target_levels = CategoricalArrays.levels(yc)
            y = UInt32.(CategoricalArrays.levelcode.(yc))
        else
            error("Invalid target eltype: $(eltype(y_train))")
        end
        K = length(target_levels)
        K < 2 && error(
            "Classification requires a target with at least 2 levels, got $K: " *
            "$(string.(target_levels)). A single-class problem is not meaningful."
        )
        μ = T.(log.(proportions(y, UInt32(1):UInt32(K))))
        μ .-= maximum(μ)
    elseif L == GaussianMLE
        @assert eltype(y_train) <: Real
        scaler = _compute_target_scaler(L, y_train, w, params)
        y = isnothing(scaler) ? T.(y_train) : _scale_target(y_train, scaler..., T)
        if y isa AbstractVector
            K = 2
            lo, hi = extrema(y)
            sd = (length(y) > 1 && lo < hi) ? std(y) : zero(T)
            μ = T[mean(y), log(sd > 0 ? sd : one(T))]
        else
            Y = size(y, 1)
            K = 2 * Y
            μ = T[]
            for t in 1:Y
                yt = view(y, t, :)
                lo, hi = extrema(yt)
                sd = (length(yt) > 1 && lo < hi) ? std(yt) : zero(T)
                push!(μ, mean(yt), log(sd > 0 ? sd : one(T)))
            end
        end
    elseif L == LogisticMLE
        @assert eltype(y_train) <: Real
        scaler = _compute_target_scaler(L, y_train, w, params)
        y = isnothing(scaler) ? T.(y_train) : _scale_target(y_train, scaler..., T)
        if y isa AbstractVector
            K = 2
            lo, hi = extrema(y)
            sd = (length(y) > 1 && lo < hi) ? std(y) : zero(T)
            μ = T[mean(y), log((sd > 0 ? sd : one(T)) * sqrt(3) / π)]
        else
            Y = size(y, 1)
            K = 2 * Y
            μ = T[]
            for t in 1:Y
                yt = view(y, t, :)
                lo, hi = extrema(yt)
                sd = (length(yt) > 1 && lo < hi) ? std(yt) : zero(T)
                push!(μ, mean(yt), log((sd > 0 ? sd : one(T)) * sqrt(3) / π))
            end
        end
    elseif L == StudentMLE
        @assert eltype(y_train) <: Real
        ν = params.nu
        scaler = _compute_target_scaler(L, y_train, w, params)
        y = isnothing(scaler) ? T.(y_train) : _scale_target(y_train, scaler..., T)
        if y isa AbstractVector
            K = 2
            μ = collect(_student_init(y, ν))
        else
            Y = size(y, 1)
            K = 2 * Y
            μ = T[]
            for t in 1:Y
                push!(μ, _student_init(view(y, t, :), ν)...)
            end
        end
    elseif L == MultiQuantile
        @assert eltype(y_train) <: Real
        K = length(params.alphas)
        scaler = _compute_target_scaler(L, y_train, w, params)
        y = isnothing(scaler) ? T.(y_train) : _scale_target(y_train, scaler..., T)
        μ = T.(_weighted_quantile(y, w, params.alphas))
    elseif L == Quantile
        @assert eltype(y_train) <: Real
        scaler = _compute_target_scaler(L, y_train, w, params)
        y = isnothing(scaler) ? T.(y_train) : _scale_target(y_train, scaler..., T)
        if y isa AbstractVector
            K = 1
            μ = T[_weighted_quantile(y, w, params.alpha)]
        else
            K = size(y, 1)
            μ = T[_weighted_quantile(view(y, k, :), w, params.alpha) for k in 1:K]
        end
    elseif L == MAE
        @assert eltype(y_train) <: Real
        scaler = _compute_target_scaler(L, y_train, w, params)
        y = isnothing(scaler) ? T.(y_train) : _scale_target(y_train, scaler..., T)
        if y isa AbstractVector
            K = 1
            μ = T[mean(y)]
        else
            K = size(y, 1)
            μ = T[mean(view(y, k, :)) for k in 1:K]
        end
    elseif L <: Cred
        @assert eltype(y_train) <: Real
        scaler = _compute_target_scaler(L, y_train, w, params)
        y = isnothing(scaler) ? T.(y_train) : _scale_target(y_train, scaler..., T)
        if y isa AbstractVector
            K = 1
            μ = T[mean(y)]
        else
            K = size(y, 1)
            μ = T[mean(view(y, k, :)) for k in 1:K]
        end
    else
        @assert eltype(y_train) <: Real
        if L in (LambdaRank, XENDCG)
            # Scores are relative within a query, so a constant bias cancels.
            @assert minimum(y_train) >= 0 "`:$(params.loss)` requires non-negative graded relevance."
            y_train isa AbstractMatrix && size(y_train, 1) > 1 &&
                error("`:$(params.loss)` takes a single target column, got $(size(y_train, 1)).")
            K = 1
            y = T.(vec(y_train))
            μ = T[0]
        elseif L == Pearson
            # A constant bias does not change a correlation within a group.
            K = y_train isa AbstractVector ? 1 : size(y_train, 1)
            y = T.(y_train)
            i = findfirst(!isfinite, y)
            isnothing(i) || error("`loss = :pearson` needs a target that is finite in Float32, got $(y_train[i]) at index $i.")
            μ = zeros(T, K)
        elseif L <: GradientRegression
            scaler = _compute_target_scaler(L, y_train, w, params)
            y = isnothing(scaler) ? T.(y_train) : _scale_target(y_train, scaler..., T)
            if y isa AbstractVector
                K = 1
                μ = T[mean(y)]
            else
                K = size(y, 1)
                μ = T[mean(view(y, k, :)) for k in 1:K]
            end
        else
            K = 1
            y = T.(y_train)
            μ = [mean(y)]
        end
    end
    !isnothing(offset) && _transform_offset!(offset, L, scaler)
    μ = T.(μ)
    return K, y, μ, target_levels, target_isordered, scaler
end

"""
    check_ctrl(params, ctrl, L, group)

Throw if the controls, groups, learner and loss are not a valid combination.
"""
function check_ctrl(params::EvoTypes, ctrl, ::Type{L}, group) where {L}
    if !isnothing(ctrl) && !hasproperty(params, :ctrl_lambda)
        error("A control variable was given but $(typeof(params)) has no `ctrl_lambda` to weigh " *
              "it with. The decorrelation penalty is available on `EvoTreeRegressor` and `EvoTreeMLE`.")
    end
    lambda = hasproperty(params, :ctrl_lambda) ? params.ctrl_lambda : 0.0
    # the field can be reassigned after construction
    hasproperty(params, :ctrl_lambda) &&
        check_parameter(Float64, lambda, zero(Float64), floatmax(Float64), :ctrl_lambda)
    if lambda > 0 && isnothing(ctrl)
        error("`ctrl_lambda` is $lambda but no control variable was given. Pass `ctrl_name` " *
              "when fitting from a table, or `ctrl_train` alongside `x_train`, to `EvoTrees.fit`; " *
              "the MLJ interface has no way to pass one.")
    end
    within = hasproperty(params, :ctrl_within_group) && params.ctrl_within_group
    if within && !isnothing(ctrl) && isnothing(group)
        error("`ctrl_within_group` is set but no groups were given. Pass `group_name` when " *
              "fitting from a table, or `group_train` alongside `x_train`.")
    end
    # listed explicitly so a new subtype does not inherit the penalty
    if !isnothing(ctrl) && !(L in (MSE, LogLoss, Poisson, Gamma, Tweedie, GaussianMLE, Pearson))
        error("The decorrelation penalty is available for :mse, :logloss, :poisson, :gamma, " *
              ":tweedie, :gaussian_mle and :pearson, not for $(params.loss).")
    end
    # `:pearson` leaves each group's level free, and a penalty over the whole sample would act on it
    if !isnothing(ctrl) && L == Pearson && !within
        error("`loss = :pearson` takes the decorrelation penalty within groups only. " *
              "Set `ctrl_within_group = true`.")
    end
    return nothing
end

"""
    dcor_cache(params, ctrl::Controls, group, w)

A `SummedDcorCache` over the `k` controls, pooled or per group.
"""
function dcor_cache(params::EvoTypes, ctrl::Controls, group, w)
    wbar = _ordered_sum(w) / length(w)
    within = hasproperty(params, :ctrl_within_group) && params.ctrl_within_group
    n = length(first(ctrl.cols))
    if within
        many = length(ctrl.cols) > 1
        caches = [GroupedDcorCache(c, group; w, label=many ? l : nothing) for (c, l) in zip(ctrl.cols, ctrl.labels)]
        kept = falses(n)
        for c in caches, r in c.rows
            kept[r] .= true
        end
        rows = findall(kept)
        return SummedDcorCache(caches, ctrl.weights, zeros(n), rows, wbar)
    else
        caches = [DcorCache(c; wbar) for c in ctrl.cols]
        return SummedDcorCache(caches, ctrl.weights, zeros(n), Int[], wbar)
    end
end
dcor_cache(::EvoTypes, ::Nothing, group, w) = nothing
# a single control as `build_ctrl` returns it
dcor_cache(params::EvoTypes, ctrl::AbstractVector{<:Real}, group, w) =
    dcor_cache(params, Controls([Vector{Float64}(ctrl)], [1.0], ["the control"]), group, w)

"""
    build_ctrl(ctrl_raw, nobs, argname; col=nothing, eval=false)

Validate a control of length `nobs` and return it standardised, as a `Vector{Float64}` on the host.
"""
function build_ctrl(ctrl_raw, nobs::Int, argname::AbstractString; col=nothing, eval=false)
    label = isnothing(col) ? "`$argname`" : "column $col of `$argname`"
    why = eval ? "its dependence on the evaluation set is undefined" : "there is no dependence for the penalty to remove"
    nonmissingtype(eltype(ctrl_raw)) <: Real ||
        error("$label must hold real numbers, got elements of type $(eltype(ctrl_raw)).")
    Missing <: eltype(ctrl_raw) && any(ismissing, ctrl_raw) &&
        error("$label contains missing values. Replace them before passing it.")
    ctrl = Vector{Float64}(vec(ctrl_raw))
    length(ctrl) == nobs ||
        error("$label has length $(length(ctrl)) but there are $nobs observations.")
    length(ctrl) >= 4 ||
        error("$label needs at least 4 observations for a distance covariance, got $(length(ctrl)).")
    all(isfinite, ctrl) || error("$label contains a non-finite value.")
    # `extrema`, unlike `allequal`, sees `0.0` and `-0.0` as equal
    lo, hi = extrema(ctrl)
    lo < hi ||
        error("$label is constant, so $why.")
    # at most one value either side of a tie gives zero distance variance
    s = sort(ctrl)
    s[2] < s[end-1] ||
        error("$label has every value tied but at most one either side of them, so its distance " *
              "variance is zero and $why.")
    m, sd = _ordered_mean_std(ctrl)
    isfinite(sd) && sd > 0 ||
        error("$label has a standard deviation of $sd, which cannot be used to scale it. " *
              "Rescale the column before passing it.")
    ctrl .= (ctrl .- m) ./ sd
    return ctrl
end

"""
    build_ctrl_weights(ctrl_weights, k)

Validated weights of the `k` controls as a `Vector{Float64}`, ones by default.
"""
function build_ctrl_weights(ctrl_weights, k::Int)
    isnothing(ctrl_weights) && return ones(k)
    ctrl_weights isa AbstractVector && all(v -> v isa Real, ctrl_weights) ||
        error("`ctrl_weights` must be a vector of real numbers, one per control.")
    length(ctrl_weights) == k ||
        error("`ctrl_weights` has $(length(ctrl_weights)) entries but there are $k controls.")
    ω = Float64.(ctrl_weights)
    all(v -> isfinite(v) && v > 0, ω) ||
        error("`ctrl_weights` must be positive and finite, got $(ctrl_weights).")
    return ω
end

"""
    build_ctrls(ctrl_train, nobs, ctrl_weights; argname="ctrl_train", eval=false)

`Controls` from a vector of length `nobs` or a matrix of size `(nobs, k)`.
"""
function build_ctrls(ctrl_train, nobs::Int, ctrl_weights; argname="ctrl_train", eval=false)
    if ctrl_train isa AbstractMatrix
        size(ctrl_train, 1) == nobs ||
            error("`$argname` has $(size(ctrl_train, 1)) rows but there are $nobs observations. " *
                  "Pass one row per observation and one column per control.")
        size(ctrl_train, 2) >= 1 || error("`$argname` has no columns.")
        js = axes(ctrl_train, 2)
        cols = [build_ctrl(view(ctrl_train, :, j), nobs, argname; col=j, eval) for j in js]
        labels = ["column $j of `$argname`" for j in js]
    else
        cols = [build_ctrl(ctrl_train, nobs, argname; eval)]
        labels = ["`$argname`"]
    end
    return Controls(cols, build_ctrl_weights(ctrl_weights, length(cols)), labels)
end

"""
    build_ctrls(dtrain, ctrl_name, nobs, ctrl_weights)

`Controls` from the columns of `dtrain` named by `ctrl_name`, one name or a vector of names.
"""
function build_ctrls(dtrain, ctrl_name, nobs::Int, ctrl_weights)
    if ctrl_name isa AbstractVector
        names = Symbol.(ctrl_name)
        isempty(names) && error("`ctrl_name` is empty. Pass at least one column name.")
        allunique(names) || error("`ctrl_name` names the same column more than once.")
        cols = [build_ctrl(Tables.getcolumn(dtrain, nm), nobs, "ctrl_name"; col="`$nm`") for nm in names]
        labels = ["column `$nm` of `ctrl_name`" for nm in names]
    else
        cols = [build_ctrl(Tables.getcolumn(dtrain, Symbol(ctrl_name)), nobs, "ctrl_name")]
        labels = ["`ctrl_name`"]
    end
    return Controls(cols, build_ctrl_weights(ctrl_weights, length(cols)), labels)
end

function build_monotone_constraints(params::EvoTypes, nfeats::Int)
    monotone_constraints = zeros(Int32, nfeats)
    hasproperty(params, :monotone_constraints) || return monotone_constraints
    for (k, v) in params.monotone_constraints
        1 <= k <= nfeats || error("`monotone_constraints` has feature index $k, but the data has $nfeats features.")
        v in (-1, 0, 1) || error("`monotone_constraints` values must be -1, 0 or 1, got $v for feature $k.")
        monotone_constraints[k] = v
    end
    return monotone_constraints
end

function init_core(params::EvoTypes, ::Type{CPU}, data, feature_names, y_train, w, offset, group=nothing, ctrl=nothing)

    # binarize data into quantiles
    rng = Xoshiro(params.seed)

    edges, featbins, feattypes = get_edges(data; feature_names, nbins=params.nbins, rng)
    x_bin = binarize(data; feature_names, edges)
    x_bin_T = permutedims(x_bin)
    nobs, nfeats = size(x_bin)

    T = Float32
    L = _loss2type_dict[params.loss]

    K, y, μ, target_levels, target_isordered, scaler = _init_target(L, y_train, w, params, offset, T)
    check_ctrl(params, ctrl, L, group)
    ctrl = dcor_cache(params, ctrl, group, w)

    # force a neutral/zero bias when offset is specified
    !isnothing(offset) && (μ .= 0)
    @assert (size(y, ndims(y)) == length(w) && minimum(w) > 0)

    # initialize preds
    pred = zeros(T, K, nobs)
    pred .= μ
    !isnothing(offset) && (pred .+= offset')

    # initialize gradients
    ∇ = zeros(T, 2 * K + 1, nobs)
    ∇[end, :] .= w

    # initialize indexes
    mask_cond = zeros(UInt8, nobs)
    is = zeros(UInt32, nobs)
    left = zeros(UInt32, nobs)
    right = zeros(UInt32, nobs)
    js = zeros(UInt32, ceil(Int, params.colsample * nfeats))

    monotone_constraints = build_monotone_constraints(params, nfeats)

    # model info
    info = Dict{Symbol,Any}(
        :nrounds => 0,
        :feature_names => feature_names,
        :target_levels => target_levels,
        :target_isordered => target_isordered,
        :edges => edges,
        :featbins => featbins,
        :feattypes => feattypes,
        :has_offset => !isnothing(offset),
    )
    if !isnothing(scaler)
        target_shift, target_scale = scaler
        info[:target_shift] = Float32.(target_shift)
        info[:target_scale] = Float32.(target_scale)
    end
    merge!(info, pairs(_loss_params(L, params)))

    # `h∇` is indexed by splittable node; `TrainNode` also exists for leaves (∑ / pred).
    n_hist = 2^params.max_depth - 1
    n_nodes = 2^(params.max_depth + 1) - 1
    nbins = params.nbins
    h∇ = zeros(Float64, 2 * K + 1, nbins, nfeats, n_hist)
    # `gains` is only read by the oblivious grower, on splittable nodes.
    n_gains = params.tree_type == :oblivious ? n_hist : 0
    nodes = [TrainNode(zero(Float64), view(is, 1:0), zeros(Float64, 2 * K + 1), zeros(Float64, 2 * K + 1), view(h∇, :, :, :, min(n, n_hist)), n <= n_gains ? zeros(nbins, nfeats) : zeros(0, 0)) for n = 1:n_nodes]
    m = EvoTree{L,K}(L, K, μ, info)

    # build cache
    Y = typeof(y)
    N = typeof(first(nodes))
    H = typeof(h∇)
    G = typeof(group)
    cache = CacheBaseCPU{Y,N,H,G}(
        rng,
        K,
        x_bin,
        x_bin_T,
        y,
        w,
        pred,
        nodes,
        mask_cond,
        is,
        left,
        right,
        js,
        ∇,
        h∇,
        feature_names,
        featbins,
        feattypes,
        monotone_constraints,
        group,
        ctrl,
    )
    return m, cache
end

"""
    init(
        params::EvoTypes,
        dtrain,
        device::Type{<:Device}=CPU;
        target_name,
        feature_names=nothing,
        weight_name=nothing,
        offset_name=nothing,
        group_name=nothing,
        ctrl_name=nothing,
        ctrl_weights=nothing
    )

Initialise EvoTree. `group_name`, `ctrl_name` and `ctrl_weights` are as in `EvoTrees.fit`.
"""
function init(
    params::EvoTypes,
    dtrain,
    device::Type{<:Device}=CPU;
    target_name,
    feature_names=nothing,
    weight_name=nothing,
    offset_name=nothing,
    group_name=nothing,
    ctrl_name=nothing,
    ctrl_weights=nothing
)

    # set feature_names
    schema = Tables.schema(dtrain)
    _weight_name = isnothing(weight_name) ? Symbol("") : Symbol(weight_name)
    _offset_name = isnothing(offset_name) ? Symbol("") : Symbol(offset_name)
    _group_name = isnothing(group_name) ? Symbol("") : Symbol(group_name)
    _ctrl_names = isnothing(ctrl_name) ? Symbol[] : ctrl_name isa AbstractVector ? Symbol.(ctrl_name) : [Symbol(ctrl_name)]
    _target_names = target_name isa AbstractVector ? Symbol.(target_name) : [Symbol(target_name)]
    if isnothing(feature_names)
        feature_names = Symbol[]
        for i in eachindex(schema.names)
            if schema.types[i] <: Union{Real,CategoricalValue}
                push!(feature_names, schema.names[i])
            end
        end
        feature_names = setdiff(feature_names, union(_target_names, [_weight_name], [_offset_name], [_group_name], _ctrl_names))
    else
        isa(feature_names, String) ? feature_names = [feature_names] : nothing
        feature_names = Symbol.(feature_names)
        @assert isa(feature_names, Vector{Symbol})
        @assert all(feature_names .∈ Ref(schema.names))
        for name in feature_names
            @assert schema.types[findfirst(name .== schema.names)] <: Union{Real,CategoricalValue}
        end
    end
    check_features(dtrain, feature_names)

    T = Float32
    nobs = length(Tables.getcolumn(dtrain, 1))
    y_train = length(_target_names) == 1 ?
        Tables.getcolumn(dtrain, _target_names[1]) :
        permutedims(reduce(hcat, [Tables.getcolumn(dtrain, t) for t in _target_names]))
    w = isnothing(weight_name) ? ones(T, nobs) : Vector{T}(Tables.getcolumn(dtrain, _weight_name))
    offset = isnothing(offset_name) ? nothing : Array{T}(Tables.getcolumn(dtrain, _offset_name))
    group = isnothing(group_name) ? nothing : build_group_index(Tables.getcolumn(dtrain, _group_name), nobs, "group_name")
    isnothing(ctrl_name) && !isnothing(ctrl_weights) &&
        error("`ctrl_weights` was given without a control variable. Pass `ctrl_name` with it.")
    ctrl = isnothing(ctrl_name) ? nothing : build_ctrls(dtrain, ctrl_name, nobs, ctrl_weights)

    m, cache = init_core(params, device, dtrain, feature_names, y_train, w, offset, group, ctrl)

    m.info[:target_names] = _target_names
    m.info[:group_name] = isnothing(group_name) ? nothing : _group_name
    m.info[:ctrl_names] = _ctrl_names

    return m, cache
end

# This should be different on CPUs and GPUs
device_ones(::Type{<:CPU}, ::Type{T}, n::Int) where {T} = ones(T, n)
device_array_type(::Type{<:CPU}) = Array

"""
    init(
        params::EvoTypes,
        x_train::AbstractMatrix,
        y_train::AbstractVecOrMat,
        device::Type{<:Device}=CPU;
        feature_names=nothing,
        w_train=nothing,
        offset_train=nothing,
        group_train=nothing,
        ctrl_train=nothing,
        ctrl_weights=nothing
    )

Initialise EvoTree. `group_train`, `ctrl_train` and `ctrl_weights` are as in `EvoTrees.fit`.
"""
function init(
    params::EvoTypes,
    x_train::AbstractMatrix,
    y_train::AbstractVecOrMat,
    device::Type{<:Device}=CPU;
    feature_names=nothing,
    w_train=nothing,
    offset_train=nothing,
    group_train=nothing,
    ctrl_train=nothing,
    ctrl_weights=nothing
)

    # initialize model and cache
    feature_names = isnothing(feature_names) ? [Symbol("feat_$i") for i in axes(x_train, 2)] : Symbol.(feature_names)
    @assert length(feature_names) == size(x_train, 2)
    check_features(x_train, feature_names)

    T = Float32
    nobs = size(x_train, 1)
    y_train = orient_matrix_target(y_train, nobs)
    w = isnothing(w_train) ? ones(T, nobs) : Vector{T}(w_train)
    offset = isnothing(offset_train) ? nothing : Array{T}(offset_train)
    group = isnothing(group_train) ? nothing : build_group_index(group_train, nobs, "group_train")

    isnothing(ctrl_train) && !isnothing(ctrl_weights) &&
        error("`ctrl_weights` was given without a control variable. Pass `ctrl_train` with it.")
    ctrl = isnothing(ctrl_train) ? nothing : build_ctrls(ctrl_train, nobs, ctrl_weights)
    m, cache = init_core(params, device, x_train, feature_names, y_train, w, offset, group, ctrl)

    return m, cache
end