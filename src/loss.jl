abstract type LossType end
abstract type GradientRegression <: LossType end
abstract type MLE2P <: LossType end # 2-parameters max-likelihood
abstract type QuantileLoss <: LossType end
abstract type Cred <: LossType end

# Each loss is a struct holding its own parameters, built from the learner by `build_loss`.
# The gradient, the metric and the eval penalty dispatch on the instance; the tree code
# dispatches on the loss type, which is what a saved model records. Parameters are Float32,
# as the device kernels take the instance.
struct MSE <: GradientRegression end
struct LambdaRank <: GradientRegression end
struct XENDCG <: GradientRegression end
struct Pearson <: GradientRegression end
struct LogLoss <: GradientRegression end
struct Poisson <: GradientRegression end
struct Gamma <: GradientRegression end
struct Tweedie <: GradientRegression
    rho::Float32
end
struct MLogLoss <: LossType end
struct GaussianMLE <: MLE2P end
struct LogisticMLE <: MLE2P end
struct StudentMLE <: MLE2P
    nu::Float32
end
struct Quantile <: QuantileLoss
    alpha::Float32
end
struct MultiQuantile <: QuantileLoss
    alphas::Vector{Float32}
end
struct MAE <: LossType end
struct CredVar <: Cred end
struct CredStd <: Cred end

const _loss2type_dict = Dict(
    :mse => MSE,
    :lambdarank => LambdaRank,
    :xendcg => XENDCG,
    :pearson => Pearson,
    :logloss => LogLoss,
    :poisson => Poisson,
    :gamma => Gamma,
    :tweedie => Tweedie,
    :mlogloss => MLogLoss,
    :gaussian_mle => GaussianMLE,
    :logistic_mle => LogisticMLE,
    :student_mle  => StudentMLE,
    :quantile => Quantile,
    :multiquantile => MultiQuantile,
    :mae => MAE,
    :cred_var => CredVar,
    :cred_std => CredStd
)

"""
    build_loss(params)
    build_loss(L, params)

The loss instance for the learner `params`, holding the loss's own parameters read from it.
"""
build_loss(params) = build_loss(_loss2type_dict[params.loss], params)
build_loss(::Type{Tweedie}, params) = Tweedie(params.rho)
build_loss(::Type{StudentMLE}, params) = StudentMLE(params.nu)
build_loss(::Type{Quantile}, params) = Quantile(params.alpha)
build_loss(::Type{MultiQuantile}, params) = MultiQuantile(params.alphas)
build_loss(::Type{L}, params) where {L<:LossType} = L()

################################################################################
# Backend-agnostic scalar math.
#
# Everything below is scalars-in / scalars-out, allocation-free and `@inline`d.
# It is called both by the threaded CPU `update_grads!` loops in this file and
# by the KernelAbstractions kernels in `ext/EvoTreesKernelAbstractionsExt/`, so
# that each loss expression has exactly one definition in the package.
#
# `@propagate_inbounds` (rather than plain `@inline`) on the accessors is load
# bearing: without it the caller's `@inbounds` does not reach these bodies, and
# the bounds check survives into device code as a `throw` branch.
################################################################################

Base.@propagate_inbounds _target(y::AbstractVector, k, i) = y[i]
Base.@propagate_inbounds _target(y::AbstractMatrix, k, i) = y[k, i]

@inline gradreg_grad_hess(::MSE, pk, yk) = (2 * (pk - yk), 2 * one(pk))

@inline function gradreg_grad_hess(::LogLoss, pk, yk)
    pred = sigmoid(pk)
    return (pred - yk, pred * (1 - pred))
end

@inline function gradreg_grad_hess(::Poisson, pk, yk)
    pred = exp(pk)
    return (pred - yk, pred)
end

@inline function gradreg_grad_hess(::Gamma, pk, yk)
    pred = exp(pk)
    return (2 * (1 - yk / pred), 2 * yk / pred)
end

@inline function gradreg_grad_hess(loss::Tweedie, pk, yk)
    rho = oftype(pk, loss.rho)
    pred = exp(pk)
    return (
        2 * (pred^(2 - rho) - yk * pred^(1 - rho)),
        2 * ((2 - rho) * pred^(2 - rho) - (1 - rho) * yk * pred^(1 - rho)),
    )
end

@inline mae_grad_hess(pk, yk) = (yk - pk, zero(pk))

@inline function cred_grad_hess(pk, yk)
    d = yk - pk
    return (d, d^2)
end

# Quantile keeps the raw residual in the hessian slot -- it is consumed later
# when computing leaf quantiles -- so the second element is deliberately *not*
# weight-scaled by the caller.
@inline function quantile_grad_diff(pk, yk, alpha)
    diff = yk - pk
    g = diff > 0 ? alpha : (diff < 0 ? alpha - one(alpha) : zero(alpha))
    return (g, diff)
end

# MLogLoss. `isum` is the softmax denominator for observation `i`; it spans all
# K classes and so is accumulated by the caller before this is applied per-class.
@inline function mlogloss_grad_hess(pk, isum, is_target)
    prob = exp(pk) / isum
    return (is_target ? prob - one(prob) : prob, prob * (1 - prob))
end

# Losses computed per observation ignore `group` and forward to the group-free method.
# A group-defined objective defines its own method on this signature instead.
update_grads!(∇, p, y, ::Type{L}, params::EvoTypes, group) where {L} =
    update_grads!(∇, p, y, L, params)

# Base gradients, then the decorrelation penalty on the gradient rows. See docs/src/dcov-design.md.
function update_grads!(∇, p, y, ::Type{L}, params::EvoTypes, group, ctrl) where {L}
    update_grads!(∇, p, y, L, params, group)
    isnothing(ctrl) && return nothing
    λ = hasproperty(params, :ctrl_lambda) ? params.ctrl_lambda : 0.0
    λ > 0 || return nothing
    K = size(p, 1)
    for k in ctrl_rows(L, K)
        _penalize_row!(view(∇, k, :), view(∇, K + k, :), view(∇, 2K + 1, :), view(p, k, :), ctrl, λ)
    end
    return nothing
end

# Penalised rows of `∇`: every output, or each location under `MLE2P`. Hessians are `K` rows below,
# weights in row `2K + 1`.
ctrl_rows(::Type{<:GradientRegression}, K) = 1:K
ctrl_rows(::Type{<:MLE2P}, K) = 1:2:K

# Curvature relative to `:mse`, 1 under `:mse`.
@inline _curvature(h, w) = w > 0 ? h / (2 * w) : zero(h)

_ctrl_grad!(dc::DcorCache, x::AbstractVector) = dcov2_grad!(dc, x)

function _penalize_row!(grow::AbstractVector{T}, hrow::AbstractVector, wrow::AbstractVector,
    prow::AbstractVector, ctrl::DcorCache, λ) where {T}
    g = _ctrl_grad!(ctrl, prow)
    n = length(grow)
    λw = λ * ctrl.wbar
    @inbounds for i in 1:n
        grow[i] += T(λw * n * g[i] * _curvature(hrow[i], wrow[i]))
    end
    return nothing
end

# Penalty gradient of each group, `λ W_g ∂dcov2_g`, into `ctrl.g`, groups in parallel.
function _grouped_grad!(ctrl::GroupedDcorCache, prow::AbstractVector, λ)
    @threads for k in eachindex(ctrl.caches)
        rows = ctrl.rows[k]
        gk = _ctrl_grad!(ctrl.caches[k], view(prow, rows))
        λW = λ * ctrl.Wg[k]
        @inbounds for (j, i) in enumerate(rows)
            ctrl.g[i] = λW * gk[j]
        end
    end
    return ctrl.g
end

function _penalize_row!(grow::AbstractVector{T}, hrow::AbstractVector, wrow::AbstractVector,
    prow::AbstractVector, ctrl::GroupedDcorCache, λ) where {T}
    _grouped_grad!(ctrl, prow, λ)
    # rows of skipped groups carry no penalty
    @inbounds for rows in ctrl.rows, i in rows
        grow[i] += T(ctrl.g[i] * _curvature(hrow[i], wrow[i]))
    end
    return nothing
end

# Several controls: pooled controls run in parallel, within groups the groups do.
function _penalize_row!(grow::AbstractVector{T}, hrow::AbstractVector, wrow::AbstractVector,
    prow::AbstractVector, ctrl::SummedDcorCache{DcorCache}, λ) where {T}
    caches, ω, acc = ctrl.caches, ctrl.weights, ctrl.acc
    @threads for k in eachindex(caches)
        _ctrl_grad!(caches[k], prow)
    end
    _sum_controls!(acc, caches, ω, eachindex(acc))
    n = length(grow)
    λw = λ * ctrl.wbar
    @inbounds for i in 1:n
        grow[i] += T(λw * n * acc[i] * _curvature(hrow[i], wrow[i]))
    end
    return nothing
end

function _penalize_row!(grow::AbstractVector{T}, hrow::AbstractVector, wrow::AbstractVector,
    prow::AbstractVector, ctrl::SummedDcorCache{GroupedDcorCache}, λ) where {T}
    caches, ω, acc = ctrl.caches, ctrl.weights, ctrl.acc
    for c in caches
        _grouped_grad!(c, prow, λ)
    end
    # rows a control skips hold zeros in its gradient
    _sum_controls!(acc, caches, ω, ctrl.rows)
    @inbounds for i in ctrl.rows
        grow[i] += T(acc[i] * _curvature(hrow[i], wrow[i]))
    end
    return nothing
end

function _sum_controls!(acc, caches, ω, rows)
    g1 = caches[1].g
    @inbounds for i in rows
        acc[i] = ω[1] * g1[i]
    end
    for k in 2:length(caches)
        gk = caches[k].g
        @inbounds for i in rows
            acc[i] += ω[k] * gk[i]
        end
    end
    return acc
end

# The metric the eval penalty is added to; other metrics are reported unchanged.
_own_metric(::Type{MSE}) = mse
_own_metric(::Type{LogLoss}) = logloss
_own_metric(::Type{Poisson}) = poisson
_own_metric(::Type{Gamma}) = gamma
_own_metric(::Type{Tweedie}) = tweedie
_own_metric(::Type{GaussianMLE}) = gaussian_mle
_own_metric(::Type{Pearson}) = pearson_mse
_own_metric(::Type) = nothing

# Eval penalty: `_dep_coef(loss) * dcov2(_dep_transform(loss, p), ctrl)`, see docs/src/dcov-design.md.
_dep_transform(::Union{MSE,Gamma,GaussianMLE,Pearson}, p) = p
_dep_transform(::LogLoss, p) = sigmoid(p)
_dep_transform(::Poisson, p) = exp(p)
_dep_transform(loss::Tweedie, p) = exp((2 - loss.rho) * p)
_dep_coef(::Union{MSE,Poisson,Gamma,Pearson}) = 1.0
_dep_coef(::Union{LogLoss,GaussianMLE}) = 0.5
_dep_coef(loss::Tweedie) = 1 / (2 - loss.rho)

# LambdaRank, per Burges' "From RankNet to LambdaRank to LambdaMART". Pairs within a query
# contribute a pairwise logistic cost weighted by the NDCG change a swap would cause. The
# lambdas stay per-document, so K = 1 and the histogram and leaf solver are untouched.
# Cost is quadratic in the size of a query, so very large groups are the pathological case.
# Per-group temporaries, reused across the groups a thread handles. Allocating them per
# group left the gradient churning gigabytes over a fit.
struct LambdaRankScratch
    scores::Vector{Float64}
    rel::Vector{Float64}
    ideal::Vector{Float64}
    disc::Vector{Float64}
    ord::Vector{Int}
    top::Vector{Int}
end
LambdaRankScratch() = LambdaRankScratch(Float64[], Float64[], Float64[], Float64[], Int[], Int[])

# The chunk body is its own function so the `@threads` closure does not box its captures,
# which would otherwise make every per-group call a dynamic dispatch.
function _lambdarank_chunk!(∇::Matrix{T}, p::Matrix{T}, y, group, chunk, ndcg_k::Int) where {T}
    buf = LambdaRankScratch()
    for g in chunk
        _lambdarank_group!(buf, ∇, p, y, group_rows(group, g), ndcg_k)
    end
    return nothing
end

@inline function _lambdarank_pair!(∇::Matrix{T}, a, b, ga, scores, rel, disc, rows, maxdcg) where {T}
    @inbounds begin
        rel[a] > rel[b] || return nothing
        gb = 2.0^rel[b] - 1
        delta = abs((ga - gb) * (disc[a] - disc[b])) / maxdcg
        delta == 0 && return nothing
        ρ = 1 / (1 + exp(scores[a] - scores[b]))
        λ = -ρ * delta
        h = ρ * (1 - ρ) * delta
        ra, rb = rows[a], rows[b]
        ∇[1, ra] += T(λ)
        ∇[1, rb] -= T(λ)
        ∇[2, ra] += T(h)
        ∇[2, rb] += T(h)
    end
    return nothing
end

function _lambdarank_group!(buf::LambdaRankScratch, ∇::Matrix{T}, p::Matrix{T}, y, rows, ndcg_k::Int) where {T}
    n = length(rows)
    n < 2 && return nothing

    scores, rel, ideal = buf.scores, buf.rel, buf.ideal
    ord, disc = buf.ord, buf.disc
    for v in (scores, rel, ideal, disc)
        resize!(v, n)
    end
    @inbounds for (i, r) in enumerate(rows)
        scores[i] = p[1, r]
        rel[i] = y[r]
    end

    copyto!(ideal, rel)
    sort!(ideal; rev=true, alg=QuickSort)
    kk = min(ndcg_k, n)
    maxdcg = 0.0
    @inbounds for i in 1:kk
        maxdcg += (2.0^ideal[i] - 1) / log2(i + 1)
    end
    maxdcg <= 0 && return nothing   # no relevant document, so no ranking signal

    # Positions past k get no discount, so a pair wholly below the cutoff yields a zero delta.
    # Rows tied on both score and relevance share the mean discount of their positions.
    _rank_order!(ord, scores, rel)
    pos = 1
    @inbounds while pos <= n
        stop = pos
        while stop < n && _ties(scores[ord[stop+1]], scores[ord[pos]]) && rel[ord[stop+1]] == rel[ord[pos]]
            stop += 1
        end
        d = 0.0
        for j in pos:stop
            d += j <= ndcg_k ? 1 / log2(j + 1) : 0.0
        end
        d /= stop - pos + 1
        for j in pos:stop
            disc[ord[j]] = d
        end
        pos = stop + 1
    end

    # Skip the zero-delta pairs: a row without a discount only meets the rows with one.
    top = buf.top
    empty!(top)
    if ndcg_k < n
        @inbounds for i in 1:n
            disc[i] != 0 && push!(top, i)
        end
    end
    @inbounds for a in 1:n
        ga = 2.0^rel[a] - 1
        if disc[a] == 0
            for b in top
                _lambdarank_pair!(∇, a, b, ga, scores, rel, disc, rows, maxdcg)
            end
        else
            for b in 1:n
                _lambdarank_pair!(∇, a, b, ga, scores, rel, disc, rows, maxdcg)
            end
        end
    end
    return nothing
end

# Shared by both backends: the GPU path brings its arrays to the host and calls this.
function _lambdarank_grads!(∇::Matrix{T}, p::Matrix{T}, y, group, ndcg_k::Int) where {T}
    fill!(view(∇, 1, :), zero(T))
    fill!(view(∇, 2, :), zero(T))
    ng = ngroups(group)
    @threads for chunk in _group_chunks(ng)
        _lambdarank_chunk!(∇, p, y, group, chunk, ndcg_k)
    end
    @inbounds @threads for i in axes(∇, 2)
        w = ∇[3, i]
        ∇[1, i] *= w
        ∇[2, i] *= w
    end
    return nothing
end

_lambdarank_no_group() = error(
    "`loss = :lambdarank` requires group information. Pass `group_name` when fitting " *
    "from a table, or `group_train` when fitting from a matrix."
)

function update_grads!(∇::Matrix{T}, p::Matrix{T}, y::AbstractVecOrMat, ::Type{LambdaRank}, params::EvoTypes, group) where {T}
    isnothing(group) && _lambdarank_no_group()
    _lambdarank_grads!(∇, p, y, group, params.ndcg_k)
end

# `:pearson`: each group's centred prediction is fitted to its standardised target by weighted
# squared error. See docs/src/pearson-design.md.

_pearson_no_group() = error(
    "`loss = :pearson` requires group information, one group per date for example. Pass " *
    "`group_name` when fitting from a table, or `group_train` when fitting from a matrix."
)

# `(scored, sw, ybar, sy)` of target `k` in one group: weight sum, weighted mean and sd.
function _pearson_group_stats(w, y, rows, k)
    n = length(rows)
    n < 2 && return (false, 0.0, 0.0, 0.0)
    sw = swy = 0.0
    ymin = ymax = _target(y, k, first(rows))
    @inbounds for r in rows
        wr = Float64(w[r])
        yr = _target(y, k, r)
        sw += wr
        swy += wr * yr
        ymin = min(ymin, yr)
        ymax = max(ymax, yr)
    end
    # the Float64 variance of a constant Float32 target can be above 0
    ymin == ymax && return (false, 0.0, 0.0, 0.0)
    ybar = swy / sw
    vy = 0.0
    @inbounds for r in rows
        d = _target(y, k, r) - ybar
        vy += w[r] * d * d
    end
    sy = sqrt(vy / sw)
    sy > 0 || return (false, 0.0, 0.0, 0.0)
    return (true, sw, ybar, sy)
end

_pearson_group_stats(w, y::AbstractVector, rows) = _pearson_group_stats(w, y, rows, 1)

function _pearson_stats_chunk!(stats, scored, w, y, group, chunk, k)
    for g in chunk
        ok, sw, ybar, sy = _pearson_group_stats(w, y, group_rows(group, g), k)
        scored[g, k] = ok
        stats[1, g, k] = sw
        stats[2, g, k] = ybar
        stats[3, g, k] = sy
    end
    return nothing
end

# stats[:, g, k] and scored[g, k] are group g's stats for target k.
function _pearson_stats(w, y, group)
    ng = ngroups(group)
    K = y isa AbstractVector ? 1 : size(y, 1)
    stats = Array{Float64}(undef, 3, ng, K)
    scored = Matrix{Bool}(undef, ng, K)
    chunks = _group_chunks(ng)
    for k in 1:K
        @threads for chunk in chunks
            _pearson_stats_chunk!(stats, scored, w, y, group, chunk, k)
        end
        any(view(scored, :, k)) || error(
            "`loss = :pearson` found no group with at least two rows and a non-constant target" *
            (K > 1 ? " in column $k" : "") * ", so there is nothing to correlate."
        )
    end
    return stats, scored
end

# g and h of output `k` for the groups in `chunk` into rows `k` and `K + k` of `∇`.
function _pearson_write_chunk!(∇::AbstractMatrix{T}, w, p, y, stats, scored, group, chunk, k) where {T}
    K = size(p, 1)
    for g in chunk
        rows = group_rows(group, g)
        if !scored[g, k]
            @inbounds for r in rows
                ∇[k, r] = zero(T)
                ∇[K+k, r] = zero(T)
            end
            continue
        end
        sw, ybar, sy = stats[1, g, k], stats[2, g, k], stats[3, g, k]
        swp = 0.0
        @inbounds for r in rows
            swp += Float64(w[r]) * p[k, r]
        end
        pbar = swp / sw
        @inbounds for r in rows
            w2 = 2 * w[r]
            ∇[k, r] = T(w2 * ((p[k, r] - pbar) - (_target(y, k, r) - ybar) / sy))
            ∇[K+k, r] = T(w2)
        end
    end
    return nothing
end

# Shared by both backends. Output `k` fits target `k` on its own.
function _pearson_grads!(∇::AbstractMatrix, w, p, y, stats, scored, group)
    chunks = _group_chunks(ngroups(group))
    for k in axes(p, 1)
        @threads for chunk in chunks
            _pearson_write_chunk!(∇, w, p, y, stats, scored, group, chunk, k)
        end
    end
    return nothing
end

function _pearson_grads!(∇::AbstractMatrix, p::AbstractMatrix, y::AbstractVecOrMat, group)
    w = view(∇, 2 * size(p, 1) + 1, :)
    stats, scored = _pearson_stats(w, y, group)
    return _pearson_grads!(∇, w, p, y, stats, scored, group)
end

function update_grads!(∇::Matrix{T}, p::Matrix{T}, y::AbstractVecOrMat, ::Type{Pearson}, params::EvoTypes, group) where {T}
    isnothing(group) && _pearson_no_group()
    _pearson_grads!(∇, p, y, group)
    return nothing
end

# XE-NDCG (Bruch, "An Alternative Cross Entropy Loss for Learning-to-Rank", WWW 2021). The paper
# draws the 1/2 of the target 2^grade - 1/2 from [0, 1] each round; it is fixed here. Scratch is
# Float64, as Float32 sums over a large query are too coarse for the metric.
struct XENDCGScratch
    e::Vector{Float64}
    a::Vector{Float64}
end
XENDCGScratch() = XENDCGScratch(Float64[], Float64[])

# Target masses of a query into `a`, scaled by 2^-max(grade) against overflow. Returns their sum.
function _xendcg_target!(a::Vector{Float64}, y, rows)
    resize!(a, length(rows))
    ymax = -Inf
    @inbounds for r in rows
        ymax = max(ymax, Float64(y[r]))
    end
    h = exp2(-ymax) / 2
    tot = 0.0
    @inbounds for (i, r) in enumerate(rows)
        a[i] = exp2(Float64(y[r]) - ymax) - h
        tot += a[i]
    end
    return tot
end

function _xendcg_softmax!(e::Vector{Float64}, p, rows)
    resize!(e, length(rows))
    smax = -Inf
    @inbounds for r in rows
        smax = max(smax, Float64(p[1, r]))
    end
    z = 0.0
    @inbounds for (i, r) in enumerate(rows)
        e[i] = exp(Float64(p[1, r]) - smax)
        z += e[i]
    end
    e ./= z
    return e
end

# A query weighs by the mean of its rows' weights, as for `:ndcg`.
function _xendcg_group!(buf::XENDCGScratch, ∇::Matrix{T}, p::Matrix{T}, y, rows) where {T}
    length(rows) < 2 && return nothing
    tot = _xendcg_target!(buf.a, y, rows)
    ρ = _xendcg_softmax!(buf.e, p, rows)
    w = 0.0
    @inbounds for r in rows
        w += ∇[3, r]
    end
    w /= length(rows)
    @inbounds for (i, r) in enumerate(rows)
        ∇[1, r] = T(w * (ρ[i] - buf.a[i] / tot))
        ∇[2, r] = T(w * ρ[i] * (1 - ρ[i]))
    end
    return nothing
end

function _xendcg_chunk!(∇::Matrix{T}, p::Matrix{T}, y, group, chunk) where {T}
    buf = XENDCGScratch()
    for g in chunk
        _xendcg_group!(buf, ∇, p, y, group_rows(group, g))
    end
    return nothing
end

# Shared by both backends.
function _xendcg_grads!(∇::Matrix{T}, p::Matrix{T}, y, group) where {T}
    fill!(view(∇, 1, :), zero(T))
    fill!(view(∇, 2, :), zero(T))
    @threads for chunk in _group_chunks(ngroups(group))
        _xendcg_chunk!(∇, p, y, group, chunk)
    end
    return nothing
end

_xendcg_no_group() = error(
    "`loss = :xendcg` requires group information. Pass `group_name` when fitting " *
    "from a table, or `group_train` when fitting from a matrix."
)

function update_grads!(∇::Matrix{T}, p::Matrix{T}, y::AbstractVecOrMat, ::Type{XENDCG}, params::EvoTypes, group) where {T}
    isnothing(group) && _xendcg_no_group()
    _xendcg_grads!(∇, p, y, group)
end

function update_grads!(∇::Matrix{T}, p::Matrix{T}, y::AbstractVecOrMat, ::Type{L}, params::EvoTypes) where {T,L<:GradientRegression}
    K = size(p, 1)
    w_row = 2 * K + 1
    loss = build_loss(L, params)
    @threads for i in axes(p, 2)
        @inbounds w = ∇[w_row, i]
        @inbounds for k in 1:K
            g, h = gradreg_grad_hess(loss, p[k, i], _target(y, k, i))
            ∇[k, i] = g * w
            ∇[K+k, i] = h * w
        end
    end
end

# MLogLoss
function update_grads!(∇::Matrix{T}, p::Matrix{T}, y::Vector, ::Type{MLogLoss}, params::EvoTypes) where {T}
    K = size(p, 1)
    @threads for i in eachindex(y)
        isum = zero(T)
        @inbounds for k = 1:K
            isum += exp(p[k, i])
        end
        @inbounds w = ∇[end, i]
        @inbounds for k = 1:K
            g, h = mlogloss_grad_hess(p[k, i], isum, k == y[i])
            ∇[k, i] = g * w
            ∇[k+K, i] = h * w
        end
    end
end

# MAE
function update_grads!(∇::Matrix{T}, p::Matrix{T}, y::AbstractVecOrMat, ::Type{MAE}, params::EvoTypes) where {T}
    K = size(p, 1)
    w_row = 2 * K + 1
    @threads for i in axes(p, 2)
        @inbounds w = ∇[w_row, i]
        @inbounds for k in 1:K
            g, h = mae_grad_hess(p[k, i], _target(y, k, i))
            ∇[k, i] = g * w
            ∇[K+k, i] = h * w
        end
    end
end

# Quantile
function update_grads!(∇::Matrix{T}, p::Matrix{T}, y::AbstractVecOrMat, ::Type{Quantile}, params::EvoTypes) where {T}
    K = size(p, 1)
    w_row = 2 * K + 1
    alpha = build_loss(Quantile, params).alpha
    @threads for i in axes(p, 2)
        @inbounds w = ∇[w_row, i]
        @inbounds for k in 1:K
            g, diff = quantile_grad_diff(p[k, i], _target(y, k, i), alpha)
            ∇[k, i] = g * w
            ∇[K+k, i] = diff
        end
    end
end

# MultiQuantile
function update_grads!(∇::Matrix{T}, p::Matrix{T}, y::Vector{T}, ::Type{MultiQuantile}, params::EvoTypes,) where {T}
    alphas = build_loss(MultiQuantile, params).alphas
    K = length(alphas)
    w_idx = 2 * K + 1
    @threads for i in eachindex(y)
        yi = y[i]
        @inbounds wi = ∇[w_idx, i]
        @inbounds for k in 1:K
            g, diff = quantile_grad_diff(p[k, i], yi, alphas[k])
            ∇[k, i] = g * wi
            ∇[K + k, i] = diff
        end
    end
end

# Credibility-based (`:cred_std`, `:cred_var`). See docs/src/cred-design.md.
function update_grads!(∇::Matrix{T}, p::Matrix{T}, y::AbstractVecOrMat, ::Type{<:Cred}, params::EvoTypes) where {T}
    K = size(p, 1)
    w_row = 2 * K + 1
    @threads for i in axes(p, 2)
        @inbounds w = ∇[w_row, i]
        @inbounds for k in 1:K
            g, h = cred_grad_hess(p[k, i], _target(y, k, i))
            ∇[k, i] = g * w
            ∇[K+k, i] = h * w
        end
    end
end

# Two-parameter MLE. The tree predicts a location and an unconstrained scale
# parameter; the positive scale is `exp(scale_raw)`. Second-order terms
# are Fisher information (expected Hessian). Location and scale are orthogonal,
# so the Fisher matrix is diagonal and positive definite.

# Gaussian N(loc, scale²) — http://jrmeyer.github.io/machinelearning/2017/08/18/mle.html
# `dscale` is d(exp)/d(scale_raw) = exp(scale_raw) = scale, so dscale/scale = 1.
@inline function mle2p_grad_hess(::GaussianMLE, loc, scale_raw, y)
    scale = exp(scale_raw)
    resid = loc - y
    g_loc = resid / scale^2
    g_scale = 1 - resid^2 / scale^2
    h_loc = 1 / scale^2
    h_scale = oftype(scale, 2)
    return (g_loc, g_scale, h_loc, h_scale)
end

# Logistic(loc, scale) — https://en.wikipedia.org/wiki/Logistic_distribution
# `dscale` is d(exp)/d(scale_raw) = scale, so dscale/scale = 1.
@inline function mle2p_grad_hess(::LogisticMLE, loc, scale_raw, y)
    scale = exp(scale_raw)
    z = (y - loc) / scale
    th = tanh(z / 2)
    g_loc = -th / scale
    g_scale = 1 - z * th
    h_loc = 1 / (3 * scale^2)
    h_scale = (oftype(scale, π)^2 + 3) / 9
    return (g_loc, g_scale, h_loc, h_scale)
end

# StudentT(loc, scale, ν fixed) — https://en.wikipedia.org/wiki/Student%27s_t-distribution
# Robust regression with the t likelihood and the ν = 4 default: Lange, Little & Taylor (1989),
# JASA 84(408), 881-896. https://www.tandfonline.com/doi/abs/10.1080/01621459.1989.10478852
@inline function mle2p_grad_hess(loss::StudentMLE, μ, ls, yt)
    ν = oftype(μ, loss.nu)
    inv = exp(-2 * ls)    
    d = μ - yt
    u = d^2 * inv              
    a = (ν + 1) / (ν + u)  
    return (
        d * inv * a,                   
        1 - u * a,                   
        inv * (ν + 1) / (ν + 3),        
        2 * ν / (ν + 3),                
    )
end

# Loss hyperparameters stored in the model's `info`, as set on the learner.
@inline _loss_params(::Type{L}, params) where {L} = (;)
@inline _loss_params(::Type{StudentMLE}, params) = (nu=params.nu,)
@inline _loss_params(::Type{Tweedie}, params) = (rho=params.rho,)

function update_grads!(∇::Matrix{T}, p::Matrix{T}, y::AbstractVecOrMat, ::Type{L}, params::EvoTypes) where {T,L<:MLE2P}
    Y = size(p, 1) ÷ 2
    w_row = 4 * Y + 1
    loss = build_loss(L, params)
    @threads for i in axes(p, 2)
        @inbounds w = ∇[w_row, i]
        @inbounds for t in 1:Y
            gb = 2 * (t - 1)
            hb = 2 * Y + 2 * (t - 1)
            loc = p[2t-1, i]
            scale_raw = p[2t, i]
            g1, g2, h1, h2 = mle2p_grad_hess(loss, loc, scale_raw, _target(y, t, i))
            ∇[gb+1, i] = g1 * w
            ∇[gb+2, i] = g2 * w
            ∇[hb+1, i] = h1 * w
            ∇[hb+2, i] = h2 * w
        end
    end
end

# utility functions
function logit(x::AbstractArray{T}) where {T<:AbstractFloat}
    return logit.(x)
end
@inline function logit(x::T) where {T<:AbstractFloat}
    @fastmath log(x / (1 - x))
end

# A probability can round to 0 or 1 in Float32. Use the same bounds as
# predict! before the first tree, including the round-zero evaluation.
@inline offset_logit(x::T) where {T<:AbstractFloat} = clamp(logit(x), T(-15), T(15))

function sigmoid(x::AbstractArray{T}) where {T<:AbstractFloat}
    return sigmoid.(x)
end
@inline function sigmoid(x::T) where {T<:AbstractFloat}
    @fastmath 1 / (1 + exp(-x))
end

@inline function unconstrain_mle_scale!(offset::AbstractArray)
    @views offset[:, 2:2:end] .= log.(offset[:, 2:2:end])
    return offset
end

# CredVar: ratio of variance
# VHM = E²[X] = (m1 / w)²
# EVPV = E[X²] - E²[X] = m2 / w - VHM
@inline function _cred_Z(::Type{CredVar}, m1, m2, w, ϵ)
    VHM = (m1 / w)^2
    EVPV = max(zero(VHM), m2 / w - VHM)
    denom = VHM + EVPV
    return denom > 0 ? VHM / denom : zero(VHM)
end

# CredStd: ratio of std dev
@inline function _cred_Z(::Type{CredStd}, m1, m2, w, ϵ)
    VHM = (m1 / w)^2
    EVPV = max(zero(VHM), m2 / w - VHM)
    s = sqrt(VHM)
    denom = s + sqrt(EVPV)
    return denom > 0 ? s / denom : zero(VHM)
end
