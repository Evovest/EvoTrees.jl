@inline _metric_value(::MSE, pk, yk) = (pk - yk)^2
@inline _metric_value(::MAE, pk, yk) = abs(pk - yk)

@inline function _metric_value(loss::Quantile, pk, yk)
    alpha = oftype(pk, loss.alpha)
    return alpha * max(yk - pk, zero(pk)) + (1 - alpha) * max(pk - yk, zero(pk))
end

@inline function _metric_value(::LogLoss, pk, yk)
    pred = sigmoid(pk)
    return -yk * log(pred) + (yk - 1) * log(1 - pred)
end

@inline function _metric_value(::Poisson, pk, yk)
    pred = exp(pk)
    ϵ = eps(typeof(pk)(1e-7))
    return 2 * (yk * log(yk / pred + ϵ) + pred - yk)
end

@inline function _metric_value(::Gamma, pk, yk)
    pred = exp(pk)
    return 2 * (log(pred / yk) + yk / pred - 1)
end

@inline function _metric_value(loss::Tweedie, pk, yk)
    rho = oftype(pk, loss.rho)
    pred = exp(pk)
    return 2 * (yk^(2 - rho) / (1 - rho) / (2 - rho) - yk * pred^(1 - rho) / (1 - rho) + pred^(2 - rho) / (2 - rho))
end

function _eval_metric(
    p::AbstractMatrix{T},
    y::AbstractVecOrMat{T},
    w::AbstractVector{T},
    eval::AbstractVector{T},
    loss::LossType,
) where {T}
    K = size(p, 1)
    @threads for i in eachindex(w)
        acc = zero(T)
        @inbounds for k in 1:K
            acc += _metric_value(loss, p[k, i], _target(y, k, i))
        end
        eval[i] = w[i] * acc / K
    end
    return sum(Float64, eval) / sum(Float64, w)
end

mse(p::AbstractMatrix{T}, y::AbstractVecOrMat{T}, w::AbstractVector{T}, eval::AbstractVector{T}; kwargs...) where {T} =
    _eval_metric(p, y, w, eval, MSE())
rmse(p::AbstractMatrix{T}, y::AbstractVecOrMat, w::AbstractVector, eval::AbstractVector; kwargs...) where {T} =
    sqrt(mse(p, y, w, eval::AbstractVector; kwargs...))
mae(p::AbstractMatrix{T}, y::AbstractVecOrMat{T}, w::AbstractVector{T}, eval::AbstractVector{T}; kwargs...) where {T} =
    _eval_metric(p, y, w, eval, MAE())
logloss(p::AbstractMatrix{T}, y::AbstractVecOrMat{T}, w::AbstractVector{T}, eval::AbstractVector{T}; kwargs...) where {T} =
    _eval_metric(p, y, w, eval, LogLoss())

function mlogloss(
    p::AbstractMatrix{T},
    y::AbstractVector{<:Integer},
    w::AbstractVector{T},
    eval::AbstractVector{T};
    kwargs...
) where {T}
    K = size(p, 1)
    @threads for i in eachindex(y)
        isum = zero(T)
        @inbounds for k in 1:K
            isum += exp(p[k, i])
        end
        @inbounds eval[i] = w[i] * (log(isum) - p[y[i], i])
    end
    return sum(Float64, eval) / sum(Float64, w)
end

poisson(p::AbstractMatrix{T}, y::AbstractVecOrMat{T}, w::AbstractVector{T}, eval::AbstractVector{T}; kwargs...) where {T} =
    _eval_metric(p, y, w, eval, Poisson())
gamma(p::AbstractMatrix{T}, y::AbstractVecOrMat{T}, w::AbstractVector{T}, eval::AbstractVector{T}; kwargs...) where {T} =
    _eval_metric(p, y, w, eval, Gamma())
tweedie(p::AbstractMatrix{T}, y::AbstractVecOrMat{T}, w::AbstractVector{T}, eval::AbstractVector{T}; loss=Tweedie(1.5), kwargs...) where {T} =
    _eval_metric(p, y, w, eval, loss)
wmae(p::AbstractMatrix{T}, y::AbstractVecOrMat{T}, w::AbstractVector{T}, eval::AbstractVector{T}; loss=Quantile(0.5), kwargs...) where {T} =
    _eval_metric(p, y, w, eval, loss)

@inline function _mle2p_metric_value(::GaussianMLE, loc, scale_raw, y)
    scale = exp(scale_raw)
    return -(log(scale) + (y - loc)^2 / (2 * scale^2))
end
@inline function _mle2p_metric_value(::LogisticMLE, loc, scale_raw, y)
    scale = exp(scale_raw)
    z = (y - loc) / scale
    az = abs(z)
    return -log(scale) - az - 2 * log1p(exp(-az))
end
@inline function _mle2p_metric_value(loss::StudentMLE, μ, ls, yt, cst)
    ν = oftype(μ, loss.nu)
    u = (yt - μ)^2 * exp(-2 * ls)
    return cst - ls - (ν + 1) / 2 * log1p(u / ν)
end

_student_const(ν) = loggamma((ν + 1) / 2) - loggamma(ν / 2) - 0.5 * log(ν * π)

# Constants a metric precomputes once per call on the host, splatted after `y` in the
# per-observation function. None by default; StudentMLE takes `_student_const(ν)`, which
# needs `loggamma` and so has no device implementation.
@inline _metric_args(::LossType, ::Type{T}) where {T} = ()
@inline _metric_args(loss::StudentMLE, ::Type{T}) where {T} = (T(_student_const(Float64(loss.nu))),)

function _eval_mle2p_metric(
    p::AbstractMatrix{T},
    y::AbstractVecOrMat{T},
    w::AbstractVector{T},
    eval::AbstractVector{T},
    loss::MLE2P,
) where {T}
    Y = size(p, 1) ÷ 2
    args = _metric_args(loss, T)
    @threads for i in eachindex(w)
        acc = zero(T)
        @inbounds for t in 1:Y
            acc += _mle2p_metric_value(loss, p[2t-1, i], p[2t, i], _target(y, t, i), args...)
        end
        eval[i] = w[i] * acc / Y
    end
    return sum(Float64, eval) / sum(Float64, w)
end

gaussian_mle(p::AbstractMatrix{T}, y::AbstractVecOrMat{T}, w::AbstractVector{T}, eval::AbstractVector{T}; kwargs...) where {T} =
    _eval_mle2p_metric(p, y, w, eval, GaussianMLE())
logistic_mle(p::AbstractMatrix{T}, y::AbstractVecOrMat{T}, w::AbstractVector{T}, eval::AbstractVector{T}; kwargs...) where {T} =
    _eval_mle2p_metric(p, y, w, eval, LogisticMLE())
student_mle(p::AbstractMatrix{T}, y::AbstractVecOrMat{T}, w::AbstractVector{T}, eval::AbstractVector{T}; loss::StudentMLE, kwargs...) where {T} =
    _eval_mle2p_metric(p, y, w, eval, loss)

function multiquantile(
    p::AbstractMatrix{T},
    y::AbstractVector{T},
    w::AbstractVector{T},
    eval::AbstractVector{T};
    loss::MultiQuantile,
    kwargs...
) where {T}
    alphas = loss.alphas
    K = length(alphas)
    @assert size(p, 1) == K
    @threads for i in eachindex(y)
        yi = y[i]
        wi = w[i]
        acc = zero(T)
        @inbounds for k in 1:K
            acc += _metric_value(Quantile(alphas[k]), p[k, i], yi)
        end
        eval[i] = wi * acc / K
    end
    return sum(Float64, eval) / sum(Float64, w)
end


# NDCG within a single group, `pred` and `rel` in matching order.
# The chunk bodies live in their own functions so the `@threads` closure does not box the
# captured arrays, which otherwise makes every per-group call a dynamic dispatch.
function _ndcg_chunk!(scores, weights, p, y, w, group, chunk, ndcg_k::Int)
    pred = Float64[]
    rel = Float64[]
    ord = Int[]
    ideal = Float64[]
    for g in chunk
        rows = group_rows(group, g)
        n = length(rows)
        resize!(pred, n)
        resize!(rel, n)
        sw = 0.0
        @inbounds for (i, r) in enumerate(rows)
            pred[i] = p[1, r]
            rel[i] = y[r]
            sw += w[r]
        end
        scores[g] = _ndcg_group!(ord, ideal, pred, rel, ndcg_k)
        weights[g] = sw / n
    end
    return nothing
end

function _pearson_chunk!(scores, weights, p, y, w, group, chunk, K::Int, stride::Int)
    pred = Float64[]
    obs = Float64[]
    wt = Float64[]
    for g in chunk
        rows = group_rows(group, g)
        # each target correlates on its own, then the group takes their mean, matching
        # how the per-observation metrics average over K
        acc = 0.0
        scored = 0
        for k in 1:K
            s = _pearson_group!(pred, obs, wt, p, y, w, rows, k, stride * (k - 1) + 1)
            isnothing(s) && continue
            acc += s
            scored += 1
        end
        scored == 0 && continue
        scores[g] = acc / scored
        sw = 0.0
        @inbounds for r in rows
            sw += w[r]
        end
        weights[g] = sw / length(rows)
    end
    return nothing
end

function _xendcg_metric_chunk!(scores, weights, p, y, w, group, chunk)
    buf = XENDCGScratch()
    for g in chunk
        rows = group_rows(group, g)
        s = _xendcg_group_loss!(buf, p, y, rows)
        isnothing(s) && continue
        scores[g] = s
        sw = 0.0
        @inbounds for r in rows
            sw += w[r]
        end
        weights[g] = sw / length(rows)
    end
    return nothing
end

# One chunk per thread, so per-group scratch can be allocated once per chunk rather than
# once per group. Chunks rather than `threadid()` because tasks may migrate between threads.
function _group_chunks(ng::Int)
    nt = min(Threads.nthreads(), max(ng, 1))
    per = cld(ng, nt)
    return [((c - 1) * per + 1):min(c * per, ng) for c in 1:nt if (c - 1) * per + 1 <= ng]
end

@inline _ties(x, y) = x == y || (isnan(x) && isnan(y))

# Highest prediction first, NaN first as in `sortperm`. A tie puts the less relevant row
# first, so it scores as its worst case whatever the order of the rows.
@inline function _rank_before(pred, rel, a::Int, b::Int)
    pa, pb = pred[a], pred[b]
    _ties(pa, pb) || return isless(pb, pa)
    return rel[a] < rel[b] || (rel[a] == rel[b] && a < b)
end

function _rank_order!(ord::Vector{Int}, pred::AbstractVector, rel::AbstractVector)
    n = length(rel)
    resize!(ord, n)
    @inbounds for i in 1:n
        ord[i] = i
    end
    # QuickSort is in place; the default hybrid allocates scratch on every call
    sort!(ord; alg=QuickSort, lt=(a, b) -> _rank_before(pred, rel, a, b))
    return ord
end

function _ndcg_group!(ord::Vector{Int}, ideal::Vector{Float64}, pred::AbstractVector, rel::AbstractVector, k::Int)
    n = length(rel)
    kk = min(k, n)
    _rank_order!(ord, pred, rel)
    dcg = 0.0
    @inbounds for i in 1:kk
        dcg += (2.0^rel[ord[i]] - 1) / log2(i + 1)
    end
    resize!(ideal, n)
    copyto!(ideal, rel)
    sort!(ideal; rev=true, alg=QuickSort)
    idcg = 0.0
    @inbounds for i in 1:kk
        idcg += (2.0^ideal[i] - 1) / log2(i + 1)
    end
    # All-irrelevant groups score 1.0, matching the convention in the LTRC tutorial.
    return idcg > 0 ? dcg / idcg : 1.0
end

_ndcg_group(pred::AbstractVector, rel::AbstractVector, k::Int) =
    _ndcg_group!(Vector{Int}(undef, length(rel)), Vector{Float64}(undef, length(rel)), pred, rel, k)

"""
    ndcg(p, y, w, eval; group, ndcg_k, kwargs...)

Normalised discounted cumulative gain, computed within each group then averaged over groups.
Requires the group index supplied at fit through `group_name` or `group_eval`. A group's weight
is the mean of its rows' weights, so the default of unit weights leaves every group equally
weighted. Only that group-level weight enters the score: NDCG is defined from the ranking of a
group's documents, so the spread of weights within a group is deliberately ignored. Use `:pearson`
if per-document weights need to count. Tied predictions rank the less relevant document first.
"""
function ndcg(
    p::AbstractMatrix{T},
    y::AbstractVector,
    w::AbstractVector{T},
    eval::AbstractVector{T};
    group=nothing,
    ndcg_k::Int=typemax(Int),
    kwargs...
) where {T}
    isnothing(group) && error(
        "`metric = :ndcg` requires group information. Pass `group_name` when fitting from a " *
        "table, or `group_eval` alongside `x_eval` when fitting from a matrix."
    )
    ng = ngroups(group)
    scores = zeros(Float64, ng)
    weights = zeros(Float64, ng)
    # Groups are row ids rather than boundaries, so a group's rows need not be contiguous and
    # cannot be viewed. Scratch buffers are per chunk instead, so the gather does not allocate
    # once per group.
    @threads for chunk in _group_chunks(ng)
        _ndcg_chunk!(scores, weights, p, y, w, group, chunk, ndcg_k)
    end
    return sum(scores .* weights) / sum(weights)
end

# -sum(t log softmax(p)) is log(sum(exp(p - pmax))) - sum(t (p - pmax)), as t sums to 1.
function _xendcg_group_loss!(buf::XENDCGScratch, p::AbstractMatrix, y, rows)
    length(rows) < 2 && return nothing
    tot = _xendcg_target!(buf.a, y, rows)
    pmax = -Inf
    @inbounds for r in rows
        pmax = max(pmax, Float64(p[1, r]))
    end
    z = 0.0
    tp = 0.0
    @inbounds for (i, r) in enumerate(rows)
        d = Float64(p[1, r]) - pmax
        z += exp(d)
        tp += buf.a[i] / tot * d
    end
    return log(z) - tp
end

"""
    xendcg(p, y, w, eval; group, kwargs...)

The `:xendcg` loss within each group, averaged over groups weighted by their mean row weight.
Groups of one row are left out. Returns a scalar, lower is better.
"""
function xendcg(
    p::AbstractMatrix{T},
    y::AbstractVecOrMat,
    w::AbstractVector{T},
    eval::AbstractVector{T};
    group=nothing,
    kwargs...
) where {T}
    isnothing(group) && error(
        "`metric = :xendcg` requires group information. Pass `group_name` when fitting from a " *
        "table, or `group_eval` alongside `x_eval` when fitting from a matrix."
    )
    y isa AbstractMatrix && size(y, 1) > 1 &&
        error("`metric = :xendcg` takes a single target column, got $(size(y, 1)).")
    minimum(y) >= 0 || error("`metric = :xendcg` requires non-negative grades.")
    ng = ngroups(group)
    scores = zeros(Float64, ng)
    weights = zeros(Float64, ng)
    @threads for chunk in _group_chunks(ng)
        _xendcg_metric_chunk!(scores, weights, p, y, w, group, chunk)
    end
    sw = sum(weights)
    sw > 0 || error("`metric = :xendcg` found no evaluation group with at least two rows.")
    return sum(scores .* weights) / sw
end

# The rows of a group are scattered, so they are gathered once into contiguous scratch and
# the two moment passes then run over that rather than chasing the same scattered reads
# twice. The accumulator is Float64 regardless of `T`, because the centring cancels
# catastrophically in Float32 once predictions sit far from zero.
function _pearson_group!(pred::Vector{Float64}, obs::Vector{Float64}, wt::Vector{Float64},
    p::AbstractMatrix, y, w::AbstractVector, rows, k::Int, prow::Int=k)
    n = length(rows)
    n < 2 && return nothing
    resize!(pred, n)
    resize!(obs, n)
    resize!(wt, n)
    # the gather is scattered and cannot vectorise, so it is kept apart from the arithmetic,
    # which then runs over contiguous scratch
    @inbounds for (i, r) in enumerate(rows)
        pred[i] = p[prow, r]
        obs[i] = _target(y, k, r)
        wt[i] = w[r]
    end
    sw = 0.0
    mp = 0.0
    mo = 0.0
    @inbounds @simd for i in 1:n
        sw += wt[i]
        mp += wt[i] * pred[i]
        mo += wt[i] * obs[i]
    end
    sw <= 0 && return nothing
    mp /= sw
    mo /= sw
    cxy = 0.0
    vp = 0.0
    vo = 0.0
    @inbounds @simd for i in 1:n
        dp = pred[i] - mp
        do_ = obs[i] - mo
        cxy += wt[i] * dp * do_
        vp += wt[i] * dp * dp
        vo += wt[i] * do_ * do_
    end
    # A constant target carries nothing to correlate against, so the group is left out.
    vo <= 0 && return nothing
    # A constant prediction is a failure to discriminate, which scores as no correlation.
    vp <= 0 && return 0.0
    return cxy / sqrt(vp * vo)
end

_pearson_group(p::AbstractMatrix, y, w::AbstractVector, rows, k::Int) =
    _pearson_group!(Float64[], Float64[], Float64[], p, y, w, rows, k)


"""
    pearson(p, y, w, eval; group, kwargs...)

Weighted Pearson correlation between prediction and target, computed within each group then
averaged over groups. Requires the group index supplied at fit through `group_name`,
`eval_group_name` or `group_eval`. Unlike `:ndcg` this uses weights at both levels: a row's
weight enters its own group's correlation, and a group weighs by the mean of its rows' weights.

Groups of fewer than two rows, and groups whose target is constant, carry no signal and are
left out of the average. A group whose prediction is constant while its target is not scores
zero. With multiple targets each is correlated on its own and the group takes their mean.
"""
function pearson(
    p::AbstractMatrix{T},
    y::AbstractVecOrMat{T},
    w::AbstractVector{T},
    eval::AbstractVector{T};
    group=nothing,
    kwargs...
) where {T}
    isnothing(group) && error(
        "`metric = :pearson` requires group information. Pass `group_name` or `eval_group_name` " *
        "when fitting from a table, or `group_eval` alongside `x_eval` when fitting from a matrix."
    )
    # Number of targets, not of prediction rows: an MLE model carries its scale in row 2,
    # which is not something to correlate against the target. Such a model interleaves the two
    # per target, so target `k` predicts into row `2k - 1`. The layout is read off the matrix
    # rather than the loss, to keep the metric free of loss specific arguments.
    K = y isa AbstractMatrix ? size(y, 1) : 1
    stride = size(p, 1) == 2K ? 2 : 1
    ng = ngroups(group)
    scores = zeros(Float64, ng)
    weights = zeros(Float64, ng)
    @threads for chunk in _group_chunks(ng)
        _pearson_chunk!(scores, weights, p, y, w, group, chunk, K, stride)
    end
    sw = sum(weights)
    sw <= 0 && return zero(Float64)
    return sum(scores .* weights) / sw
end

"""
    pearson_mse(p::AbstractMatrix, y::AbstractVecOrMat, w::AbstractVector, eval::AbstractVector; group)

The objective of `loss = :pearson` per unit weight, for predictions `p` of size `(K, n)`: the
weighted squared error of each group's centred prediction against its standardised target, summed
over the groups of `group` with at least two rows and a non-constant target, divided by `sum(w)`,
and averaged over the `K` target columns. Writes each row's term to `eval` and returns a scalar.

With `ctrl_lambda > 0` the logged value adds the decorrelation penalty. Use it for early stopping
under a strong penalty, where `:pearson` stops too early.
"""
function pearson_mse(
    p::AbstractMatrix{T},
    y::AbstractVecOrMat{T},
    w::AbstractVector{T},
    eval::AbstractVector{T};
    group=nothing,
    kwargs...
) where {T}
    isnothing(group) && error(
        "`metric = :pearson_mse` requires group information. Pass `group_name` or `eval_group_name` " *
        "when fitting from a table, or `group_eval` alongside `x_eval` when fitting from a matrix."
    )
    @threads for chunk in _group_chunks(ngroups(group))
        _pearson_mse_chunk!(eval, p, y, w, group, chunk)
    end
    return sum(Float64, eval) / sum(Float64, w)
end

function _pearson_mse_chunk!(eval::AbstractVector{T}, p, y, w, group, chunk) where {T}
    K = size(p, 1)
    for g in chunk
        rows = group_rows(group, g)
        @inbounds for r in rows
            eval[r] = zero(T)
        end
        for k in 1:K
            ok, sw, ybar, sy = _pearson_group_stats(w, y, rows, k)
            swp = 0.0
            @inbounds for r in rows
                swp += Float64(w[r]) * p[k, r]
            end
            pbar = swp / sw
            @inbounds for r in rows
                e = ok ? (p[k, r] - pbar) - (_target(y, k, r) - ybar) / sy : 0.0
                eval[r] += T(w[r] * e * e / K)
            end
        end
    end
    return nothing
end

function gini_raw(p::AbstractVector, y::AbstractVector)
    # With `s` the sum of `y .- minimum(y)` and `a` the same sum weighted by the rank of each
    # prediction, the gini is `a / (s n) - (n + 1) / 2n`. Tied predictions share their mean rank.
    n = length(p)
    n < 2 && return 0.0
    ymin = Float64(minimum(y))
    py = sort!(collect(zip(p, y)); by=first)
    s, a, i = 0.0, 0.0, 1
    while i <= n
        v, sy, j = py[i][1], py[i][2] - ymin, i
        while j < n && py[j+1][1] == v
            j += 1
            sy += py[j][2] - ymin
        end
        s += sy
        a += sy * (i + j) / 2
        i = j + 1
    end
    return a / (s * n) - (n + 1) / 2n
end

# `gini_raw(y, y)` from the sorted targets.
function gini_max(y::AbstractVector)
    n = length(y)
    ys = sort(y)
    ymin = Float64(ys[1])
    s, a = 0.0, 0.0
    for (k, v) in enumerate(ys)
        s += v - ymin
        a += k * (v - ymin)
    end
    return a / (s * n) - (n + 1) / 2n
end

function gini_norm(p::AbstractVector, y::AbstractVector)
    if length(y) < 2
        return 0.0
    end
    return gini_raw(p, y) / gini_max(y)
end

function gini(
    p::AbstractMatrix{T},
    y::AbstractVector{T},
    w::AbstractVector{T},
    eval::AbstractVector{T};
    kwargs...
) where {T}
    return gini_norm(view(p, 1, :), y)
end

const metric_dict = Dict(
    :mse => mse,
    :rmse => rmse,
    :mae => mae,
    :logloss => logloss,
    :mlogloss => mlogloss,
    :poisson_deviance => poisson,
    :poisson => poisson,
    :gamma_deviance => gamma,
    :gamma => gamma,
    :tweedie_deviance => tweedie,
    :tweedie => tweedie,
    :gaussian_mle => gaussian_mle,
    :gaussian => gaussian_mle,
    :logistic_mle => logistic_mle,
    :wmae => wmae,
    :quantile => wmae,
    :multiquantile => multiquantile,
    :gini => gini,
    :student_mle => student_mle,
    :ndcg => ndcg,
    :xendcg => xendcg,
    :pearson => pearson,
    :pearson_mse => pearson_mse,
)

# Parameters the callback passes to the eval metric. A metric with parameters of its own gets
# the instance of its loss, built from the learner like the training loss, so `metric = :tweedie`
# reads `rho` whatever the training loss.
_metric_params(feval, params) = (;)
_metric_params(::typeof(tweedie), params) = (loss=build_loss(Tweedie, params),)
_metric_params(::typeof(wmae), params) = (loss=build_loss(Quantile, params),)
_metric_params(::typeof(multiquantile), params) = (loss=build_loss(MultiQuantile, params),)
_metric_params(::typeof(student_mle), params) = (loss=build_loss(StudentMLE, params),)
_metric_params(::typeof(ndcg), params) = (ndcg_k=params.ndcg_k,)

is_maximise(::typeof(mse)) = false
is_maximise(::typeof(rmse)) = false
is_maximise(::typeof(mae)) = false
is_maximise(::typeof(logloss)) = false
is_maximise(::typeof(mlogloss)) = false
is_maximise(::typeof(poisson)) = false
is_maximise(::typeof(gamma)) = false
is_maximise(::typeof(tweedie)) = false
is_maximise(::typeof(gaussian_mle)) = true
is_maximise(::typeof(logistic_mle)) = true
is_maximise(::typeof(wmae)) = false
is_maximise(::typeof(multiquantile)) = false
is_maximise(::typeof(gini)) = true
is_maximise(::typeof(student_mle)) = true
is_maximise(::typeof(ndcg)) = true
is_maximise(::typeof(xendcg)) = false
is_maximise(::typeof(pearson)) = true
is_maximise(::typeof(pearson_mse)) = false
