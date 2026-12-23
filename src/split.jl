@inline _term_gh(g, h, w, lambda, L2, ϵ) = g^2 / max(ϵ, h + lambda * w + L2) / 2
@inline _term_shift(g, w, μp, d) = abs(g / w - μp) * w / d

# Prior weight shrinking child variance toward parent variance to stabilize tiny leaves
# and zero-variance ties while preserving scale equivariance across target magnitudes.
@inline _cred_prior_weight(w_p) = min(oftype(w_p, 0.5), oftype(w_p, 0.05) * w_p)

@inline function _cred_evpv(m2, w, vhm, var_p, ν0)
    var_c = max(zero(w), m2 / w - vhm)
    return (w * var_c + ν0 * var_p) / (w + ν0)
end

@inline function _term_cred(::Type{CredStd}, m1, m2, w, var_p, σ_p, ν0, lambda, L2, ϵ)
    μ = m1 / w
    aμ = abs(μ)
    aμ == 0 && return zero(w)
    evpv = _cred_evpv(m2, w, μ * μ, var_p, ν0)
    denom = aμ + sqrt(evpv)
    denom > 0 || return zero(w)
    return (aμ / denom) * abs(m1) / max(ϵ, one(w) + lambda + L2 / w)
end

@inline function _term_cred(::Type{CredVar}, m1, m2, w, var_p, σ_p, ν0, lambda, L2, ϵ)
    μ = m1 / w
    vhm = μ * μ
    (vhm == 0 || σ_p == 0) && return zero(w)
    evpv = _cred_evpv(m2, w, vhm, var_p, ν0)
    denom = vhm + evpv
    denom > 0 || return zero(w)
    return (vhm / denom) * w * σ_p / max(ϵ, one(w) + lambda + L2 / w)
end

"""
    _acc_left!(∑L, h∇, j, bin, n, is_numeric)
    _acc_left!(sums, col, h∇, j, bin, n, NK, is_numeric)

Add histogram bin `bin` of feature `j` at node `n` into the left-side stats.
Numeric features accumulate; categorical features replace with that bin only.

The 1D method writes `∑L`. The 2D method writes column `col` of `sums`
(`NK == 2K + 1`).
"""
Base.@propagate_inbounds function _acc_left!(∑L, h∇, j, bin, n, is_numeric)
    if is_numeric
        for k in eachindex(∑L)
            ∑L[k] += h∇[k, bin, j, n]
        end
    else
        for k in eachindex(∑L)
            ∑L[k] = h∇[k, bin, j, n]
        end
    end
    return nothing
end

Base.@propagate_inbounds function _acc_left!(sums, col::Integer, h∇, j, bin, n, NK::Integer, is_numeric)
    for k in 1:NK
        hk = h∇[k, bin, j, n]
        sums[k, col] = is_numeric ? sums[k, col] + hk : oftype(sums[k, col], hk)
    end
    return nothing
end

"""
    _accumulate_hist_k1(h∇, f, b, node, is_numeric, acc1, acc2, accw)

Register accumulate for `K == 1` (`g`, `h`, `w`). Same numeric/categorical rule
as `_acc_left!`.
"""
Base.@propagate_inbounds function _accumulate_hist_k1(h∇, f, b, node, is_numeric, acc1, acc2, accw)
    if is_numeric
        return (acc1 + h∇[1, b, f, node], acc2 + h∇[2, b, f, node], accw + h∇[3, b, f, node])
    else
        return (h∇[1, b, f, node], h∇[2, b, f, node], h∇[3, b, f, node])
    end
end

"""
    node_gain(::Type{L}, ∑, lambda, L2, ϵ)
    node_gain(::Type{L}, nodes_sum, node, K, lambda, L2, ϵ)

Parent-node gain from stats `∑` (1D) or column `node` of `nodes_sum` (2D).
`ϵ` is supplied by the caller (`eps(T)` on CPU, `1e-8` on GPU).
"""
@inline function node_gain(::Type{L}, ∑, lambda, L2, ϵ::T) where {T,L<:Union{GradientRegression,MLE2P,MLogLoss}}
    K = (length(∑) - 1) ÷ 2
    w = ∑[2K+1]
    gain = zero(T)
    @inbounds for k in 1:K
        gain += _term_gh(∑[k], ∑[K+k], w, lambda, L2, ϵ)
    end
    return gain
end

@inline node_gain(::Type{L}, ∑, lambda, L2, ϵ::T) where {T,L<:Union{MAE,QuantileLoss}} = zero(T)

@inline function node_gain(::Type{L}, ∑, lambda, L2, ϵ::T) where {T,L<:Cred}
    K = (length(∑) - 1) ÷ 2
    w_p = ∑[2K+1]
    w_p > 0 || return zero(T)
    ν0 = _cred_prior_weight(w_p)
    gain = zero(T)
    @inbounds for k in 1:K
        m1, m2 = ∑[k], ∑[K+k]
        μ = m1 / w_p
        var_p = max(zero(T), m2 / w_p - μ * μ)
        gain += _term_cred(L, m1, m2, w_p, var_p, sqrt(var_p), ν0, lambda, L2, ϵ)
    end
    return gain
end

Base.@propagate_inbounds function node_gain(::Type{L}, nodes_sum, node::Integer, K::Int, lambda, L2, ϵ::T) where {T,L<:Union{GradientRegression,MLE2P,MLogLoss}}
    w = nodes_sum[2K+1, node]
    gain = zero(T)
    for k in 1:K
        gain += _term_gh(nodes_sum[k, node], nodes_sum[K+k, node], w, lambda, L2, ϵ)
    end
    return gain
end

Base.@propagate_inbounds node_gain(::Type{L}, nodes_sum, node::Integer, K::Int, lambda, L2, ϵ::T) where {T,L<:Union{MAE,QuantileLoss}} = zero(T)

Base.@propagate_inbounds function node_gain(::Type{L}, nodes_sum, node::Integer, K::Int, lambda, L2, ϵ::T) where {T,L<:Cred}
    w_p = nodes_sum[2K+1, node]
    w_p > 0 || return zero(T)
    ν0 = _cred_prior_weight(w_p)
    gain = zero(T)
    for k in 1:K
        m1, m2 = nodes_sum[k, node], nodes_sum[K+k, node]
        μ = m1 / w_p
        var_p = max(zero(T), m2 / w_p - μ * μ)
        gain += _term_cred(L, m1, m2, w_p, var_p, sqrt(var_p), ν0, lambda, L2, ϵ)
    end
    return gain
end

"""
    split_gain(::Type{L}, ∑, ∑L, w_l, w_r, lambda, L2, ϵ)
    split_gain(::Type{L}, nodes_sum, node, sums, col, K, w_l, w_r, lambda, L2, ϵ)

Left + right child gain. Right stats are `∑ - ∑L` (1D) or
`nodes_sum[:, node] - sums[:, col]` (2D). Net split gain is this value minus
`node_gain` of the parent.
"""
@inline function split_gain(::Type{L}, ∑, ∑L, w_l::T, w_r::T, lambda, L2, ϵ::T) where {T,L<:Union{GradientRegression,MLE2P,MLogLoss}}
    K = (length(∑) - 1) ÷ 2
    gain = zero(T)
    @inbounds for k in 1:K
        g_l, h_l = ∑L[k], ∑L[K+k]
        gain += _term_gh(g_l, h_l, w_l, lambda, L2, ϵ) +
                _term_gh(∑[k] - g_l, ∑[K+k] - h_l, w_r, lambda, L2, ϵ)
    end
    return gain
end

@inline function split_gain(::Type{L}, ∑, ∑L, w_l::T, w_r::T, lambda, L2, ϵ::T) where {T,L<:Union{MAE,QuantileLoss}}
    K = (length(∑) - 1) ÷ 2
    w_p = ∑[2K+1]
    d_l = max(ϵ, 1 + lambda + L2 / w_l)
    d_r = max(ϵ, 1 + lambda + L2 / w_r)
    gain = zero(T)
    @inbounds for k in 1:K
        μp = ∑[k] / w_p
        gain += _term_shift(∑L[k], w_l, μp, d_l) + _term_shift(∑[k] - ∑L[k], w_r, μp, d_r)
    end
    return gain
end

@inline function split_gain(::Type{L}, ∑, ∑L, w_l::T, w_r::T, lambda, L2, ϵ::T) where {T,L<:Cred}
    K = (length(∑) - 1) ÷ 2
    w_p = ∑[2K+1]
    w_p > 0 || return zero(T)
    ν0 = _cred_prior_weight(w_p)
    gain = zero(T)
    @inbounds for k in 1:K
        m1_p, m2_p = ∑[k], ∑[K+k]
        μ_p = m1_p / w_p
        var_p = max(zero(T), m2_p / w_p - μ_p * μ_p)
        σ_p = sqrt(var_p)
        m1_l, m2_l = ∑L[k], ∑L[K+k]
        gain += _term_cred(L, m1_l, m2_l, w_l, var_p, σ_p, ν0, lambda, L2, ϵ) +
                _term_cred(L, m1_p - m1_l, m2_p - m2_l, w_r, var_p, σ_p, ν0, lambda, L2, ϵ)
    end
    return gain
end

Base.@propagate_inbounds function split_gain(::Type{L}, nodes_sum, node::Integer, sums, col::Integer, K::Int, w_l::T, w_r::T, lambda, L2, ϵ::T) where {T,L<:Union{GradientRegression,MLE2P,MLogLoss}}
    gain = zero(T)
    for k in 1:K
        g_l, h_l = sums[k, col], sums[K+k, col]
        gain += _term_gh(g_l, h_l, w_l, lambda, L2, ϵ) +
                _term_gh(nodes_sum[k, node] - g_l, nodes_sum[K+k, node] - h_l, w_r, lambda, L2, ϵ)
    end
    return gain
end

Base.@propagate_inbounds function split_gain(::Type{L}, nodes_sum, node::Integer, sums, col::Integer, K::Int, w_l::T, w_r::T, lambda, L2, ϵ::T) where {T,L<:Union{MAE,QuantileLoss}}
    w_p = nodes_sum[2K+1, node]
    d_l = max(ϵ, 1 + lambda + L2 / w_l)
    d_r = max(ϵ, 1 + lambda + L2 / w_r)
    gain = zero(T)
    for k in 1:K
        μp = nodes_sum[k, node] / w_p
        g_l = sums[k, col]
        gain += _term_shift(g_l, w_l, μp, d_l) + _term_shift(nodes_sum[k, node] - g_l, w_r, μp, d_r)
    end
    return gain
end

Base.@propagate_inbounds function split_gain(::Type{L}, nodes_sum, node::Integer, sums, col::Integer, K::Int, w_l::T, w_r::T, lambda, L2, ϵ::T) where {T,L<:Cred}
    w_p = nodes_sum[2K+1, node]
    w_p > 0 || return zero(T)
    ν0 = _cred_prior_weight(w_p)
    gain = zero(T)
    for k in 1:K
        m1_p, m2_p = nodes_sum[k, node], nodes_sum[K+k, node]
        μ_p = m1_p / w_p
        var_p = max(zero(T), m2_p / w_p - μ_p * μ_p)
        σ_p = sqrt(var_p)
        m1_l, m2_l = sums[k, col], sums[K+k, col]
        gain += _term_cred(L, m1_l, m2_l, w_l, var_p, σ_p, ν0, lambda, L2, ϵ) +
                _term_cred(L, m1_p - m1_l, m2_p - m2_l, w_r, var_p, σ_p, ν0, lambda, L2, ϵ)
    end
    return gain
end

# Leaf value of one output as in `pred_leaf_cpu!`, without the positive `eta / bagging_size` factor.
@inline _leaf_value(::Type{L}, g, h, w, lambda, L2, ϵ) where {L<:Union{GradientRegression,MLE2P}} = -g / max(ϵ, h + lambda * w + L2)
@inline _leaf_value(::Type{L}, g, h, w, lambda, L2, ϵ) where {L<:Union{MAE,Cred}} = g / max(ϵ, w + lambda * w + L2)

# Outputs a monotone constraint applies to: every target, and only its location for `MLE2P`.
@inline _monotone_outputs(::Type{L}, K) where {L<:MLE2P} = 1:2:K
@inline _monotone_outputs(::Type{L}, K) where {L} = 1:K

"""
    monotone_ok(::Type{L}, constraint, ∑, ∑L, w_l, w_r, lambda, L2, ϵ)
    monotone_ok(::Type{L}, constraint, nodes_sum, node, sums, col, K, w_l, w_r, lambda, L2, ϵ)

Whether the left and right leaf values of every constrained output are ordered as
`constraint` asks (`1` increasing, `-1` decreasing). Always `true` when `constraint == 0`.
Stats are laid out as in `split_gain`.
"""
@inline function monotone_ok(::Type{L}, constraint, ∑, ∑L, w_l::T, w_r::T, lambda, L2, ϵ::T) where {T,L}
    constraint == 0 && return true
    K = (length(∑) - 1) ÷ 2
    @inbounds for k in _monotone_outputs(L, K)
        p_l = _leaf_value(L, ∑L[k], ∑L[K+k], w_l, lambda, L2, ϵ)
        p_r = _leaf_value(L, ∑[k] - ∑L[k], ∑[K+k] - ∑L[K+k], w_r, lambda, L2, ϵ)
        ((constraint == 1 && p_l < p_r) || (constraint == -1 && p_l > p_r)) || return false
    end
    return true
end

Base.@propagate_inbounds function monotone_ok(::Type{L}, constraint, nodes_sum, node::Integer, sums, col::Integer, K::Int, w_l::T, w_r::T, lambda, L2, ϵ::T) where {T,L}
    constraint == 0 && return true
    for k in _monotone_outputs(L, K)
        g_l, h_l = sums[k, col], sums[K+k, col]
        p_l = _leaf_value(L, g_l, h_l, w_l, lambda, L2, ϵ)
        p_r = _leaf_value(L, nodes_sum[k, node] - g_l, nodes_sum[K+k, node] - h_l, w_r, lambda, L2, ϵ)
        ((constraint == 1 && p_l < p_r) || (constraint == -1 && p_l > p_r)) || return false
    end
    return true
end

"""
    _init_split_scan(L, h∇, nodes_sum, node, js, f_idx, feattypes, monotone_constraints, lambda, L2, K, ε)

Return `(f, is_numeric, constraint, w_p, gain_p, b_max)` for one `(node, feature)`.
Numeric features scan bins `1:nbins-1`; categorical features scan `1:nbins`.
"""
Base.@propagate_inbounds function _init_split_scan(
    ::Type{L}, h∇, nodes_sum, node, js, f_idx, feattypes, monotone_constraints,
    lambda::T, L2::T, K::Int, ε::T,
) where {T,L}
    f = js[f_idx]
    is_numeric = feattypes[f]
    constraint = monotone_constraints[f]
    w_p = nodes_sum[2*K+1, node]
    gain_p = node_gain(L, nodes_sum, node, K, lambda, L2, ε)
    nbins = size(h∇, 2)
    b_max = is_numeric ? (nbins - 1) : nbins
    return f, is_numeric, constraint, w_p, gain_p, b_max
end

"""
    _clear_split_sums!(sums_temp, temp_idx, K)

Zero column `temp_idx` of `sums_temp` before a `K > 1` feature scan.
"""
Base.@propagate_inbounds function _clear_split_sums!(sums_temp, temp_idx, K)
    if K > 1
        for kk in 1:(2*K+1)
            sums_temp[kk, temp_idx] = zero(eltype(sums_temp))
        end
    end
    return nothing
end
