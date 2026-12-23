using Test
using Statistics
using Random
using CategoricalArrays
using EvoTrees
using EvoTrees: fit, predict, predict_leaf_idx

# Expected raw score of output `k` that shap values are measured from: the bias plus each
# tree's cover-weighted mean leaf value, mapped to the output's link scale.
function shap_base(m, k=1)
    b = Float64(m.bias[k])
    for tree in m.trees, i in eachindex(tree.split)
        is_leaf = !tree.split[i] && (i == 1 || tree.split[i>>1])
        is_leaf && (b += tree.pred[k, i] * tree.w[i] / tree.w[1])
    end
    lshift, lscale = EvoTrees._link_unscale_params(m)
    return isnothing(lshift) ? b : Float64(lshift[k]) + Float64(lscale[k]) * b
end

# Raw (link scale) score of output `k` for each row, from the leaves `predict` routes it to.
function raw_score(m, data, k=1)
    leaf = predict_leaf_idx(m, data)
    lshift, lscale = EvoTrees._link_unscale_params(m)
    sh = isnothing(lshift) ? 0.0 : Float64(lshift[k])
    sc = isnothing(lscale) ? 1.0 : Float64(lscale[k])
    return [sh + sc * (m.bias[k] + sum(Float64(m.trees[j].pred[k, leaf[i, j]]) for j in eachindex(m.trees))) for i in axes(leaf, 1)]
end

softmax_rows(R) = (E = exp.(R .- maximum(R; dims=2)); E ./ sum(E; dims=2))
mle_link(R) = hcat(R[:, 1], exp.(R[:, 2]))

@testset "shap" begin

    Random.seed!(123)
    nobs = 2_000
    x1, x2 = randn(nobs), randn(nobs)
    lev = rand(["a", "b", "c", "d", "e"], nobs)
    effect = Dict("a" => -1.0, "b" => 0.5, "c" => 1.5, "d" => -0.5, "e" => 0.0)
    y = x1 .+ 0.5 .* x2 .+ [effect[l] for l in lev] .+ 0.1 .* randn(nobs)

    cases = [
        ("numeric", (x1=x1, x2=x2, y=y), :mse, :binary),
        ("categorical", (x1=x1, x2=x2, c=categorical(lev), y=y), :mse, :binary),
        ("ordered categorical", (x1=x1, x2=x2, c=categorical(lev; ordered=true), y=y), :mse, :binary),
        ("Bool", (x1=x1, x2=x2, c=lev .== "c", y=y), :mse, :binary),
        ("categorical, oblivious", (x1=x1, x2=x2, c=categorical(lev), y=y), :mse, :oblivious),
        ("categorical, logloss", (x1=x1, x2=x2, c=categorical(lev), y=Float64.(y .> median(y))), :logloss, :binary),
    ]

    @testset "values sum to the raw score: $name" for (name, data, loss, tree_type) in cases
        config = EvoTreeRegressor(; loss, tree_type, nrounds=10, max_depth=4, eta=0.3, nbins=16)
        feature_names = filter(!=(:y), collect(keys(data)))
        m = fit(config, data; target_name=:y, feature_names)
        S = EvoTrees.shap(m, data)
        @test S isa Matrix{Float64}
        @test size(S) == (nobs, length(feature_names))
        raw = raw_score(m, data)
        loss == :mse && @test raw ≈ predict(m, data) rtol = 1e-5
        # routing errors move single rows by the size of a leaf value, far above this
        @test maximum(abs.(raw .- (shap_base(m) .+ vec(sum(S; dims=2))))) < 1e-4
    end

    # Models with K > 1 outputs get one [nobs, features] slice per output, slice k explaining
    # the raw score behind column k of `predict`.
    y2 = x2 .- 0.5 .* x1 .+ 0.1 .* randn(nobs)
    q1, q2 = quantile(y, [1 / 3, 2 / 3])
    cls = [v < q1 ? "a" : v < q2 ? "b" : "c" for v in y]
    kw = (nrounds=10, max_depth=4, eta=0.3, nbins=16)
    multi_cases = [
        ("classifier", EvoTreeClassifier(; kw...), (x1=x1, x2=x2, c=categorical(lev), y=cls), :y, softmax_rows),
        ("gaussian", EvoTreeGaussian(; kw...), (x1=x1, x2=x2, c=categorical(lev), y=y), :y, mle_link),
        ("logistic_mle", EvoTreeMLE(; loss=:logistic_mle, kw...), (x1=x1, x2=x2, c=categorical(lev), y=y), :y, mle_link),
        ("multi-target mse", EvoTreeRegressor(; loss=:mse, kw...), (x1=x1, x2=x2, c=categorical(lev), y=y, y2=y2), [:y, :y2], identity),
        ("multiquantile", EvoTreeRegressor(; loss=:multiquantile, alphas=[0.2, 0.5, 0.8], kw...), (x1=x1, x2=x2, c=categorical(lev), y=y), :y, identity),
    ]

    @testset "one slice per output: $name" for (name, config, data, target_name, link) in multi_cases
        feature_names = [:x1, :x2, :c]
        m = fit(config, data; target_name, feature_names)
        K = Int(m.K)
        @test K > 1
        S = EvoTrees.shap(m, data)
        @test size(S) == (nobs, length(feature_names), K)
        raw = reduce(hcat, [raw_score(m, data, k) for k in 1:K])
        @test link(raw) ≈ predict(m, data) atol = 1e-5
        for k in 1:K
            @test maximum(abs.(raw[:, k] .- (shap_base(m, k) .+ vec(sum(S[:, :, k]; dims=2))))) < 1e-4
        end
    end

end
