@testset "Monotone split check per loss and target" begin
    # Fits single split trees and checks the order of each split's two leaves along feature 1.
    rng = Xoshiro(1)
    nobs = 2_000
    x = rand(rng, nobs, 2)
    x[:, 1] .*= 2.5
    y = sin.(x[:, 1]) .+ 0.5 .* x[:, 2] .+ 0.2 .* randn(rng, nobs)
    ypos = exp.(y)
    y01 = (y .- minimum(y)) ./ (maximum(y) - minimum(y))
    # two targets moving in opposite directions along feature 1, and two that both rise
    Yopp = hcat(y, -y)
    Yup = hcat(y, y .+ x[:, 1])
    Yup01 = hcat(y01, (y01 .+ x[:, 1] ./ 2.5) ./ 2)

    # feature 1 swept over its range, for 20 values of feature 2
    ng = 50
    xs = repeat(x[1:20, :], inner=(ng, 1))
    xs[:, 1] .= repeat(range(0, 2.5, length=ng), 20)
    max_drop(p, cols) = maximum(p[i, c] - p[i+1, c] for c in cols for r in 0:19 for i in r*ng .+ (1:ng-1))

    cases = [
        ("1 target", EvoTreeRegressor, :mse, y, 1:1),
        ("1 target", EvoTreeRegressor, :logloss, y01, 1:1),
        ("1 target", EvoTreeRegressor, :poisson, ypos, 1:1),
        ("1 target", EvoTreeRegressor, :gamma, ypos, 1:1),
        ("1 target", EvoTreeRegressor, :tweedie, ypos, 1:1),
        ("1 target", EvoTreeRegressor, :mae, y, 1:1),
        ("1 target", EvoTreeRegressor, :cred_var, y, 1:1),
        ("1 target", EvoTreeRegressor, :cred_std, y, 1:1),
        ("1 target", EvoTreeMLE, :gaussian_mle, y, 1:1),
        ("1 target", EvoTreeMLE, :logistic_mle, y, 1:1),
        ("2 opposite targets", EvoTreeRegressor, :mse, Yopp, 1:2),
        ("2 opposite targets", EvoTreeRegressor, :mae, Yopp, 1:2),
        ("2 opposite targets", EvoTreeRegressor, :cred_var, Yopp, 1:2),
        ("2 opposite targets", EvoTreeMLE, :gaussian_mle, Yopp, [1, 3]),
        ("2 rising targets", EvoTreeRegressor, :mse, Yup, 1:2),
        ("2 rising targets", EvoTreeRegressor, :logloss, Yup01, 1:2),
        ("2 rising targets", EvoTreeMLE, :gaussian_mle, Yup, [1, 3]),
    ]
    @testset "$loss $label $tree_type constraint $cons" for (label, M, loss, yt, cols) in cases, tree_type in (:binary, :oblivious), cons in (1, -1)
        config = M(; loss, nrounds=20, eta=0.3, max_depth=1, nbins=32, tree_type, monotone_constraints=Dict(1 => cons))
        m = fit(config; x_train=x, y_train=yt, verbosity=0)
        @test max_drop(cons .* m(xs), cols) <= 0
    end
end

@testset "monotone_ok orders leaves as pred_leaf_cpu! does" begin
    # unequal hessians and weights, so a check reading the wrong slot gets the order wrong
    rng = Xoshiro(2)
    config = EvoTreeRegressor(; eta=1.0, lambda=0.5, L2=0.3)
    λ, L2, ϵ = config.lambda, config.L2, eps()
    for (L, K) in ((EvoTrees.MSE, 1), (EvoTrees.MSE, 2), (EvoTrees.MAE, 2), (EvoTrees.CredVar, 2), (EvoTrees.GaussianMLE, 2), (EvoTrees.GaussianMLE, 4))
        rows = L <: EvoTrees.MLE2P ? (1:2:K) : (1:K)
        p = zeros(K, 2)
        bad = 0
        for _ in 1:200
            # quarters keep ∑ - ∑L equal to ∑R exactly
            ∑L = [rand(rng, -8:8, K) ./ 4; rand(rng, 1:8, K) ./ 4; rand(rng, 1:8) / 2]
            ∑R = [rand(rng, -8:8, K) ./ 4; rand(rng, 1:8, K) ./ 4; rand(rng, 1:8) / 2]
            ∑ = ∑L .+ ∑R
            EvoTrees.pred_leaf_cpu!(p, 1, ∑L, L, config)
            EvoTrees.pred_leaf_cpu!(p, 2, ∑R, L, config)
            w_l, w_r = ∑L[end], ∑[end] - ∑L[end]
            for c in (1, -1)
                expected = all(c .* p[rows, 1] .< c .* p[rows, 2])
                bad += EvoTrees.monotone_ok(L, c, ∑, ∑L, w_l, w_r, λ, L2, ϵ) != expected
                bad += EvoTrees.monotone_ok(L, c, reshape(∑, :, 1), 1, reshape(∑L, :, 1), 1, K, w_l, w_r, λ, L2, ϵ) != expected
            end
        end
        @test bad == 0
    end
end

@testset "Monotonic Constraints" begin

    using Statistics
    using StatsBase: sample
    using EvoTrees
    using EvoTrees: sigmoid, logit

    # prepare a dataset
    features = rand(10_000) .* 2.5
    X = reshape(features, (size(features)[1], 1))
    Y = sin.(features) .* 0.5 .+ 0.5
    Y = logit(Y) + randn(size(Y)) .* 0.2
    Y = sigmoid(Y)
    is = collect(1:size(X, 1))
    seed = 123

    # train-eval split
    i_sample = sample(is, size(is, 1), replace=false)
    train_size = 0.8
    i_train = i_sample[1:floor(Int, train_size * size(is, 1))]
    i_eval = i_sample[floor(Int, train_size * size(is, 1))+1:end]

    x_train, x_eval = X[i_train, :], X[i_eval, :]
    y_train, y_eval = Y[i_train], Y[i_eval]

    ######################################
    ### MSE - CPU
    ######################################
    # benchmark
    params1 = EvoTreeRegressor(;
        device="cpu",
        loss=:mse,
        nrounds=200,
        nbins=32,
        lambda=1.0,
        gamma=0.0,
        eta=0.05,
        max_depth=6,
        min_weight=0.0,
        rowsample=0.5,
        colsample=1.0,
        seed,
    )

    model = fit(params1; x_train, y_train, x_eval, y_eval, print_every_n=25)
    preds_ref = EvoTrees.predict(model, x_train)

    # monotonic constraint
    params1 = EvoTreeRegressor(;
        device="cpu",
        loss=:mse,
        nrounds=200,
        nbins=32,
        lambda=1.0,
        gamma=0.0,
        eta=0.5,
        max_depth=6,
        min_weight=0.0,
        monotone_constraints=Dict(1 => 1),
        rowsample=0.5,
        colsample=1.0,
        seed,
    )

    model = fit(params1; x_train, y_train, x_eval, y_eval, print_every_n=25)
    preds_mono = EvoTrees.predict(model, x_train)

    # using Plots
    # x_perm = sortperm(x_train[:, 1])
    # plot(x_train, y_train, msize=1, mcolor="gray", mswidth=0, background_color=RGB(1, 1, 1), seriestype=:scatter, xaxis=("feature"), yaxis=("target"), legend=true, label="")
    # plot!(x_train[:, 1][x_perm], preds_ref[x_perm], color="navy", linewidth=1.5, label="Reference")
    # plot!(x_train[:, 1][x_perm], preds_mono[x_perm], color="red", linewidth=1.5, label="Monotonic")


    ######################################
    ### MSE - GPU
    ######################################
    # benchmark
    # params1 = EvoTreeRegressor(
    #     device="gpu",
    #     loss=:mse,
    #     nrounds=200, nbins=32,
    #     lambda=1.0, gamma=0.0, eta=0.05,
    #     max_depth=6, min_weight=0.0,
    #     rowsample=0.5, colsample=1.0, seed)

    # model = fit(params1; x_train, y_train, x_eval, y_eval, metric=:mse, print_every_n=25);
    # preds_ref = predict(model, x_train);

    # # monotonic constraint
    # params1 = EvoTreeRegressor(
    #     device="gpu",
    #     loss=:mse,
    #     nrounds=200, nbins=32,
    #     lambda=1.0, gamma=0.0, eta=0.5,
    #     max_depth=6, min_weight=0.0,
    #     monotone_constraints=Dict(1 => 1),
    #     rowsample=0.5, colsample=1.0, seed)

    # model = fit(params1; x_train, y_train, x_eval, y_eval, metric=:mse, print_every_n=25);
    # preds_mono = predict(model, x_train);

    # using Plots
    # x_perm = sortperm(x_train[:, 1])
    # plot(x_train, y_train, msize=1, mcolor="gray", mswidth=0, background_color=RGB(1, 1, 1), seriestype=:scatter, xaxis=("feature"), yaxis=("target"), legend=true, label="")
    # plot!(x_train[:, 1][x_perm], preds_ref[x_perm], color="navy", linewidth=1.5, label="Reference - GPU")
    # plot!(x_train[:, 1][x_perm], preds_mono[x_perm], color="red", linewidth=1.5, label="Monotonic - GPU")


    ######################################
    ### Logloss - CPU
    ######################################
    # benchmark
    params1 = EvoTreeRegressor(;
        device="cpu",
        loss=:logloss,
        nrounds=200,
        nbins=32,
        lambda=0.05,
        gamma=0.0,
        eta=0.05,
        max_depth=6,
        min_weight=0.0,
        rowsample=0.5,
        colsample=1.0,
        seed,
    )

    model = fit(params1; x_train, y_train, x_eval, y_eval, print_every_n=25)
    preds_ref = predict(model, x_train)

    # monotonic constraint
    params1 = EvoTreeRegressor(;
        device="cpu",
        loss=:logloss,
        nrounds=200,
        nbins=32,
        lambda=0.05,
        gamma=0.0,
        eta=0.05,
        max_depth=6,
        min_weight=0.0,
        monotone_constraints=Dict(1 => 1),
        rowsample=0.5,
        colsample=1.0,
        seed,
    )

    model = fit(params1; x_train, y_train, x_eval, y_eval, print_every_n=25)
    preds_mono = predict(model, x_train)

    # x_perm = sortperm(x_train[:, 1])
    # plot(x_train, y_train, msize=1, mcolor="gray", mswidth=0, background_color=RGB(1, 1, 1), seriestype=:scatter, xaxis=("feature"), yaxis=("target"), legend=true, label="")
    # plot!(x_train[:, 1][x_perm], preds_ref[x_perm], color="navy", linewidth=1.5, label="Reference")
    # plot!(x_train[:, 1][x_perm], preds_mono[x_perm], color="red", linewidth=1.5, label="Monotonic")


    ######################################
    ### LogLoss - GPU
    ######################################
    # benchmark
    # params1 = EvoTreeRegressor(
    #     device="gpu",
    #     loss=:logloss, metric=:logloss,
    #     nrounds=200, nbins=32,
    #     lambda=0.05, gamma=0.0, eta=0.05,
    #     max_depth=6, min_weight=0.0,
    #     rowsample=0.5, colsample=1.0, seed)

    # model = fit(params1; x_train, y_train, x_eval, y_eval, print_every_n=25);
    # preds_ref = EvoTrees.predict(model, x_train);

    # # monotonic constraint
    # params1 = EvoTreeRegressor(
    #     device="gpu",
    #     loss=:logloss, metric=:logloss,
    #     nrounds=200, nbins=32,
    #     lambda=0.05, gamma=0.0, eta=0.05,
    #     max_depth=6, min_weight=0.0,
    #     monotone_constraints=Dict(1 => 1),
    #     rowsample=0.5, colsample=1.0, seed)

    # model = fit(params1; x_train, y_train, x_eval, y_eval, print_every_n=25);
    # preds_mono = EvoTrees.predict(model, x_train);

    # using Plots
    # using Colors
    # x_perm = sortperm(X_train[:, 1])
    # plot(X_train, Y_train, msize=1, mcolor="gray", mswidth=0, background_color=RGB(1, 1, 1), seriestype=:scatter, xaxis=("feature"), yaxis=("target"), legend=true, label="")
    # plot!(X_train[:, 1][x_perm], preds_ref[x_perm], color="navy", linewidth=1.5, label="Reference")
    # plot!(X_train[:, 1][x_perm], preds_mono[x_perm], color="red", linewidth=1.5, label="Monotonic")


    ######################################
    ### Gaussian - CPU
    ######################################
    # benchmark
    params1 = EvoTreeGaussian(;
        device="cpu",
        metric=:gaussian,
        nrounds=200,
        nbins=32,
        lambda=1.0,
        gamma=0.0,
        eta=0.05,
        max_depth=6,
        min_weight=0.0,
        rowsample=0.5,
        colsample=1.0,
        seed,
    )

    model = fit(params1; x_train, y_train, x_eval, y_eval, print_every_n=25)
    preds_ref = predict(model, x_train)

    # monotonic constraint
    params1 = EvoTreeGaussian(;
        device="cpu",
        nrounds=200,
        nbins=32,
        lambda=1.0,
        gamma=0.0,
        eta=0.5,
        max_depth=6,
        min_weight=0.0,
        monotone_constraints=Dict(1 => 1),
        rowsample=0.5,
        colsample=1.0,
        seed,
    )

    model = fit(params1; x_train, y_train, x_eval, y_eval, print_every_n=25)
    preds_mono = EvoTrees.predict(model, x_train)

    # x_perm = sortperm(x_train[:, 1])
    # plot(x_train, y_train, msize=1, mcolor="gray", mswidth=0, background_color=RGB(1, 1, 1), seriestype=:scatter, xaxis=("feature"), yaxis=("target"), legend=true, label="")
    # plot!(x_train[:, 1][x_perm], preds_ref[x_perm], color="navy", linewidth=1.5, label="Reference")
    # plot!(x_train[:, 1][x_perm], preds_mono[x_perm], color="red", linewidth=1.5, label="Monotonic")


    ######################################
    ### Gaussian - GPU
    ######################################
    # benchmark
    # params1 = EvoTreeGaussian(
    #     device="gpu",
    #     metric=:gaussian,
    #     nrounds=200, nbins=32,
    #     lambda=1.0, gamma=0.0, eta=0.05,
    #     max_depth=6, min_weight=0.0,
    #     rowsample=0.5, colsample=1.0, seed)

    # model = fit(params1; x_train, y_train, x_eval, y_eval, print_every_n=25)
    # preds_ref = EvoTrees.predict(model, x_train)

    # # monotonic constraint
    # params1 = EvoTreeGaussian(
    #     device="gpu",
    #     metric=:gaussian,
    #     nrounds=200, nbins=32,
    #     lambda=1.0, gamma=0.0, eta=0.5,
    #     max_depth=6, min_weight=0.0,
    #     monotone_constraints=Dict(1 => 1),
    #     rowsample=0.5, colsample=1.0, seed)

    # model = fit(params1; x_train, y_train, x_eval, y_eval, print_every_n=25)
    # preds_mono = EvoTrees.predict(model, x_train)

    # x_perm = sortperm(x_train[:, 1])
    # plot(x_train, y_train, msize=1, mcolor="gray", mswidth=0, background_color=RGB(1, 1, 1), seriestype=:scatter, xaxis=("feature"), yaxis=("target"), legend=true, label="GPU Gauss")
    # plot!(x_train[:, 1][x_perm], preds_ref[x_perm], color="navy", linewidth=1.5, label="Reference")
    # plot!(x_train[:, 1][x_perm], preds_mono[x_perm], color="red", linewidth=1.5, label="Monotonic")

end

@testset "monotone_constraints checks" begin
    x, y = rand(100, 2), rand(100)
    @test_throws ErrorException fit(EvoTreeRegressor(monotone_constraints=Dict(1 => 2)); x_train=x, y_train=y)
    @test_throws ErrorException fit(EvoTreeRegressor(monotone_constraints=Dict(3 => 1)); x_train=x, y_train=y)
end
