using Statistics
using StatsBase: sample
using EvoTrees: sigmoid, logit
using EvoTrees: check_args, check_parameter
using Random: seed!

# prepare a dataset
seed!(123)
features = rand(1_000) .* 5
X = reshape(features, (size(features)[1], 1))
Y = sin.(features) .* 0.5 .+ 0.5
Y = logit(Y) + randn(size(Y))
Y = sigmoid(Y)
is = collect(1:size(X, 1))

# train-eval split
i_sample = sample(is, size(is, 1), replace=false)
train_size = 0.8
i_train = i_sample[1:floor(Int, train_size * size(is, 1))]
i_eval = i_sample[floor(Int, train_size * size(is, 1))+1:end]

x_train, x_eval = X[i_train, :], X[i_eval, :]
y_train, y_eval = Y[i_train], Y[i_eval]

@testset "EvoTreeRegressor - MSE" begin
    # mse
    params1 = EvoTreeRegressor(
        loss=:mse,
        nrounds=100,
        nbins=16,
        lambda=0.5,
        gamma=0.1,
        eta=0.1,
        max_depth=6,
        min_weight=1.0,
        rowsample=0.5,
        colsample=1.0,
        seed=123,
    )

    model, cache = EvoTrees.init(params1, x_train, y_train)
    preds_ini = EvoTrees.predict(model, x_eval)
    mse_error_ini = mean(abs.(preds_ini .- y_eval) .^ 2)
    model = fit(
        params1;
        x_train,
        y_train,
        x_eval,
        y_eval,
        print_every_n=100
    )

    preds = EvoTrees.predict(model, x_eval)
    mse_error = mean(abs.(preds .- y_eval) .^ 2)
    mse_gain_pct = mse_error / mse_error_ini - 1
    @test mse_gain_pct < -0.75
end

@testset "EvoTreeRegressor - MSE early stopping tolerance" begin
    seed!(321)
    n = 1_000
    x = randn(n, 1)
    y = x[:, 1] .+ 0.1 .* randn(n)
    idx = sample(1:n, n, replace=false)
    n_train = floor(Int, 0.8 * n)
    x_train_es, y_train_es = x[idx[1:n_train], :], y[idx[1:n_train]]
    x_eval_es, y_eval_es = x[idx[n_train+1:end], :], y[idx[n_train+1:end]]

    params_strict = EvoTreeRegressor(
        loss=:mse,
        nrounds=50,
        early_stopping_rounds=5,
        early_stopping_tolerance=0.0,
        eta=0.05,
        seed=123,
    )
    params_tolerant = EvoTreeRegressor(
        loss=:mse,
        nrounds=50,
        early_stopping_rounds=5,
        early_stopping_tolerance=0.01,
        eta=0.05,
        seed=123,
    )

    m_strict = fit(params_strict; x_train=x_train_es, y_train=y_train_es, x_eval=x_eval_es, y_eval=y_eval_es, verbosity=0)
    m_tolerant = fit(params_tolerant; x_train=x_train_es, y_train=y_train_es, x_eval=x_eval_es, y_eval=y_eval_es, verbosity=0)
    m_default = fit(
        EvoTreeRegressor(loss=:mse, nrounds=50, early_stopping_rounds=5, eta=0.05, seed=123);
        x_train=x_train_es,
        y_train=y_train_es,
        x_eval=x_eval_es,
        y_eval=y_eval_es,
        verbosity=0,
    )

    @test length(m_tolerant.trees) < length(m_strict.trees)
    @test length(m_strict.trees) == params_strict.nrounds
    @test m_tolerant.info[:logger][:iter_since_best] >= params_tolerant.early_stopping_rounds
    @test m_tolerant.info[:logger][:best_iter] < m_strict.info[:logger][:best_iter]
    @test length(m_default.trees) == length(m_strict.trees)
    @test predict(m_default, x_eval_es) == predict(m_strict, x_eval_es)
end

@testset "EvoTreeRegressor - logloss" begin
    params1 = EvoTreeRegressor(
        loss=:logloss,
        nrounds=100,
        lambda=0.5,
        gamma=0.1,
        eta=0.1,
        max_depth=6,
        min_weight=1.0,
        rowsample=0.5,
        colsample=1.0,
        seed=123,
    )

    model, cache = EvoTrees.init(params1, x_train, y_train)
    preds_ini = EvoTrees.predict(model, x_eval)
    mse_error_ini = mean(abs.(preds_ini .- y_eval) .^ 2)
    model = fit(
        params1;
        x_train,
        y_train,
        x_eval,
        y_eval,
        print_every_n=100
    )

    preds = EvoTrees.predict(model, x_eval)
    mse_error = mean(abs.(preds .- y_eval) .^ 2)
    mse_gain_pct = mse_error / mse_error_ini - 1
    @test mse_gain_pct < -0.75
end

@testset "Logloss offsets rounded to Float32 endpoints" begin
    x = collect(1.0:128.0)
    y = Float64.(x .> 64)
    offset = fill(0.5, length(x))
    offset[1] = 1e-50
    offset[2] = 0.25
    offset[end] = 1 - 1e-10
    data = (; x, y, offset)
    params = EvoTreeRegressor(loss=:logloss, metric=:logloss, nrounds=5, early_stopping_rounds=2)
    x_matrix = reshape(x, :, 1)
    _, cache = EvoTrees.init(params, x_matrix, y; offset_train=offset)
    @test cache.pred[1, 1] == -15f0
    @test cache.pred[1, end] == 15f0
    @test cache.pred[1, 2] ≈ logit(0.25f0)

    for model in (
        fit(params; x_train=x_matrix, y_train=y, offset_train=offset,
            x_eval=x_matrix, y_eval=y, offset_eval=offset, verbosity=0),
        fit(params, data; target_name=:y, offset_name=:offset, deval=data, verbosity=0),
    )
        logger = model.info[:logger]
        @test all(isfinite, logger[:metrics])
        @test logger[:best_iter] > 0
        @test length(model.trees) == params.nrounds
    end
end

@testset "EvoTreeRegressor - Gamma" begin
    params1 = EvoTreeRegressor(
        loss=:gamma,
        nrounds=100,
        lambda=0.5,
        # gamma=0.1,
        eta=0.1,
        max_depth=6,
        min_weight=1.0,
        rowsample=0.5,
        colsample=1.0,
        seed=123,
    )

    model, cache = EvoTrees.init(params1, x_train, y_train)
    preds_ini = EvoTrees.predict(model, x_eval)
    mse_error_ini = mean(abs.(preds_ini .- y_eval) .^ 2)
    model = fit(
        params1;
        x_train,
        y_train,
        x_eval,
        y_eval,
        print_every_n=100
    )

    preds = EvoTrees.predict(model, x_eval)
    mse_error = mean(abs.(preds .- y_eval) .^ 2)
    mse_gain_pct = mse_error / mse_error_ini - 1
    @test mse_gain_pct < -0.75
end

@testset "EvoTreeRegressor - Tweedie" begin
    params1 = EvoTreeRegressor(
        loss=:tweedie,
        nrounds=100,
        lambda=0.5,
        gamma=0.1,
        eta=0.1,
        max_depth=6,
        min_weight=1.0,
        rowsample=0.5,
        colsample=1.0,
        seed=123,
    )

    model, cache = EvoTrees.init(params1, x_train, y_train)
    preds_ini = EvoTrees.predict(model, x_eval)
    mse_error_ini = mean(abs.(preds_ini .- y_eval) .^ 2)
    model = fit(
        params1;
        x_train,
        y_train,
        x_eval,
        y_eval,
        print_every_n=100
    )

    preds = EvoTrees.predict(model, x_eval)
    mse_error = mean(abs.(preds .- y_eval) .^ 2)
    mse_gain_pct = mse_error / mse_error_ini - 1
    @test mse_gain_pct < -0.75
end

@testset "EvoTreeRegressor - Tweedie rho" begin
    rng = Xoshiro(7)
    x = randn(rng, 2000, 3)
    y = exp.(0.5 .* x[:, 1]) .* (rand(rng, 2000) .> 0.3)
    fit_rho(rho) = fit(EvoTreeRegressor(loss=:tweedie, rho=rho, nrounds=10, max_depth=3, seed=1);
        x_train=x, y_train=y, x_eval=x, y_eval=y, verbosity=0)
    m12, m18 = fit_rho(1.2), fit_rho(1.8)
    @test m12.info[:rho] == 1.2
    @test predict(m12, x) != predict(m18, x)
    # the logged metric is the deviance at the model's rho, on the best round's predictions
    p = Matrix(Float32.(log.(predict(m12, x)))')
    w = ones(Float32, length(y))
    @test m12.info[:logger][:metrics][end] ≈ EvoTrees.tweedie(p, Float32.(y), w, similar(w); loss=EvoTrees.Tweedie(1.2f0)) rtol = 1e-4
    for bad in (1.0, 2.0, 0.5, 2.5)
        @test_throws ErrorException EvoTreeRegressor(loss=:tweedie, rho=bad)
    end
end

@testset "EvoTreeRegressor - L1" begin
    params1 = EvoTreeRegressor(
        loss=:mae,
        alpha=0.5,
        nrounds=100,
        nbins=16,
        lambda=0.5,
        gamma=0.0,
        eta=0.1,
        max_depth=6,
        min_weight=1.0,
        rowsample=0.5,
        colsample=1.0,
        seed=123,
    )

    model, cache = EvoTrees.init(params1, x_train, y_train)
    preds_ini = EvoTrees.predict(model, x_eval)
    mse_error_ini = mean(abs.(preds_ini .- y_eval) .^ 2)
    model = fit(
        params1;
        x_train,
        y_train,
        x_eval,
        y_eval,
        print_every_n=100
    )

    preds = EvoTrees.predict(model, x_eval)
    mse_error = mean(abs.(preds .- y_eval) .^ 2)
    mse_gain_pct = mse_error / mse_error_ini - 1
    @test mse_gain_pct < -0.75
end

@testset "EvoTreeRegressor - Quantile" begin
    params1 = EvoTreeRegressor(
        loss=:quantile,
        alpha=0.5,
        nrounds=100,
        nbins=16,
        lambda=0.5,
        gamma=0.0,
        eta=0.1,
        max_depth=6,
        min_weight=1.0,
        rowsample=0.5,
        colsample=1.0,
        seed=123,
    )

    model, cache = EvoTrees.init(params1, x_train, y_train)
    preds_ini = EvoTrees.predict(model, x_eval)
    mse_error_ini = mean(abs.(preds_ini .- y_eval) .^ 2)
    model = fit(
        params1;
        x_train,
        y_train,
        x_eval,
        y_eval,
        print_every_n=100
    )

    preds = EvoTrees.predict(model, x_eval)
    mse_error = mean(abs.(preds .- y_eval) .^ 2)
    mse_gain_pct = mse_error / mse_error_ini - 1
    @test mse_gain_pct < -0.75
end

@testset "EvoTreeRegressor - MultiQuantile" begin
    alphas = [0.2, 0.5, 0.8]
    params1 = EvoTreeRegressor(
        loss=:multiquantile,
        alphas=alphas,
        nrounds=50,
        nbins=16,
        lambda=0.5,
        gamma=0.0,
        eta=0.1,
        max_depth=6,
        min_weight=1.0,
        rowsample=0.5,
        colsample=1.0,
        seed=123,
    )

    model, cache = EvoTrees.init(params1, x_train, y_train)
    preds_ini = EvoTrees.predict(model, x_eval)
    @test size(preds_ini) == (length(y_eval), length(alphas))

    model = fit(
        params1;
        x_train,
        y_train,
        x_eval,
        y_eval,
        print_every_n=100
    )

    preds = EvoTrees.predict(model, x_eval)
    @test size(preds) == (length(y_eval), length(alphas))
    @test !any(isnan.(preds))
end

@testset "EvoTreeRegressor - Quantile / MultiQuantile invariants" begin
    # 1. Quantile bias init uses weighted quantile (not mean)
    y_skew = Float32[0, 0, 0, 0, 0, 0, 0, 0, 10, 100]
    x_skew = reshape(Float32.(1:10), :, 1)
    w_skew = Float32[1, 1, 1, 1, 1, 1, 1, 1, 1, 20]

    m_q = fit(EvoTreeRegressor(loss=:quantile, alpha=0.5, nrounds=0); x_train=x_skew, y_train=y_skew, verbosity=0)
    @test predict(m_q, x_skew)[1] ≈ 0.0f0 atol = 1e-5

    m_qw = fit(EvoTreeRegressor(loss=:quantile, alpha=0.5, nrounds=0); x_train=x_skew, y_train=y_skew, w_train=w_skew, verbosity=0)
    @test predict(m_qw, x_skew)[1] ≈ 100.0f0 atol = 1e-4

    m_qw_raw = fit(EvoTreeRegressor(loss=:quantile, alpha=0.5, nrounds=0, scale_target=false); x_train=x_skew, y_train=y_skew, w_train=w_skew, verbosity=0)
    @test m_qw_raw.bias[1] ≈ 100.0f0

    # 2. Leaf predictions respect observation weights
    x_leaf = reshape(Float32[fill(0.0, 20); fill(1.0, 20)], :, 1)
    y_leaf = Float32[fill(0.0, 10); fill(10.0, 10); fill(0.0, 10); fill(10.0, 10)]
    w_leaf = Float32[fill(1.0, 10); fill(10.0, 10); fill(10.0, 10); fill(1.0, 10)]

    cfg_q = EvoTreeRegressor(loss=:quantile, alpha=0.5, nrounds=10, eta=0.5, max_depth=2, L2=0.0, seed=1)
    m_leaf_q = fit(cfg_q; x_train=x_leaf, y_train=y_leaf, w_train=w_leaf, verbosity=0)
    p_leaf_q = predict(m_leaf_q, Float32[0.0;; 1.0]')
    @test p_leaf_q[1] > p_leaf_q[2] + 5.0f0

    cfg_mq = EvoTreeRegressor(loss=:multiquantile, alphas=[0.2, 0.5, 0.8], nrounds=10, eta=0.5, max_depth=2, L2=0.0, seed=1)
    m_leaf_mq = fit(cfg_mq; x_train=x_leaf, y_train=y_leaf, w_train=w_leaf, verbosity=0)
    p_leaf_mq = predict(m_leaf_mq, Float32[0.0;; 1.0]')
    @test p_leaf_mq[1, 2] > p_leaf_mq[2, 2] + 5.0f0

    # 3. Exact tie returns zero subgradient
    g_tie, d_tie = EvoTrees.quantile_grad_diff(1.5f0, 1.5f0, 0.9f0)
    @test g_tie == 0.0f0 && d_tie == 0.0f0

    # 4. MultiQuantile rejects matrix target cleanly
    @test_throws ErrorException fit(
        EvoTreeRegressor(loss=:multiquantile, alphas=[0.2, 0.8], nrounds=1);
        x_train=x_skew, y_train=hcat(y_skew, y_skew), verbosity=0,
    )

    # 5. Monotone constraints rejected cleanly for Quantile and MultiQuantile
    @test_throws ErrorException fit(
        EvoTreeRegressor(loss=:quantile, alpha=0.5, nrounds=1, monotone_constraints=Dict(1 => 1));
        x_train=x_skew, y_train=y_skew, verbosity=0,
    )
    @test_throws ErrorException fit(
        EvoTreeRegressor(loss=:multiquantile, alphas=[0.2, 0.8], nrounds=1, monotone_constraints=Dict(1 => -1));
        x_train=x_skew, y_train=y_skew, verbosity=0,
    )
end

@testset "EvoTreeCount - Count" begin
    params1 = EvoTreeCount(
        nrounds=100,
        lambda=0.5,
        gamma=0.1,
        eta=0.1,
        max_depth=6,
        min_weight=1.0,
        rowsample=0.5,
        colsample=1.0,
        seed=123,
    )

    model, cache = EvoTrees.init(params1, x_train, y_train)
    preds_ini = EvoTrees.predict(model, x_eval)
    mse_error_ini = mean(abs.(preds_ini .- y_eval) .^ 2)
    model = fit(
        params1;
        x_train,
        y_train,
        x_eval,
        y_eval,
        print_every_n=100
    )

    preds = EvoTrees.predict(model, x_eval)
    mse_error = mean(abs.(preds .- y_eval) .^ 2)
    mse_gain_pct = mse_error / mse_error_ini - 1
    @test mse_gain_pct < -0.75
end

@testset "EvoTreeMLE" begin
    mle_kwargs = (
        nrounds=100,
        nbins=16,
        lambda=0.0,
        gamma=0.0,
        eta=0.1,
        max_depth=6,
        min_weight=10.0,
        rowsample=0.5,
        colsample=1.0,
        seed=123,
    )
    configs = [
        EvoTreeMLE(; loss=:gaussian_mle, mle_kwargs...),
        EvoTreeMLE(; loss=:logistic_mle, mle_kwargs...),
        EvoTreeGaussian(; mle_kwargs...),
    ]
    @testset "$(nameof(typeof(params1))) $(params1.loss)" for params1 in configs
        model, cache = EvoTrees.init(params1, x_train, y_train)
        preds_ini = EvoTrees.predict(model, x_eval)
        @test size(preds_ini, 2) == 2
        @test all(>(0), preds_ini[:, 2])
        mse_error_ini = mean(abs.(preds_ini[:, 1] .- y_eval) .^ 2)
        model = fit(
            params1;
            x_train,
            y_train,
            x_eval,
            y_eval,
            print_every_n=100
        )

        preds = EvoTrees.predict(model, x_eval)
        @test all(>(0), preds[:, 2])
        mse_error = mean(abs.(preds[:, 1] .- y_eval) .^ 2)
        mse_gain_pct = mse_error / mse_error_ini - 1
        @test mse_gain_pct < -0.75
    end
end

@testset "EvoTrees - Feature Importance" begin
    params1 = EvoTreeRegressor(
        loss=:mse,
        nrounds=100,
        nbins=16,
        lambda=0.5,
        gamma=0.1,
        eta=0.1,
        max_depth=6,
        min_weight=1.0,
        rowsample=0.5,
        colsample=1.0,
        seed=123,
    )

    model = fit(params1; x_train, y_train)
    features_gain = EvoTrees.importance(model)
end


@testset "EvoTreeClassifier" begin
    x_train = Array([
        sin.(1:1000) rand(1000)
        100 .* cos.(1:1000) rand(1000).+1
    ])
    y_train = repeat(1:2; inner=1000)

    seed = 123
    params1 = EvoTreeClassifier(; nrounds=100, eta=0.3, seed)
    model = fit(params1; x_train, y_train)

    preds = EvoTrees.predict(model, x_train)[:, 1]
    @test !any(isnan.(preds))

    # Categorical array
    y_train_cat = CategoricalArray(y_train; levels=1:2)

    params1 = EvoTreeClassifier(; nrounds=100, eta=0.3, seed)
    model_cat = fit(params1; x_train, y_train=y_train_cat)

    preds_cat = EvoTrees.predict(model_cat, x_train)[:, 1]
    @test preds_cat ≈ preds

    # Categorical array with additional levels
    y_train_cat = CategoricalArray(y_train; levels=1:3)

    params1 = EvoTreeClassifier(; nrounds=100, eta=0.3, seed)
    model_cat = fit(params1; x_train, y_train=y_train_cat)

    preds_cat = EvoTrees.predict(model_cat, x_train)[:, 1]
    @test preds_cat ≈ preds # differences due to different stream of random numbers
end


@testset "check_args functionality" begin
    # check_args should throw an exception if the parameters are invalid
    @testset "check_parameter" begin
        # Valid case tests
        @test check_parameter(Float64, 1.5, 0.0, typemax(Float64), :lambda) === nothing
        @test check_parameter(Int, 5, 1, typemax(Int), :nrounds) === nothing
        @test check_parameter(Int, 1, 1, typemax(Int), :nrounds) === nothing
        @test check_parameter(Int, 1, 1, 1, :nrounds) === nothing

        # Invalid type tests
        @test_throws ErrorException check_parameter(Int, 1.5, 0, typemax(Int), :nrounds)
        @test_throws ErrorException check_parameter(Float64, "1.5", 0.0, typemax(Float64), :lambda)

        # Out of range tests
        @test_throws ErrorException check_parameter(Int, -5, 0, typemax(Int), :nrounds)
        @test_throws ErrorException check_parameter(Float64, -0.1, 0.0, typemax(Float64), :lambda)
        @test_throws ErrorException check_parameter(Int, typemax(Int64), 0, typemax(Int) - 1, :nrounds)
        @test_throws ErrorException check_parameter(Float64, typemax(Float64), 0.0, 10^6, :lambda)
    end

    # Check the implemented parameters on construction
    @testset "check_args all for EvoTreeRegressor" begin
        for (key, vals_to_test) in zip(
            [:nrounds, :max_depth, :nbins, :lambda, :gamma, :min_weight, :alpha, :rowsample, :colsample, :eta,
                :L2, :bagging_size, :early_stopping_rounds],
            [[-1, 1.5], [0, 1.5], [1, 256, 100.5], [-eps(Float64)], [-eps(Float64)], [-eps(Float64)],
                [-0.1, 1.1], [0.0f0, 1.1f0], [0.0, 1.1], [-eps(Float64)],
                [-eps(Float64)], [0, -1, 1.5], [-1, 1.5]])
            for val in vals_to_test
                @test_throws Exception EvoTreeRegressor(; zip([key], [val])...)
            end
        end
    end

    @testset "check_args EvoTreeRegressor - MultiQuantile" begin
        @test_throws Exception EvoTreeRegressor(loss=:multiquantile, alphas=[0.6, 0.4])
        @test_throws Exception EvoTreeRegressor(loss=:multiquantile, alphas=[0.0, 0.5])
        @test_throws Exception EvoTreeRegressor(loss=:multiquantile, alphas=[0.5, 0.5])
        config = EvoTreeRegressor(loss=:multiquantile, alphas=[0.5], nrounds=1)
        @test check_args(config) === nothing
    end

    @testset "target domain for positive losses" begin
        # Tweedie went to NaN on every prediction from a single negative target, and Poisson
        # fit a corrupted model, while only Gamma was checked. Zero is inside Tweedie's and
        # Poisson's domains and outside Gamma's.
        xd = rand(200, 3)
        yd = 2 .* xd[:, 1] .+ 1
        neg = copy(yd); neg[1] = -1.0
        zer = copy(yd); zer[1] = 0.0
        for loss in (:tweedie, :poisson, :gamma)
            @test_throws ErrorException fit(EvoTreeRegressor(loss=loss, nrounds=2); x_train=xd, y_train=neg, verbosity=0)
        end
        for loss in (:tweedie, :poisson)
            @test fit(EvoTreeRegressor(loss=loss, nrounds=2); x_train=xd, y_train=zer, verbosity=0) isa EvoTrees.EvoTree
        end
        @test_throws ErrorException fit(EvoTreeRegressor(loss=:gamma, nrounds=2); x_train=xd, y_train=zer, verbosity=0)
        # a valid target still trains
        @test all(isfinite, predict(fit(EvoTreeRegressor(loss=:tweedie, nrounds=5); x_train=xd, y_train=yd, verbosity=0), xd))
    end

    @testset "non-finite target" begin
        # A single NaN or Inf reached the initial bias and from there every gradient and leaf,
        # so the fit reported its full tree count while predicting NaN everywhere. Only Gamma,
        # Tweedie and Poisson checked their domain, and none of them looked for non-finite.
        xd = rand(200, 3)
        yd = 2 .* xd[:, 1] .+ 1
        for bad in (NaN, Inf, -Inf), loss in (:mse, :poisson, :logloss)
            y = copy(yd)
            loss == :logloss && (y = Float64.(yd .> mean(yd)))
            y[1] = bad
            @test_throws ErrorException fit(EvoTreeRegressor(loss=loss, nrounds=2); x_train=xd, y_train=y, verbosity=0)
        end
        # matrix targets are checked on the same path
        ym = hcat(yd, yd); ym[3, 2] = NaN
        @test_throws ErrorException fit(EvoTreeRegressor(loss=:mse, nrounds=2); x_train=xd, y_train=ym, verbosity=0)
        # a finite target still trains
        @test all(isfinite, predict(fit(EvoTreeRegressor(loss=:mse, nrounds=5); x_train=xd, y_train=yd, verbosity=0), xd))
    end

    @testset "check_args L2 and bagging_size" begin
        # Both used to be accepted unvalidated. A negative `L2` lands in the leaf denominator
        # and takes every prediction to NaN; a `bagging_size` below 1 makes the per-round loop
        # an empty range, so no trees are grown and the fit reports success anyway.
        seed!(7)
        x = rand(200, 3)
        y = 2 .* x[:, 1] .+ 0.2 .* randn(200)

        @test_throws Exception EvoTreeRegressor(L2=-100.0)
        @test_throws Exception EvoTreeRegressor(bagging_size=0)
        @test_throws Exception EvoTreeRegressor(early_stopping_rounds=-1)

        # `L2` is the sibling of `lambda`, which was already bounded below at zero.
        @test EvoTreeRegressor(L2=0.0) isa EvoTreeRegressor
        @test EvoTreeRegressor(bagging_size=1) isa EvoTreeRegressor
        @test EvoTreeRegressor(early_stopping_rounds=0) isa EvoTreeRegressor

        # Valid values still train, and every round still grows a tree.
        m = fit(EvoTreeRegressor(nrounds=10, max_depth=3, bagging_size=2, L2=1.0);
            x_train=x, y_train=y, verbosity=0)
        @test length(m.trees) == 20
        @test all(isfinite, predict(m, x))

        # A round adds `bagging_size` trees, each scaled by `1 / bagging_size`, so the eval
        # callback has to accumulate all of them. Accumulating one leaves the logged metric
        # describing a fraction of the model, and early stopping then selects on it.
        for bs in (1, 2, 5)
            m = fit(EvoTreeRegressor(nrounds=12, max_depth=4, eta=0.3, bagging_size=bs,
                    metric=:mse, rowsample=0.8);
                x_train=x, y_train=y, x_eval=x, y_eval=y, verbosity=0)
            logged = m.info[:logger][:metrics][end]
            actual = mean((vec(predict(m, x)) .- y) .^ 2)
            @test logged ≈ actual rtol = 1e-5
        end

        # Mutating a fitted config is the path MLJ tuning takes, so the second `check_args`
        # method must reject the same values.
        config = EvoTreeRegressor(nrounds=5)
        config.L2 = -1.0
        @test_throws Exception check_args(config)
        config = EvoTreeRegressor(nrounds=5)
        config.bagging_size = 0
        @test_throws Exception check_args(config)
    end

    # Test all EvoTypes that they have *some* checks in place
    @testset "check_args EvoTypes" begin
        for EvoTreeType in [EvoTreeMLE, EvoTreeGaussian, EvoTreeCount, EvoTreeClassifier, EvoTreeRegressor]
            config = EvoTreeType(nbins=32)
            # should not throw an exception
            @test check_args(config) === nothing
            # invalid nbins
            config.nbins = 256
            @test_throws Exception check_args(config)
        end
    end

    @testset "eval data validation" begin
        # Training checks its own inputs; the eval path did not, so a short weight vector
        # silently scored a subset of the eval set and reported it as the whole, and a
        # weight vector summing to zero produced a NaN metric.
        rng = Xoshiro(13)
        x = rand(rng, 300, 3)
        y = 2 .* x[:, 1] .+ 0.2 .* randn(rng, 300)
        cfg = EvoTreeRegressor(nrounds=5, max_depth=3, metric=:mse)
        base = (x_train=x, y_train=y, x_eval=x, y_eval=y)

        @test_throws ErrorException fit(cfg; base..., w_eval=ones(150), verbosity=0)
        @test_throws ErrorException fit(cfg; base..., w_eval=ones(600), verbosity=0)
        @test_throws ErrorException fit(cfg; base..., w_eval=zeros(300), verbosity=0)
        @test_throws ErrorException fit(cfg; base..., w_eval=fill(-1.0, 300), verbosity=0)
        @test_throws ErrorException fit(
            cfg; x_train=x, y_train=y, x_eval=x, y_eval=y[1:150], verbosity=0)

        # Valid eval data is unaffected, weighted or not.
        m = fit(cfg; base..., verbosity=0)
        @test isfinite(m.info[:logger][:metrics][end])
        mw = fit(cfg; base..., w_eval=(0.5 .+ rand(rng, 300)), verbosity=0)
        @test isfinite(mw.info[:logger][:metrics][end])
    end

    @testset "classifier target levels" begin
        rng = Xoshiro(7)
        x = rand(rng, 40, 3)

        for (y, k) in ((repeat(["a", "b", "c"], 20)[1:40], 3), (repeat(["a", "b"], 20), 2))
            m = fit(EvoTreeClassifier(nrounds=3); x_train=x, y_train=y)
            @test m.K == k
            @test size(predict(m, x)) == (40, k)
        end

        # A single-level target is not a meaningful classification problem, and is
        # rejected at fit rather than producing a degenerate model.
        @test_throws ErrorException fit(
            EvoTreeClassifier(nrounds=3); x_train=x, y_train=fill("a", 40)
        )
        @test_throws ErrorException fit(
            EvoTreeClassifier(nrounds=3); x_train=x,
            y_train=categorical(fill("a", 40), levels=["a"]),
        )

        # An unsupported target eltype used to be reported with `@error`, which logs but
        # does not throw, so execution continued to `length(target_levels)` with
        # `target_levels` still `nothing` and the user saw a `MethodError` instead.
        @test_throws ErrorException fit(
            EvoTreeClassifier(nrounds=3); x_train=x, y_train=rand(40)
        )
    end

    @testset "empty subsample" begin
        rng = Xoshiro(11)
        x = rand(rng, 40, 3)
        y = 2 .* x[:, 1] .+ 0.2 .* randn(rng, 40)

        # `cond` is `round(UInt8, 255 * rowsample)`, so a rowsample below 0.00196 keeps
        # only mask bytes equal to zero, roughly 1 in 256 rows. On small data the draw
        # comes up empty, which must be reported rather than silently producing a model
        # that predicts the bias for every row.
        @test_throws ErrorException fit(
            EvoTreeRegressor(nrounds=5, max_depth=3, rowsample=0.001, min_weight=0.0, seed=1);
            x_train=x, y_train=y, verbosity=0
        )

        # A normal rowsample is unaffected.
        m = fit(
            EvoTreeRegressor(nrounds=10, max_depth=3, rowsample=0.5, seed=1);
            x_train=x, y_train=y, verbosity=0
        )
        @test all(isfinite, predict(m, x))
    end

    @testset "importance with no splits" begin
        rng = Xoshiro(11)
        x = rand(rng, 300, 4)
        y = rand(rng, 300)

        # A model with no split anywhere has zero total gain. Normalising by that total
        # would give NaN for every feature, so the zeros are returned as they are.
        for config in (
            EvoTreeRegressor(nrounds=0),
            EvoTreeRegressor(nrounds=5, max_depth=4, gamma=1e9),
        )
            m = fit(config; x_train=x, y_train=y)
            imp = EvoTrees.importance(m)
            @test !any(isnan(v) for (_, v) in imp)
            @test all(v == 0 for (_, v) in imp)
            @test length(imp) == 4
        end

        # A model that does split still normalises to one.
        m = fit(EvoTreeRegressor(nrounds=20, max_depth=4); x_train=x, y_train=y)
        imp = EvoTrees.importance(m)
        @test sum(v for (_, v) in imp) ≈ 1
        @test issorted([v for (_, v) in imp]; rev=true)

        # Ordering is stable across calls, and duplicate names are not collapsed.
        @test first.(EvoTrees.importance(m)) == first.(EvoTrees.importance(m))
        @test length(EvoTrees.importance(m; feature_names=[:a, :a, :b, :c])) == 4
    end

    @testset "gamma target support" begin
        rng = Xoshiro(21)
        x = rand(rng, 200, 3)
        ypos = 1.0 .+ rand(rng, 200)

        m = fit(EvoTreeRegressor(loss=:gamma, nrounds=5); x_train=x, y_train=ypos)
        @test length(m.trees) == 5

        for bad in (0.0, -1.0)
            y = copy(ypos)
            y[7] = bad
            @test_throws ErrorException fit(
                EvoTreeRegressor(loss=:gamma, nrounds=5); x_train=x, y_train=y
            )
        end

        ymat = hcat(ypos, ypos .+ 1)
        m = fit(EvoTreeRegressor(loss=:gamma, nrounds=5); x_train=x, y_train=ymat)
        @test length(m.trees) == 5
        ymat[5, 2] = 0.0
        @test_throws ErrorException fit(
            EvoTreeRegressor(loss=:gamma, nrounds=5); x_train=x, y_train=ymat
        )

        yzero = copy(ypos)
        yzero[7] = 0.0
        for loss in (:poisson, :tweedie)
            m = fit(EvoTreeRegressor(loss=loss, nrounds=5); x_train=x, y_train=yzero)
            @test length(m.trees) == 5
        end
    end

    @testset "early stopping returns the best iteration" begin
        rng = Xoshiro(1)
        n = 4_000
        x = rand(rng, n, 10)
        y = sin.(x[:, 1] .* 3) .+ 1.5 .* randn(rng, n)
        xt, yt = x[1:2500, :], y[1:2500]
        xe, ye = x[2501:end, :], y[2501:end]

        # The trees grown while confirming the optimum are overfit by construction, so the
        # returned model must not depend on how long early stopping waits.
        results = map((10, 25, 50, 100)) do esr
            m = fit(
                EvoTreeRegressor(nrounds=1000, max_depth=6, eta=0.1,
                                 early_stopping_rounds=esr, metric=:mse);
                x_train=xt, y_train=yt, x_eval=xe, y_eval=ye, verbosity=0,
            )
            @test m.info[:nrounds] == m.info[:logger][:best_iter]
            @test length(m.trees) == m.info[:logger][:best_iter]
            sqrt(mean((predict(m, xe) .- ye) .^ 2))
        end
        @test all(r -> r ≈ results[1], results)

        # Without an eval set there is no logger and nothing is dropped.
        m = fit(EvoTreeRegressor(nrounds=30, max_depth=4); x_train=xt, y_train=yt)
        @test m.info[:nrounds] == 30
        @test length(m.trees) == 30

        # `bagging_size` trees are grown per round, so truncation must account for it.
        mb = fit(
            EvoTreeRegressor(nrounds=1000, max_depth=6, eta=0.1, bagging_size=3,
                             early_stopping_rounds=15, metric=:mse);
            x_train=xt, y_train=yt, x_eval=xe, y_eval=ye, verbosity=0,
        )
        @test length(mb.trees) == 3 * mb.info[:nrounds]
        @test mb.info[:nrounds] == mb.info[:logger][:best_iter]

        # `bagging_size` defaults to 1, where the per-round tree count must still be 1.
        m1 = fit(
            EvoTreeRegressor(nrounds=1000, max_depth=6, eta=0.1, bagging_size=1,
                             early_stopping_rounds=15, metric=:mse);
            x_train=xt, y_train=yt, x_eval=xe, y_eval=ye, verbosity=0,
        )
        @test length(m1.trees) == m1.info[:nrounds]
        @test m1.info[:nrounds] == m1.info[:logger][:best_iter]

        # An eval set supplied for monitoring only, with early stopping never firing, must
        # return every tree that was asked for.
        mm = fit(
            EvoTreeRegressor(nrounds=30, max_depth=6, eta=0.1, early_stopping_rounds=10_000, metric=:mse);
            x_train=xt, y_train=yt, x_eval=xe, y_eval=ye, verbosity=0,
        )
        @test mm.info[:nrounds] == 30
        @test length(mm.trees) == 30
        @test mm.info[:logger][:metrics][end] ≈ mean((predict(mm, xe) .- ye) .^ 2)

        # A run that improves to the final round keeps every tree.
        mf = fit(
            EvoTreeRegressor(nrounds=5, max_depth=4, eta=0.5, early_stopping_rounds=100, metric=:mse);
            x_train=xt, y_train=yt, x_eval=xt, y_eval=yt, verbosity=0,
        )
        @test mf.info[:nrounds] == 5
        @test length(mf.trees) == 5
    end

end

@testset "bias distinct from trees" begin
    seed!(3)
    x = rand(200, 3)
    y = 2 .* x[:, 1] .+ 0.2 .* randn(200)

    m0 = fit(EvoTreeRegressor(nrounds=0); x_train=x, y_train=y, verbosity=0)
    @test isempty(m0.trees)
    @test length(m0.bias) == 1
    @test predict(m0, x) ≈ fill(Float32(mean(y)), size(x, 1))
    @test predict(m0, x; ntree_limit=0) == predict(m0, x)
    # Matrix-API eval callback starts from bias, matching the table constructor.
    cb0 = EvoTrees.CallBack(EvoTreeRegressor(nrounds=0), m0, x, y, EvoTrees.CPU)
    @test cb0.p[1, :] ≈ fill(m0.bias[1], size(x, 1))

    m0_raw = fit(EvoTreeRegressor(nrounds=0, scale_target=false); x_train=x, y_train=y, verbosity=0)
    @test predict(m0_raw, x) ≈ fill(m0_raw.bias[1], size(x, 1))

    m = fit(EvoTreeRegressor(nrounds=5, max_depth=3); x_train=x, y_train=y, verbosity=0)
    @test length(m.trees) == 5
    @test predict(m, x; ntree_limit=0) ≈ predict(m0, x)

    info = Dict{Symbol,Any}(:feature_names => [:x], :edges => [[0.5]], :feattypes => [true])
    constructed = EvoTree{EvoTrees.MSE,1}(EvoTrees.MSE, 1, [0.5], info)
    @test constructed.bias == Float32[0.5]
    @test isempty(constructed.trees)

    path = joinpath(tempdir(), "evotrees-bias-test.bson")
    EvoTrees.save(m, path)
    loaded = EvoTrees.load(path)
    @test loaded.bias == m.bias
    @test length(loaded.trees) == length(m.trees)
    @test predict(loaded, x) == predict(m, x)
@testset "save and load" begin
    x = rand(Xoshiro(1), 500, 4)
    y = x[:, 1] .+ rand(Xoshiro(2), 500)
    m = fit(EvoTreeRegressor(nrounds=10, max_depth=3, seed=1); x_train=x, y_train=y, verbosity=0)
    path = joinpath(mktempdir(), "m.bson")
    EvoTrees.save(m, path)
    back = EvoTrees.load(path)
    @test predict(back, x) == predict(m, x)
    @test back.bias == m.bias
    @test length(back.trees) == length(m.trees)
    # what `save` writes now carries the version, so a later layout change has a key to read
    @test haskey(back.info, :save_version)

    # `save` writes to an IO stream as well as a path, so `load` reads one back
    io = IOBuffer()
    EvoTrees.save(m, io)
    seekstart(io)
    @test predict(EvoTrees.load(io), x) == predict(m, x)
    open(f -> EvoTrees.save(m, f), path, "w")
    @test predict(open(EvoTrees.load, path), x) == predict(m, x)

    # Before v0.20 the intercept was a leading single-leaf tree and there was no `bias` field.
    # BSON rebuilds a struct by position, so such a model puts its trees into `bias` and fails to
    # load. The shape test and the upgrade are exercised directly rather than through a binary
    # fixture; the whole path was checked against a file written by the registered v0.19.0.
    lead = EvoTrees.Tree{EvoTrees.MSE,1}(zeros(Int, 1), zeros(UInt8, 1), zeros(Float32, 1),
        zeros(Float32, 1), reshape(copy(m.bias), :, 1), zeros(Bool, 1))
    legacy = EvoTrees.EvoTreeLegacyPreV20{EvoTrees.MSE,1}(
        EvoTrees.MSE, m.K, vcat([lead], m.trees), copy(m.info))
    upgraded = EvoTrees._upgrade(legacy)
    @test upgraded isa EvoTrees.EvoTree
    @test upgraded.bias == m.bias
    @test length(upgraded.trees) == length(m.trees)
    @test predict(upgraded, x) == predict(m, x)

    # the old layout is recognised by its field count and type name, the new one is not
    typedoc = Dict(:tag => "datatype", :name => Any["EvoTrees", "EvoTree"], :params => Any[])
    @test EvoTrees._is_pre_v20(Dict(:tag => "struct", :type => typedoc, :data => Any[1, 2, 3, 4]))
    @test !EvoTrees._is_pre_v20(Dict(:tag => "struct", :type => typedoc, :data => Any[1, 2, 3, 4, 5]))
    @test !EvoTrees._is_pre_v20(Dict(:tag => "struct",
        :type => Dict(:tag => "datatype", :name => Any["Other", "Thing"], :params => Any[]),
        :data => Any[1, 2, 3, 4]))
    @test !EvoTrees._is_pre_v20(nothing)
end

end

@testset "eval is train reuses x_bin" begin
    params = EvoTreeRegressor(loss=:mse, nrounds=10, seed=123)
    m_reuse = fit(params; x_train, y_train, x_eval=x_train, y_eval=y_train, verbosity=0)
    m_copy = fit(params; x_train, y_train, x_eval=copy(x_train), y_eval=copy(y_train), verbosity=0)
    @test EvoTrees.predict(m_reuse, x_train) == EvoTrees.predict(m_copy, x_train)
end

@testset "predict in blocks of rows" begin
    B = EvoTrees.PREDICT_BLOCK_ROWS
    nobs = B * Threads.nthreads() + 3
    x = rand(Xoshiro(4), nobs, 3)
    y = x[:, 1] .+ x[:, 2] .^ 2 .+ 0.1 .* randn(Xoshiro(5), nobs)
    models = [
        fit(EvoTreeRegressor(nrounds=10, max_depth=4); x_train=x, y_train=y, verbosity=0),
        fit(EvoTreeMLE(nrounds=10, max_depth=4); x_train=x, y_train=y, verbosity=0),
        fit(EvoTreeClassifier(nrounds=10, max_depth=4); x_train=x, y_train=round.(Int, 2 .* y), verbosity=0),
    ]
    # the rows on either side of each block edge score as they do alone
    rows = [1; vec([k * B + d for d in 0:1, k in 1:nobs÷B]); nobs]
    for m in models
        p = predict(m, x)
        @test all(p[i, :] == vec(predict(m, x[i:i, :])) for i in rows)
    end
end
