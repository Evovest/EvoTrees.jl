using Test
using Statistics
using Random
using EvoTrees
using EvoTrees: fit, predict

@testset "scale_target" begin
    rng = Xoshiro(42)
    n = 1_000
    x = randn(rng, n, 3)
    y_base = 2.0 .* x[:, 1] .- x[:, 2] .+ 0.3 .* randn(rng, n)
    y_pos = exp.(0.4 .* x[:, 1] .- 0.2 .* x[:, 2] .+ 0.1 .* randn(rng, n))
    y_tw = y_pos .* (rand(rng, n) .> 0.25)

    @testset "affine invariance for linear-link losses" begin
        a, b = 10_000.0, 1_000.0
        y_hi = a .+ b .* y_base
        y_lo = -500.0 .+ 1e-3 .* y_base

        for (loss, extra) in (
            (:mse, (gamma=0.5, L2=1.0, lambda=0.5)),
            (:mae, (gamma=0.5, L2=1.0, lambda=0.5)),
            (:quantile, (alpha=0.3, gamma=0.1, L2=1.0, lambda=0.5)),
            (:multiquantile, (alphas=[0.2, 0.5, 0.8], gamma=0.1, L2=1.0, lambda=0.5)),
            (:cred_std, (gamma=0.5, L2=1.0, lambda=0.5)),
            (:cred_var, (gamma=0.5, L2=1.0, lambda=0.5)),
        )
            cfg = EvoTreeRegressor(; loss, nrounds=15, max_depth=4, eta=0.2, nbins=16, seed=7, extra...)
            m0 = fit(cfg; x_train=x, y_train=y_base, verbosity=0)
            mhi = fit(cfg; x_train=x, y_train=y_hi, verbosity=0)
            mlo = fit(cfg; x_train=x, y_train=y_lo, verbosity=0)

            p0 = predict(m0, x)
            phi = predict(mhi, x)
            plo = predict(mlo, x)

            @test phi ≈ a .+ b .* p0 rtol = 1e-4
            @test plo ≈ -500.0 .+ 1e-3 .* p0 rtol = 1e-4
            @test [t.feat for t in mhi.trees] == [t.feat for t in m0.trees]
        end
    end

    @testset "affine invariance for MLE2P losses (including extreme small scale)" begin
        for loss in (:gaussian_mle, :logistic_mle, :student_mle)
            cfg = EvoTreeMLE(; loss, nrounds=20, max_depth=4, eta=0.1, L2=2.0, lambda=0.5, gamma=0.2, nbins=16, seed=9)
            m0 = fit(cfg; x_train=x, y_train=y_base, verbosity=0)
            p0 = predict(m0, x)

            for (a, b) in ((1_000.0, 1_000.0), (-5.0, 1e-8))
                y_s = a .+ b .* y_base
                ms = fit(cfg; x_train=x, y_train=y_s, verbosity=0)
                ps = predict(ms, x)
                @test ps[:, 1] ≈ a .+ b .* p0[:, 1] rtol = 1e-4
                @test ps[:, 2] ≈ b .* p0[:, 2] rtol = 1e-4
            end
        end

        # EvoTreeGaussian defaults to scale_target=true as well
        mg0 = fit(EvoTreeGaussian(; nrounds=15, max_depth=4, L2=2.0, gamma=0.2, seed=9); x_train=x, y_train=y_base, verbosity=0)
        mg1 = fit(EvoTreeGaussian(; nrounds=15, max_depth=4, L2=2.0, gamma=0.2, seed=9); x_train=x, y_train=(500.0 .+ 200.0 .* y_base), verbosity=0)
        @test predict(mg1, x)[:, 1] ≈ 500.0 .+ 200.0 .* predict(mg0, x)[:, 1] rtol = 1e-4
        @test predict(mg1, x)[:, 2] ≈ 200.0 .* predict(mg0, x)[:, 2] rtol = 1e-4
    end

    @testset "0-shift multiplicative invariance for Gamma and Tweedie" begin
        for (loss, yy) in ((:gamma, y_pos), (:tweedie, y_tw))
            cfg = EvoTreeRegressor(; loss, nrounds=20, max_depth=4, eta=0.1, L2=2.0, lambda=0.5, gamma=0.2, nbins=16, seed=5)
            m0 = fit(cfg; x_train=x, y_train=yy, verbosity=0)
            p0 = predict(m0, x)
            @test m0.info[:target_shift] == Float32[0.0]
            @test m0.info[:target_scale][1] ≈ Float32(mean(yy)) rtol = 1e-5

            for b in (1e-3, 1e3)
                mb = fit(cfg; x_train=x, y_train=(b .* yy), verbosity=0)
                @test predict(mb, x) ≈ b .* p0 rtol = 1e-4
                @test [t.feat for t in mb.trees] == [t.feat for t in m0.trees]
            end
        end
    end

    @testset "decorrelation penalty scale invariance" begin
        ctrl = x[:, 1] .+ 0.3 .* randn(Xoshiro(15), n)
        cfg_mse = EvoTreeRegressor(; loss=:mse, nrounds=20, max_depth=4, eta=0.2, ctrl_lambda=5.0, seed=3)
        m0 = fit(cfg_mse; x_train=x, y_train=y_base, ctrl_train=ctrl, x_eval=x, y_eval=y_base, ctrl_eval=ctrl, verbosity=0)
        m1 = fit(cfg_mse; x_train=x, y_train=(100.0 .+ 50.0 .* y_base), ctrl_train=ctrl, x_eval=x, y_eval=(100.0 .+ 50.0 .* y_base), ctrl_eval=ctrl, verbosity=0)
        @test predict(m1, x) ≈ 100.0 .+ 50.0 .* predict(m0, x) rtol = 1e-4
        @test m1.info[:logger][:metrics][end] ≈ 50.0^2 * m0.info[:logger][:metrics][end] rtol = 1e-4

        cfg_mle = EvoTreeMLE(; loss=:gaussian_mle, nrounds=15, max_depth=4, eta=0.1, ctrl_lambda=5.0, seed=3)
        g0 = fit(cfg_mle; x_train=x, y_train=y_base, ctrl_train=ctrl, x_eval=x, y_eval=y_base, ctrl_eval=ctrl, verbosity=0)
        g1 = fit(cfg_mle; x_train=x, y_train=(100.0 .+ 50.0 .* y_base), ctrl_train=ctrl, x_eval=x, y_eval=(100.0 .+ 50.0 .* y_base), ctrl_eval=ctrl, verbosity=0)
        @test predict(g1, x)[:, 1] ≈ 100.0 .+ 50.0 .* predict(g0, x)[:, 1] rtol = 1e-4
        @test predict(g1, x)[:, 2] ≈ 50.0 .* predict(g0, x)[:, 2] rtol = 1e-4
        @test g1.info[:logger][:metrics][end] ≈ g0.info[:logger][:metrics][end] - log(50.0) rtol = 1e-4
    end

    @testset "multi-target with heterogeneous scales" begin
        y2_base = .-x[:, 1] .+ 1.5 .* x[:, 3] .+ 0.3 .* randn(Xoshiro(8), n)
        Y0 = hcat(y_base, y2_base)
        Y_het = hcat(1e3 .* y_base .+ 5e4, 1e-2 .* y2_base .- 3.0)

        for loss in (:mse, :mae)
            cfg = EvoTreeRegressor(; loss, nrounds=25, max_depth=4, eta=0.2, L2=1.0, gamma=0.2, seed=4)
            m0 = fit(cfg; x_train=x, y_train=Y0, verbosity=0)
            mh = fit(cfg; x_train=x, y_train=Y_het, verbosity=0)
            p0, ph = predict(m0, x), predict(mh, x)
            @test ph[:, 1] ≈ 1e3 .* p0[:, 1] .+ 5e4 rtol = 1e-4
            @test ph[:, 2] ≈ 1e-2 .* p0[:, 2] .- 3.0 rtol = 1e-4
        end

        cfg_mle = EvoTreeMLE(; loss=:gaussian_mle, nrounds=20, max_depth=4, eta=0.1, L2=2.0, gamma=0.2, seed=4)
        gm0 = fit(cfg_mle; x_train=x, y_train=Y0, verbosity=0)
        gmh = fit(cfg_mle; x_train=x, y_train=Y_het, verbosity=0)
        gp0, gph = predict(gm0, x), predict(gmh, x)
        @test gph[:, 1] ≈ 1e3 .* gp0[:, 1] .+ 5e4 rtol = 1e-4
        @test gph[:, 2] ≈ 1e3 .* gp0[:, 2] rtol = 1e-4
        @test gph[:, 3] ≈ 1e-2 .* gp0[:, 3] .- 3.0 rtol = 1e-4
        @test gph[:, 4] ≈ 1e-2 .* gp0[:, 4] rtol = 1e-4

        Ypos0 = hcat(y_pos, exp.(0.3 .* x[:, 3] .+ 0.1 .* randn(Xoshiro(12), n)))
        Ypos_het = hcat(1e3 .* Ypos0[:, 1], 1e-3 .* Ypos0[:, 2])
        for loss in (:gamma, :tweedie)
            cfg = EvoTreeRegressor(; loss, nrounds=20, max_depth=4, eta=0.1, L2=1.0, gamma=0.1, seed=4)
            m0 = fit(cfg; x_train=x, y_train=Ypos0, verbosity=0)
            mh = fit(cfg; x_train=x, y_train=Ypos_het, verbosity=0)
            p0, ph = predict(m0, x), predict(mh, x)
            @test ph[:, 1] ≈ 1e3 .* p0[:, 1] rtol = 1e-4
            @test ph[:, 2] ≈ 1e-3 .* p0[:, 2] rtol = 1e-4
        end
    end

    @testset "StudentMLE outlier robustness under scaling" begin
        rng_o = Xoshiro(77)
        no = 2_000
        xo = randn(rng_o, no, 2)
        yo = 3.0 .+ 0.5 .* xo[:, 1] .+ 0.2 .* randn(rng_o, no)
        yo[1:20] .= 1e4  # 1% gross outliers -> sample std ≈ 1000
        m = fit(EvoTreeMLE(; loss=:student_mle, nu=4.0, nrounds=40, max_depth=4, eta=0.1, seed=1);
            x_train=xo, y_train=yo, verbosity=0)
        @test abs(m.info[:target_shift][1] - 3.0) < 0.2
        @test m.info[:target_scale][1] < 2.0
        p = predict(m, xo[21:end, :])
        @test cor(p[:, 1], 3.0 .+ 0.5 .* xo[21:end, 1]) > 0.90
    end

    @testset "scale_target=false and excluded losses" begin
        m_off = fit(EvoTreeRegressor(; loss=:mse, nrounds=10, scale_target=false, seed=1);
            x_train=x, y_train=(100.0 .+ 10.0 .* y_base), verbosity=0)
        @test !haskey(m_off.info, :target_scale)
        @test !haskey(m_off.info, :target_shift)
        @test m_off.bias[1] ≈ Float32(mean(100.0 .+ 10.0 .* y_base))

        # Excluded losses do not record target scalers
        yb = Float64.(y_base .> 0)
        m_ll = fit(EvoTreeRegressor(; loss=:logloss, nrounds=5); x_train=x, y_train=yb, verbosity=0)
        m_po = fit(EvoTreeRegressor(; loss=:poisson, nrounds=5); x_train=x, y_train=round.(y_pos), verbosity=0)
        m_cl = fit(EvoTreeClassifier(; nrounds=5); x_train=x, y_train=Int.(y_base .> 0) .+ 1, verbosity=0)
        gid = repeat(1:20, inner=n ÷ 20)
        m_pr = fit(EvoTreeRegressor(; loss=:pearson, nrounds=5); x_train=x, y_train=y_base, group_train=gid, verbosity=0)
        m_lr = fit(EvoTreeRegressor(; loss=:lambdarank, nrounds=5); x_train=x, y_train=abs.(round.(y_base)), group_train=gid, verbosity=0)
        for m in (m_ll, m_po, m_cl, m_pr, m_lr)
            @test !haskey(m.info, :target_scale)
            @test !haskey(m.info, :target_shift)
        end

        @test_throws ErrorException EvoTreeRegressor(; scale_target="yes")
        @test_throws ErrorException EvoTreeMLE(; scale_target=1)
        @test_throws ErrorException EvoTreeGaussian(; scale_target=0)
    end

    @testset "constant target, subnormal scale, and weight validation guards" begin
        for val in (42.0, 0.1)
            y_const = fill(val, n)
            for cfg in (
                EvoTreeRegressor(; loss=:mse, nrounds=5),
                EvoTreeRegressor(; loss=:gamma, nrounds=5),
                EvoTreeMLE(; loss=:gaussian_mle, nrounds=5),
                EvoTreeMLE(; loss=:logistic_mle, nrounds=5),
                EvoTreeMLE(; loss=:student_mle, nrounds=5),
            )
                m = fit(cfg; x_train=x, y_train=y_const, verbosity=0)
                p = predict(m, x)
                @test all(isfinite, p)
                @test p[:, 1] ≈ fill(Float32(val), n) atol = 1e-3
                if !(cfg isa EvoTreeRegressor && cfg.loss == :gamma)
                    @test m.info[:target_scale] == Float32[1.0]
                end
            end
        end

        # Subnormal Float32 scale falls back to 1.0 instead of underflowing to 0.0f0
        y_tiny = 1e-40 .* y_base
        m_tiny = fit(EvoTreeMLE(; loss=:gaussian_mle, nrounds=2); x_train=x, y_train=y_tiny, x_eval=x, y_eval=y_tiny, verbosity=0)
        @test m_tiny.info[:target_scale] == Float32[1.0]
        @test all(isfinite, m_tiny.info[:logger][:metrics])

        # Short or non-positive weight vectors are caught before scaler loops
        @test_throws AssertionError fit(EvoTreeRegressor(; loss=:mse, nrounds=2); x_train=x, y_train=y_base, w_train=ones(n - 1), verbosity=0)
        @test_throws AssertionError fit(EvoTreeRegressor(; loss=:mse, nrounds=2); x_train=x, y_train=y_base, w_train=zeros(n), verbosity=0)
    end

    @testset "offsets with scale_target=true" begin
        y_s = 100.0 .+ 10.0 .* y_base
        off = 100.0 .+ 5.0 .* x[:, 1]
        m = fit(EvoTreeRegressor(; loss=:mse, nrounds=20, max_depth=4, eta=0.2, seed=1);
            x_train=x, y_train=y_s, offset_train=off, x_eval=x, y_eval=y_s, offset_eval=off, verbosity=0)
        full_pred = off .+ predict(m, x)
        @test m.info[:logger][:metrics][end] ≈ mean((full_pred .- y_s) .^ 2) rtol = 1e-4
        @test mean((full_pred .- y_s) .^ 2) < 0.25 * var(y_s)

        # GaussianMLE with offset: full_loc = off[:, 1] + pred[:, 1], full_scale = off[:, 2] .* pred[:, 2]
        off_mle = hcat(off, fill(10.0, n))
        mg = fit(EvoTreeMLE(; loss=:gaussian_mle, nrounds=20, max_depth=4, eta=0.1, seed=1);
            x_train=x, y_train=y_s, offset_train=off_mle, x_eval=x, y_eval=y_s, offset_eval=off_mle, verbosity=0)
        pg = predict(mg, x)
        full_loc = off_mle[:, 1] .+ pg[:, 1]
        full_scale = off_mle[:, 2] .* pg[:, 2]
        p_link = Matrix(hcat(Float32.(full_loc), Float32.(log.(full_scale)))')
        w1 = ones(Float32, n)
        @test mg.info[:logger][:metrics][end] ≈ EvoTrees.gaussian_mle(p_link, Float32.(y_s), w1, similar(w1)) rtol = 1e-4

        # Gamma and Tweedie with offset: full_pred = off .* pred
        for (loss, yy) in ((:gamma, 50.0 .* y_pos), (:tweedie, 50.0 .* y_tw))
            off_pos = fill(50.0, n)
            mp = fit(EvoTreeRegressor(; loss, nrounds=20, max_depth=4, eta=0.1, seed=1);
                x_train=x, y_train=yy, offset_train=off_pos, x_eval=x, y_eval=yy, offset_eval=off_pos, verbosity=0)
            full_p = off_pos .* predict(mp, x)
            p_log = Matrix(Float32.(log.(full_p))')
            feval = EvoTrees.metric_dict[loss]
            kw = EvoTrees._metric_params(feval, EvoTreeRegressor(; loss))
            @test mp.info[:logger][:metrics][end] ≈ feval(p_log, Float32.(yy), w1, similar(w1); kw...) rtol = 1e-4
        end
    end

    @testset "SHAP equivariance and BSON round-trip" begin
        cfg = EvoTreeRegressor(; loss=:mse, nrounds=10, max_depth=4, eta=0.2, gamma=0.1, seed=2)
        m0 = fit(cfg; x_train=x, y_train=y_base, verbosity=0)
        m1 = fit(cfg; x_train=x, y_train=(250.0 .+ 25.0 .* y_base), verbosity=0)
        @test EvoTrees.shap(m1, x) ≈ 25.0 .* EvoTrees.shap(m0, x) rtol = 1e-4

        io = IOBuffer()
        EvoTrees.save(m1, io)
        seekstart(io)
        loaded = EvoTrees.load(io)
        @test loaded.info[:target_shift] == m1.info[:target_shift]
        @test loaded.info[:target_scale] == m1.info[:target_scale]
        @test predict(loaded, x) == predict(m1, x)

        # Legacy model without `:target_scale` predicts identically to an unscaled model
        raw_info = copy(m0.info)
        delete!(raw_info, :target_shift)
        delete!(raw_info, :target_scale)
        legacy = EvoTree{EvoTrees.MSE,1}(EvoTrees.MSE, 1, copy(m0.bias), copy(m0.trees), raw_info)
        @test all(isfinite, predict(legacy, x))
    end
end
