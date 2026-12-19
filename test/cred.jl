using Test
using Statistics
using Random
using EvoTrees
using EvoTrees: fit, predict, CredStd, CredVar, node_gain, split_gain, _leaf_value

@testset "Credibility losses (:cred_std, :cred_var)" begin

    @testset "default metric is :mse" begin
        for loss in (:cred_std, :cred_var)
            @test EvoTreeRegressor(; loss).metric == :mse
            @test EvoTreeRegressor(; loss, metric=:mae).metric == :mae
        end
    end

    @testset "lambda affects split gain and leaf predictions" begin
        rng = Xoshiro(7)
        x = reshape(collect(range(-2.0, 2.0, length=400)), :, 1)
        y = sin.(x[:, 1]) .+ 0.5 .* randn(rng, 400)

        for loss in (:cred_std, :cred_var)
            L = EvoTrees._loss2type_dict[loss]
            ∑ = [20.0, 120.0, 100.0]
            ∑L = [15.0, 60.0, 50.0]

            g0 = split_gain(L, ∑, ∑L, 50.0, 50.0, 0.0, 1.0, eps(Float64)) -
                 node_gain(L, ∑, 0.0, 1.0, eps(Float64))
            g1 = split_gain(L, ∑, ∑L, 50.0, 50.0, 1.0, 1.0, eps(Float64)) -
                 node_gain(L, ∑, 1.0, 1.0, eps(Float64))
            @test g1 < g0

            c0 = EvoTreeRegressor(; loss, nrounds=10, eta=0.1, lambda=0.0, L2=1.0, max_depth=3, seed=1)
            c1 = EvoTreeRegressor(; loss, nrounds=10, eta=0.1, lambda=2.0, L2=1.0, max_depth=3, seed=1)
            @test abs(_leaf_value(L, ∑..., c1.lambda, c1.L2, eps())) < abs(_leaf_value(L, ∑..., c0.lambda, c0.L2, eps()))

            m0 = fit(c0; x_train=x, y_train=y, verbosity=0)
            m1 = fit(c1; x_train=x, y_train=y, verbosity=0)
            @test !isapprox(predict(m0, x), predict(m1, x); rtol=1e-3)
        end
    end

    @testset "scale equivariance across target magnitudes and CPU/GPU eps" begin
        rng = Xoshiro(19)
        n = 500
        x = randn(rng, n, 3)
        f = sin.(x[:, 1]) .+ 0.5 .* x[:, 2]
        y = f .+ ifelse.(x[:, 3] .> 0, 0.2, 1.5) .* randn(rng, n)
        scale = 1e-5

        for loss in (:cred_std, :cred_var)
            L = EvoTrees._loss2type_dict[loss]
            # Gains scale linearly with target scale, independent of absolute eps (CPU vs GPU)
            ∑ = [2.0, 100.0, 100.0]
            ∑L = [8.0, 40.0, 50.0]
            ∑s = [2.0 * scale, 100.0 * scale^2, 100.0]
            ∑Ls = [8.0 * scale, 40.0 * scale^2, 50.0]

            g_ref = split_gain(L, ∑, ∑L, 50.0, 50.0, 0.0, 1.0, eps(Float64)) -
                    node_gain(L, ∑, 0.0, 1.0, eps(Float64))
            g_small_cpu = split_gain(L, ∑s, ∑Ls, 50.0, 50.0, 0.0, 1.0, eps(Float64)) -
                          node_gain(L, ∑s, 0.0, 1.0, eps(Float64))
            g_small_gpu_eps = split_gain(L, ∑s, ∑Ls, 50.0, 50.0, 0.0, 1.0, 1e-8) -
                              node_gain(L, ∑s, 0.0, 1.0, 1e-8)

            @test isapprox(g_small_cpu, g_ref * scale; rtol=1e-6)
            @test isapprox(g_small_gpu_eps, g_ref * scale; rtol=1e-6)

            cfg = EvoTreeRegressor(; loss, nrounds=30, eta=0.1, max_depth=4, L2=1.0, lambda=0.5, seed=123)
            m_ref = fit(cfg; x_train=x, y_train=y, verbosity=0)
            m_small = fit(cfg; x_train=x, y_train=y .* scale, verbosity=0)
            @test isapprox(predict(m_small, x), predict(m_ref, x) .* scale; rtol=1e-4)
        end
    end

    @testset "tiny-leaf and zero-variance stability" begin
        for loss in (:cred_std, :cred_var)
            L = EvoTrees._loss2type_dict[loss]
            # Parent with variance 1.0, single-observation child with tiny residual 1e-6
            ∑ = [0.0, 100.0, 100.0]
            ∑L = [1e-6, 1e-12, 1.0]
            g = split_gain(L, ∑, ∑L, 1.0, 99.0, 0.0, 0.0, eps(Float64)) -
                node_gain(L, ∑, 0.0, 0.0, eps(Float64))
            @test isfinite(g)
            @test g < 1e-5

            # Zero-variance parent (all residuals identical) produces zero gain, no NaN
            ∑_const = [50.0, 25.0, 100.0]
            ∑L_const = [25.0, 12.5, 50.0]
            g_const = split_gain(L, ∑_const, ∑L_const, 50.0, 50.0, 0.0, 1.0, eps(Float64)) -
                      node_gain(L, ∑_const, 0.0, 1.0, eps(Float64))
            @test isfinite(g_const)
            @test g_const <= 0.0
        end
    end

    @testset "monotone constraints" begin
        rng = Xoshiro(31)
        n = 600
        x = reshape(sort(rand(rng, n) .* 4), :, 1)
        y = sin.(x[:, 1]) .+ 0.3 .* randn(rng, n)

        # Verify sibling leaf monotonicity at every terminal split node of a tree
        function check_sibling_monotone(m, dir)
            for t in m.trees
                for n in eachindex(t.split)
                    t.split[n] || continue
                    l, r = n << 1, n << 1 + 1
                    if !t.split[l] && !t.split[r]
                        dir == 1 && (t.pred[1, l] <= t.pred[1, r] || return false)
                        dir == -1 && (t.pred[1, l] >= t.pred[1, r] || return false)
                    end
                end
            end
            return true
        end

        for loss in (:cred_std, :cred_var)
            for md in (1, 2)
                cfg_inc = EvoTreeRegressor(; loss, nrounds=50, eta=0.1, max_depth=md,
                    monotone_constraints=Dict(1 => 1), seed=123)
                m_inc = fit(cfg_inc; x_train=x, y_train=y, verbosity=0)
                @test all(diff(predict(m_inc, x)) .>= -1f-6)

                cfg_dec = EvoTreeRegressor(; loss, nrounds=50, eta=0.1, max_depth=md,
                    monotone_constraints=Dict(1 => -1), seed=123)
                m_dec = fit(cfg_dec; x_train=x, y_train=y, verbosity=0)
                @test all(diff(predict(m_dec, x)) .<= 1f-6)
            end

            cfg4_inc = EvoTreeRegressor(; loss, nrounds=50, eta=0.1, max_depth=4,
                monotone_constraints=Dict(1 => 1), seed=123)
            m4_inc = fit(cfg4_inc; x_train=x, y_train=y, verbosity=0)
            @test check_sibling_monotone(m4_inc, 1)

            cfg4_dec = EvoTreeRegressor(; loss, nrounds=50, eta=0.1, max_depth=4,
                monotone_constraints=Dict(1 => -1), seed=123)
            m4_dec = fit(cfg4_dec; x_train=x, y_train=y, verbosity=0)
            @test check_sibling_monotone(m4_dec, -1)
        end
    end

    @testset "1D tuple and 2D split_gain match 1D vector split_gain (CPU/GPU parity)" begin
        for loss in (:cred_std, :cred_var)
            L = EvoTrees._loss2type_dict[loss]
            # K == 1 tuple path used by GPU `_eval_split_bin`
            ∑_vec = [10.0, 80.0, 50.0]
            ∑L_vec = [6.0, 35.0, 25.0]
            sg_vec = split_gain(L, ∑_vec, ∑L_vec, 25.0, 25.0, 0.5, 1.0, 1e-8)
            sg_tup = split_gain(L, (10.0, 80.0, 50.0), (6.0, 35.0, 25.0), 25.0, 25.0, 0.5, 1.0, 1e-8)
            @test sg_vec ≈ sg_tup

            # K == 2 2D path used by GPU
            nodes_sum = [10.0 20.0; -5.0 12.0; 80.0 150.0; 45.0 90.0; 50.0 100.0]
            sums = [6.0 -2.0; -3.0 5.0; 35.0 70.0; 20.0 40.0; 25.0 40.0]
            for (node, col) in ((1, 1), (2, 2))
                w_l = sums[5, col]
                w_r = nodes_sum[5, node] - w_l
                ng1 = node_gain(L, nodes_sum[:, node], 0.5, 1.0, eps(Float64))
                ng2 = node_gain(L, nodes_sum, node, 2, 0.5, 1.0, eps(Float64))
                sg1 = split_gain(L, nodes_sum[:, node], sums[:, col], w_l, w_r, 0.5, 1.0, eps(Float64))
                sg2 = split_gain(L, nodes_sum, node, sums, col, 2, w_l, w_r, 0.5, 1.0, eps(Float64))
                @test ng1 ≈ ng2
                @test sg1 ≈ sg2
            end
        end
    end

    @testset "no tiny-leaf corner-split bias under pure noise" begin
        rng = Xoshiro(42)
        N = 1000
        trials = 1000
        for loss in (:cred_std, :cred_var)
            L = EvoTrees._loss2type_dict[loss]
            g_tiny = 0.0
            g_bal = 0.0
            for _ in 1:trials
                d = randn(rng, N)
                m1_p, m2_p = sum(d), sum(abs2, d)
                ∑ = (m1_p, m2_p, Float64(N))
                gp = node_gain(L, ∑, 0.0, 1.0, eps(Float64))

                m1_t, m2_t = sum(view(d, 1:2)), sum(abs2, view(d, 1:2))
                g_tiny += split_gain(L, ∑, (m1_t, m2_t, 2.0), 2.0, Float64(N - 2), 0.0, 1.0, eps(Float64)) - gp

                m1_b, m2_b = sum(view(d, 1:500)), sum(abs2, view(d, 1:500))
                g_bal += split_gain(L, ∑, (m1_b, m2_b, 500.0), 500.0, 500.0, 0.0, 1.0, eps(Float64)) - gp
            end
            @test g_tiny / trials < g_bal / trials
        end
    end

    @testset "heteroscedastic regression fit (binary and oblivious)" begin
        rng = Xoshiro(99)
        n = 2_000
        X = randn(rng, n, 4)
        f = sin.(X[:, 1]) .+ 0.6 .* X[:, 2]
        y = f .+ ifelse.(X[:, 3] .> 0, 0.25, 2.0) .* randn(rng, n)
        base_mse = mean((f .- mean(y)) .^ 2)

        for loss in (:cred_std, :cred_var), tree_type in (:binary, :oblivious)
            cfg = EvoTreeRegressor(; loss, tree_type, nrounds=80, eta=0.08, max_depth=4,
                L2=1.0, lambda=0.5, rowsample=0.8, seed=123)
            m = fit(cfg; x_train=X[1:1500, :], y_train=y[1:1500], verbosity=0)
            p = predict(m, X[1501:end, :])
            @test all(isfinite, p)
            @test mean((p .- f[1501:end]) .^ 2) < base_mse * 0.35
        end
    end
end
