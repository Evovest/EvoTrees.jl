using Statistics
using EvoTrees
using EvoTrees: fit, predict
using CategoricalArrays
using Tables
using Random
using Test

@testset "EvoTrees" begin

    @testset "Internal API" begin
        include("core.jl")
        include("cred.jl")
        include("predict-leaf-idx.jl")
        include("shap.jl")
        include("metrics.jl")
        include("oblivious.jl")
        include("tables.jl")
        include("monotonic.jl")
        include("missings.jl")
        include("multi-target.jl")
        include("studentmle.jl")
        include("ranking.jl")
        include("dcor.jl")
        include("pearson-loss.jl")
        include("plot.jl")
        include("scale-target.jl")
    end

    @testset "MLJ" begin
        include("MLJ.jl")
    end
end
