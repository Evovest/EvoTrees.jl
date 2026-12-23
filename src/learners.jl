mutable struct EvoTreeRegressor <: MMI.Deterministic
    loss::Symbol
    metric::Symbol
    nrounds::Int
    bagging_size::Int
    early_stopping_rounds::Int
    early_stopping_tolerance::Float64
    L2::Float64
    lambda::Float64
    gamma::Float64
    eta::Float64
    max_depth::Int
    min_weight::Float64
    rowsample::Float64
    colsample::Float64
    nbins::Int
    alpha::Float64
    alphas::Vector{Float64}
    ndcg_k::Int
    rho::Float64
    monotone_constraints::Dict{Int,Int}
    ctrl_lambda::Float64
    ctrl_within_group::Bool
    scale_target::Bool
    tree_type::Symbol
    seed::Int
    device::Symbol
end

function EvoTreeRegressor(; kwargs...)

    # defaults arguments
    args = Dict{Symbol,Any}(
        :loss => :mse,
        :metric => nothing,
        :nrounds => 100,
        :bagging_size => 1,
        :early_stopping_rounds => typemax(Int),
        :early_stopping_tolerance => 0.0,
        :L2 => 1.0,
        :lambda => 0.0,
        :gamma => 0.0,
        :eta => 0.1,
        :max_depth => 6,
        :min_weight => 1.0,
        :rowsample => 1.0,
        :colsample => 1.0,
        :nbins => 64,
        :alpha => 0.5,
        :alphas => [0.1, 0.5, 0.9],
        :ndcg_k => typemax(Int),
        :rho => 1.5,
        :monotone_constraints => Dict{Int,Int}(),
        :ctrl_lambda => 0.0,
        :ctrl_within_group => false,
        :scale_target => true,
        :tree_type => :binary,
        :seed => 123,
        :device => :cpu
    )

    args_ignored = setdiff(keys(kwargs), keys(args))
    length(args_ignored) > 0 &&
        @info "The following kwargs are not supported and will be ignored: $(args_ignored)."

    args_override = intersect(keys(args), keys(kwargs))
    for arg in args_override
        args[arg] = kwargs[arg]
    end

    _loss_list = [:mse, :logloss, :poisson, :gamma, :tweedie, :mae, :quantile, :multiquantile, :cred_std, :cred_var, :lambdarank, :xendcg, :pearson]
    loss = Symbol(args[:loss])
    if loss == :linear
        loss = :mse
        @warn "`:linear` loss is no longer supported - `:mse` loss will be used."
    end
    if loss == :logistic
        loss = :logloss
        @warn "`:logistic` loss is no longer supported - `:logloss` will be used."
    end
    if loss ∉ _loss_list
        error("Invalid loss. Must be one of: $_loss_list")
    end

    _metric_list = [:mse, :rmse, :mae, :logloss, :poisson, :gamma, :tweedie, :quantile, :multiquantile, :gini, :ndcg, :pearson, :pearson_mse, :xendcg]
    if isnothing(args[:metric])
        if loss ∈ [:cred_std, :cred_var]
            metric = :mse
        elseif loss == :lambdarank
            metric = :ndcg
        else
            metric = loss
        end
    else
        metric = Symbol(args[:metric])
    end
    if metric ∉ _metric_list
        error("Invalid metric. Must be one of: $_metric_list")
    end

    tree_type = Symbol(args[:tree_type])
    device = Symbol(args[:device])
    check_args(args)
    alphas = Float64.(args[:alphas])

    model = EvoTreeRegressor(
        loss,
        metric,
        args[:nrounds],
        args[:bagging_size],
        args[:early_stopping_rounds],
        args[:early_stopping_tolerance],
        args[:L2],
        args[:lambda],
        args[:gamma],
        args[:eta],
        args[:max_depth],
        args[:min_weight],
        args[:rowsample],
        args[:colsample],
        args[:nbins],
        args[:alpha],
        alphas,
        args[:ndcg_k],
        Float64(args[:rho]),
        args[:monotone_constraints],
        Float64(args[:ctrl_lambda]),
        Bool(args[:ctrl_within_group]),
        Bool(args[:scale_target]),
        tree_type,
        args[:seed],
        device
    )

    return model
end

mutable struct EvoTreeCount <: MMI.Probabilistic
    loss::Symbol
    metric::Symbol
    nrounds::Int
    bagging_size::Int
    early_stopping_rounds::Int
    early_stopping_tolerance::Float64
    L2::Float64
    lambda::Float64
    gamma::Float64
    eta::Float64
    max_depth::Int
    min_weight::Float64
    rowsample::Float64
    colsample::Float64
    nbins::Int
    monotone_constraints::Dict{Int,Int}
    tree_type::Symbol
    seed::Int
    device::Symbol
end

function EvoTreeCount(; kwargs...)

    # defaults arguments
    args = Dict{Symbol,Any}(
        :nrounds => 100,
        :bagging_size => 1,
        :early_stopping_rounds => typemax(Int),
        :early_stopping_tolerance => 0.0,
        :L2 => 1.0,
        :lambda => 0.0,
        :gamma => 0.0,
        :eta => 0.1,
        :max_depth => 6,
        :min_weight => 1.0,
        :rowsample => 1.0,
        :colsample => 1.0,
        :nbins => 64,
        :monotone_constraints => Dict{Int,Int}(),
        :tree_type => :binary,
        :seed => 123,
        :device => :cpu
    )

    args_ignored = setdiff(keys(kwargs), keys(args))
    length(args_ignored) > 0 &&
        @info "The following kwargs are not supported and will be ignored: $(args_ignored)."

    args_override = intersect(keys(args), keys(kwargs))
    for arg in args_override
        args[arg] = kwargs[arg]
    end

    loss = :poisson
    metric = :poisson

    tree_type = Symbol(args[:tree_type])
    device = Symbol(args[:device])
    check_args(args)

    model = EvoTreeCount(
        loss,
        metric,
        args[:nrounds],
        args[:bagging_size],
        args[:early_stopping_rounds],
        args[:early_stopping_tolerance],
        args[:L2],
        args[:lambda],
        args[:gamma],
        args[:eta],
        args[:max_depth],
        args[:min_weight],
        args[:rowsample],
        args[:colsample],
        args[:nbins],
        args[:monotone_constraints],
        tree_type,
        args[:seed],
        device
    )

    return model
end

mutable struct EvoTreeClassifier <: MMI.Probabilistic
    loss::Symbol
    metric::Symbol
    nrounds::Int
    bagging_size::Int
    early_stopping_rounds::Int
    early_stopping_tolerance::Float64
    L2::Float64
    lambda::Float64
    gamma::Float64
    eta::Float64
    max_depth::Int
    min_weight::Float64
    rowsample::Float64
    colsample::Float64
    nbins::Int
    tree_type::Symbol
    seed::Int
    device::Symbol
end

function EvoTreeClassifier(; kwargs...)

    # defaults arguments
    args = Dict{Symbol,Any}(
        :nrounds => 100,
        :bagging_size => 1,
        :early_stopping_rounds => typemax(Int),
        :early_stopping_tolerance => 0.0,
        :L2 => 1.0,
        :lambda => 0.0,
        :gamma => 0.0,
        :eta => 0.1,
        :max_depth => 6,
        :min_weight => 1.0,
        :rowsample => 1.0,
        :colsample => 1.0,
        :nbins => 64,
        :tree_type => :binary,
        :seed => 123,
        :device => :cpu
    )

    args_ignored = setdiff(keys(kwargs), keys(args))
    length(args_ignored) > 0 &&
        @info "The following kwargs are not supported and will be ignored: $(args_ignored)."

    args_override = intersect(keys(args), keys(kwargs))
    for arg in args_override
        args[arg] = kwargs[arg]
    end

    loss = :mlogloss
    metric = :mlogloss

    tree_type = Symbol(args[:tree_type])
    device = Symbol(args[:device])
    check_args(args)

    model = EvoTreeClassifier(
        loss,
        metric,
        args[:nrounds],
        args[:bagging_size],
        args[:early_stopping_rounds],
        args[:early_stopping_tolerance],
        args[:L2],
        args[:lambda],
        args[:gamma],
        args[:eta],
        args[:max_depth],
        args[:min_weight],
        args[:rowsample],
        args[:colsample],
        args[:nbins],
        tree_type,
        args[:seed],
        device
    )

    return model
end

mutable struct EvoTreeMLE <: MMI.Probabilistic
    loss::Symbol
    metric::Symbol
    nrounds::Int
    bagging_size::Int
    early_stopping_rounds::Int
    early_stopping_tolerance::Float64
    L2::Float64
    lambda::Float64
    gamma::Float64
    eta::Float64
    max_depth::Int
    min_weight::Float64
    rowsample::Float64
    colsample::Float64
    nbins::Int
    monotone_constraints::Dict{Int,Int}
    ctrl_lambda::Float64
    ctrl_within_group::Bool
    scale_target::Bool
    tree_type::Symbol
    seed::Int
    device::Symbol
    nu::Float64
end

function EvoTreeMLE(; kwargs...)

    # defaults arguments
    args = Dict{Symbol,Any}(
        :loss => :gaussian_mle,
        :metric => nothing,
        :nrounds => 100,
        :bagging_size => 1,
        :early_stopping_rounds => typemax(Int),
        :early_stopping_tolerance => 0.0,
        :L2 => 1.0,
        :lambda => 0.0,
        :gamma => 0.0,
        :eta => 0.1,
        :max_depth => 6,
        :min_weight => 8.0,
        :rowsample => 1.0,
        :colsample => 1.0,
        :nbins => 64,
        :monotone_constraints => Dict{Int,Int}(),
        :ctrl_lambda => 0.0,
        :ctrl_within_group => false,
        :scale_target => true,
        :tree_type => :binary,
        :seed => 123,
        :device => :cpu,
        :nu => 4.0
    )

    args_ignored = setdiff(keys(kwargs), keys(args))
    length(args_ignored) > 0 &&
        @info "The following kwargs are not supported and will be ignored: $(args_ignored)."

    args_override = intersect(keys(args), keys(kwargs))
    for arg in args_override
        args[arg] = kwargs[arg]
    end

    _loss_list = [:gaussian_mle, :logistic_mle, :student_mle]
    loss = Symbol(args[:loss])
    if loss ∉ _loss_list
        error("Invalid loss. Must be one of: $_loss_list")
    end

    _metric_list = [:gaussian_mle, :logistic_mle, :student_mle, :pearson]
    if isnothing(args[:metric])
        metric = loss
    else
        metric = Symbol(args[:metric])
    end
    if metric ∉ _metric_list
        error("Invalid metric. Must be one of: $_metric_list")
    end

    tree_type = Symbol(args[:tree_type])
    device = Symbol(args[:device])
    check_args(args)

    model = EvoTreeMLE(
        loss,
        metric,
        args[:nrounds],
        args[:bagging_size],
        args[:early_stopping_rounds],
        args[:early_stopping_tolerance],
        args[:L2],
        args[:lambda],
        args[:gamma],
        args[:eta],
        args[:max_depth],
        args[:min_weight],
        args[:rowsample],
        args[:colsample],
        args[:nbins],
        args[:monotone_constraints],
        Float64(args[:ctrl_lambda]),
        Bool(args[:ctrl_within_group]),
        Bool(args[:scale_target]),
        tree_type,
        args[:seed],
        device,
        args[:nu]
    )

    return model
end

mutable struct EvoTreeGaussian <: MMI.Probabilistic
    loss::Symbol
    metric::Symbol
    nrounds::Int
    bagging_size::Int
    early_stopping_rounds::Int
    early_stopping_tolerance::Float64
    L2::Float64
    lambda::Float64
    gamma::Float64
    eta::Float64
    max_depth::Int
    min_weight::Float64
    rowsample::Float64
    colsample::Float64
    nbins::Int
    monotone_constraints::Dict{Int,Int}
    scale_target::Bool
    tree_type::Symbol
    seed::Int
    device::Symbol
end
function EvoTreeGaussian(; kwargs...)

    # defaults arguments
    args = Dict{Symbol,Any}(
        :nrounds => 100,
        :bagging_size => 1,
        :early_stopping_rounds => typemax(Int),
        :early_stopping_tolerance => 0.0,
        :L2 => 1.0,
        :lambda => 0.0,
        :gamma => 0.0,
        :eta => 0.1,
        :max_depth => 6,
        :min_weight => 8.0,
        :rowsample => 1.0,
        :colsample => 1.0,
        :nbins => 64,
        :monotone_constraints => Dict{Int,Int}(),
        :scale_target => true,
        :tree_type => :binary,
        :seed => 123,
        :device => :cpu
    )

    args_ignored = setdiff(keys(kwargs), keys(args))
    length(args_ignored) > 0 &&
        @info "The following kwargs are not supported and will be ignored: $(args_ignored)."

    args_override = intersect(keys(args), keys(kwargs))
    for arg in args_override
        args[arg] = kwargs[arg]
    end

    loss = :gaussian_mle
    metric = :gaussian_mle

    tree_type = Symbol(args[:tree_type])
    device = Symbol(args[:device])
    check_args(args)

    model = EvoTreeGaussian(
        loss,
        metric,
        args[:nrounds],
        args[:bagging_size],
        args[:early_stopping_rounds],
        args[:early_stopping_tolerance],
        args[:L2],
        args[:lambda],
        args[:gamma],
        args[:eta],
        args[:max_depth],
        args[:min_weight],
        args[:rowsample],
        args[:colsample],
        args[:nbins],
        args[:monotone_constraints],
        Bool(args[:scale_target]),
        tree_type,
        args[:seed],
        device
    )

    return model
end

const EvoTypes = Union{
    EvoTreeRegressor,
    EvoTreeCount,
    EvoTreeClassifier,
    EvoTreeGaussian,
    EvoTreeMLE,
}

"""
    check_parameter(::Type{<:T}, value, min_value::Real, max_value::Real, label::Symbol) where {T<:Number}

Check model parameter if it's valid
"""
function check_parameter(::Type{<:T}, value, min_value::Real, max_value::Real, label::Symbol) where {T<:Number}
    min_value = max(typemin(T), min_value)
    max_value = min(typemax(T), max_value)
    try
        convert(T, value)
        @assert min_value <= value <= max_value
    catch
        error("Invalid value for parameter `$(string(label))`: $value. `$(string(label))` must be of type $T with value between $min_value and $max_value.")
    end
end

function check_alphas(alphas)
    try
        alphas_f = Float64.(alphas)
        @assert !isempty(alphas_f)
        @assert issorted(alphas_f)
        amin, amax = extrema(alphas_f)
        @assert 0.0 < amin && amax < 1.0
        @assert length(unique(alphas_f)) == length(alphas_f)
    catch
        error("Invalid value for parameter `alphas`: $alphas. `alphas` must be a non-empty, strictly increasing vector with values in (0, 1).")
    end
end

"""
    check_args(args::Dict{Symbol,Any})

Check model arguments if they are valid
"""
function check_args(args::Dict{Symbol,Any})

    # Check integer parameters
    check_parameter(Int, args[:nrounds], 0, typemax(Int), :nrounds)
    check_parameter(Int, args[:max_depth], 1, typemax(Int), :max_depth)
    check_parameter(Int, args[:nbins], 2, 255, :nbins)
    check_parameter(Int, args[:bagging_size], 1, typemax(Int), :bagging_size)
    check_parameter(Int, args[:early_stopping_rounds], 0, typemax(Int), :early_stopping_rounds)
    haskey(args, :ndcg_k) && check_parameter(Int, args[:ndcg_k], 1, typemax(Int), :ndcg_k)

    # check positive float parameters
    check_parameter(Float64, args[:L2], zero(Float64), typemax(Float64), :L2)
    check_parameter(Float64, args[:lambda], zero(Float64), typemax(Float64), :lambda)
    check_parameter(Float64, args[:gamma], zero(Float64), typemax(Float64), :gamma)
    check_parameter(Float64, args[:min_weight], zero(Float64), typemax(Float64), :min_weight)
    check_parameter(Float64, args[:early_stopping_tolerance], zero(Float64), typemax(Float64), :early_stopping_tolerance)
    haskey(args, :ctrl_lambda) && check_parameter(Float64, args[:ctrl_lambda], zero(Float64), floatmax(Float64), :ctrl_lambda)
    haskey(args, :nu) && check_parameter(Float64, args[:nu], eps(Float64), typemax(Float64), :nu)
    if haskey(args, :ctrl_within_group) && !(args[:ctrl_within_group] isa Bool)
        error("Invalid value for parameter `ctrl_within_group`: $(args[:ctrl_within_group]). `ctrl_within_group` must be a Bool.")
    end
    if haskey(args, :scale_target) && !(args[:scale_target] isa Bool)
        error("Invalid value for parameter `scale_target`: $(args[:scale_target]). `scale_target` must be a Bool.")
    end

    # check bounded parameters
    check_parameter(Float64, args[:rowsample], eps(Float64), one(Float64), :rowsample)
    check_parameter(Float64, args[:colsample], eps(Float64), one(Float64), :colsample)
    check_parameter(Float64, args[:eta], zero(Float64), typemax(Float64), :eta)
    haskey(args, :alpha) && check_parameter(Float64, args[:alpha], zero(Float64), one(Float64), :alpha)
    if haskey(args, :rho)
        rho = args[:rho]
        rho isa Real && 1 < rho < 2 ||
            error("Invalid value for parameter `rho`: $rho. `rho` must be strictly between 1 and 2.")
    end
    if get(args, :loss, nothing) == :multiquantile
        haskey(args, :alphas) || error("Missing parameter `alphas` for loss :multiquantile.")
        check_alphas(args[:alphas])
    end
    try
        tree_type = string(args[:tree_type])
        @assert tree_type ∈ ["binary", "oblivious"]
    catch
        error("Invalid input for `tree_type` parameter: `$(args[:tree_type])`. Must be of one of `binary` or `oblivious`")
    end

end

"""
    check_args(model::EvoTypes)

Check model arguments if they are valid (eg, after mutation when tuning hyperparams)
Note: does not check consistency of model type and loss selected
"""
function check_args(model::EvoTypes)

    # Check integer parameters
    check_parameter(Int, model.max_depth, 1, typemax(Int), :max_depth)
    check_parameter(Int, model.nrounds, 0, typemax(Int), :nrounds)
    check_parameter(Int, model.nbins, 2, 255, :nbins)
    check_parameter(Int, model.bagging_size, 1, typemax(Int), :bagging_size)
    check_parameter(Int, model.early_stopping_rounds, 0, typemax(Int), :early_stopping_rounds)
    hasproperty(model, :ndcg_k) && check_parameter(Int, model.ndcg_k, 1, typemax(Int), :ndcg_k)

    # check positive float parameters
    check_parameter(Float64, model.L2, zero(Float64), typemax(Float64), :L2)
    check_parameter(Float64, model.lambda, zero(Float64), typemax(Float64), :lambda)
    check_parameter(Float64, model.gamma, zero(Float64), typemax(Float64), :gamma)
    check_parameter(Float64, model.min_weight, zero(Float64), typemax(Float64), :min_weight)
    check_parameter(Float64, model.early_stopping_tolerance, zero(Float64), typemax(Float64), :early_stopping_tolerance)
    hasproperty(model, :ctrl_lambda) && check_parameter(Float64, model.ctrl_lambda, zero(Float64), floatmax(Float64), :ctrl_lambda)
    hasproperty(model, :nu) && check_parameter(Float64, model.nu, eps(Float64), typemax(Float64), :nu)

    # check bounded parameters
    check_parameter(Float64, model.rowsample, eps(Float64), one(Float64), :rowsample)
    check_parameter(Float64, model.colsample, eps(Float64), one(Float64), :colsample)
    check_parameter(Float64, model.eta, zero(Float64), typemax(Float64), :eta)
    hasproperty(model, :alpha) && check_parameter(Float64, model.alpha, zero(Float64), one(Float64), :alpha)
    if hasproperty(model, :rho)
        1 < model.rho < 2 ||
            error("Invalid value for parameter `rho`: $(model.rho). `rho` must be strictly between 1 and 2.")
    end
    if hasproperty(model, :loss) && model.loss == :multiquantile
        hasproperty(model, :alphas) || error("Missing parameter `alphas` for loss :multiquantile.")
        check_alphas(model.alphas)
    end
    try
        tree_type = string(model.tree_type)
        @assert tree_type ∈ ["binary", "oblivious"]
    catch
        error("Invalid input for `tree_type` parameter: `$(model.tree_type)`. Must be of one of `binary` or `oblivious`")
    end
    return nothing
end
