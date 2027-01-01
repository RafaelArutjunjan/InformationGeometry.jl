module InformationGeometryPEtabExt


using InformationGeometry, PEtab, DataFrames, SciMLBase, ModelingToolkitBase, ForwardDiff, RecipesBase

InformationGeometry.MLE(P::PEtabODEProblem) = PEtab.get_x(P)
InformationGeometry.HyperCube(P::PEtabODEProblem) = HyperCube(P.lower_bounds, P.upper_bounds)
InformationGeometry.MLE(R::PEtabOptimisationResult) = R.xmin

InformationGeometry.pdim(M::PEtabModel) = length(ModelingToolkitBase.parameters(M.sys_mutated))
InformationGeometry.pdim(P::PEtabODEProblem) = InformationGeometry.pdim(P.model_info.model)


import InformationGeometry: AbstractPEtabBasedConditionGrid, StringOrSymb, ConditionIndex
import InformationGeometry: DataModel, DataSet, CompositeDataSet, ModelMap, ConditionGrid, Negate, Negate!!, NegateBoth, ydim, MergedMethods, Identity2Splitter
# Stubs of the main package, accessible for debugging
import InformationGeometry: GetNllh, GetNllhGrads, GetNllhHesses, GetFixedDataUncertainty, GetConditionData, GetDataSets, GetModelFunction, GetPredictionsJacobian
import InformationGeometry: SplitParamsIntoCategories, NicifyPEtabNames, GetDynamicParamInds, GetErrorParamInds, GetNondynamicParamInds, GetObservableParamInds
import PEtab: PEtabODEProblemInfo, ModelInfo

## Wrap DataModel or ConditionGrid together with its contituent PEtabODEProblem for later reference or modification
struct PEtabConditionGrid{DMtype<:AbstractDataModel} <: AbstractPEtabBasedConditionGrid
    DM::DMtype
    P::PEtabODEProblem
    PEtabConditionGrid(P::PEtabModel; kwargs...) = PEtabConditionGrid(PEtabODEProblem(P); kwargs...) 
    PEtabConditionGrid(P::PEtabODEProblem; kwargs...) = ConditionGrid(P; kwargs...)
    PEtabConditionGrid(DM::AbstractDataModel, P::PEtabODEProblem) = new{typeof(DM)}(DM, P)
end
const PEtabDataModel = PEtabConditionGrid


function (::Type{T})(PCG::PEtabConditionGrid; kwargs...) where T<:Number
    PEtabConditionGrid(T(PCG.DM), PCG.P)
end


for F in [:pdim, :getindex, :ysigma, :ysigmaProper, :yInvCov, :yInvCovProper,
        :ReconstructDataMatrices, :ReconstructYdataSigmaMatrix]
    @eval InformationGeometry.$F(P::AbstractPEtabBasedConditionGrid, args...; kwargs...) = InformationGeometry.$F(P.DM, args...; kwargs...)
end
# Avoid ambiguities with methods for AbstractDataModel which take parameters as second arg
for F in [:ysigma, :ysigmaProper, :yInvCov, :yInvCovProper, :ReconstructYdataSigmaMatrix]
    @eval InformationGeometry.$F(P::AbstractPEtabBasedConditionGrid, mle::AbstractVector{<:Number}, args...; kwargs...) = InformationGeometry.$F(P.DM, mle, args...; kwargs...)
end
# Only single arg
for F in [:MLE, :LogLikeMLE, :pdim, :name, :LogPrior, :HasPrior, :Domain, :InDomain, :loglikelihood, :Score, :FisherMetric, :AutoMetric, :CostHessian,
        :Data, :Conditions, :ConditionNames, :Trafos, :DataspaceDim, :Predictor, :dPredictor, :pnames, :Pnames,
        :xdata, :ydata, :dims, :Npoints, :xdim, :ydim, :_FullNames,
        :logdetInvCov, :WoundX, :WoundY, :WoundYmasked, :WoundInvCov, :HasEstimatedUncertainties,
        :xnames, :ynames, :Xnames, :Ynames, :xdist, :ydist, :dist, :HasXerror, :HasMissingValues,
        :ReconstructDataMatrices, :SplitErrorParams, :SkipXs, :GetOnlyModelParams, :GetDomain, :GetInDomain,
        :length, :size, :firstindex, :lastindex, :keys, :values, :getindex]
    @eval InformationGeometry.$F(P::AbstractPEtabBasedConditionGrid; kwargs...) = InformationGeometry.$F(P.DM; kwargs...)
end

# Translate any of the names understood by GetConditionIndex to the one in ConditionNames(PCG)
function ResolveConditionName(PCG::PEtabConditionGrid, S::StringOrSymb)
    Names = InformationGeometry.ConditionNames(PCG)
    Symbol(S) ∈ Names && return Symbol(S)
    Name = GetConditionName(PCG.P, S) # throws if S is unknown or ambiguous
    # For a single condition, the DataModel carries the name of the PEtab model instead
    PCG.DM isa DataModel ? only(Names) : Name
end
InformationGeometry.ConditionIndex(PCG::PEtabConditionGrid, S::StringOrSymb) = invoke(ConditionIndex, Tuple{InformationGeometry.AbstractConditionGrid, StringOrSymb}, PCG, ResolveConditionName(PCG, S))
Base.getindex(PCG::PEtabConditionGrid, S::StringOrSymb) = InformationGeometry.Conditions(PCG)[ConditionIndex(PCG, S)]

InformationGeometry.DOF(DM::PEtabConditionGrid, MLE::AbstractVector{<:Number}=MLE(DM)) = length(MLE) - length(DM.P.model_info.xindices.ids[:noise])

InformationGeometry.GetConstraintFunc(CG::AbstractPEtabBasedConditionGrid, startp::AbstractVector{<:Number}=Float64[]; kwargs...) = (nothing, nothing, nothing)

# Pass remake to DataModel / ConditionGrid part
SciMLBase.remake(PDM::PEtabConditionGrid; P::PEtabODEProblem=PDM.P, kwargs...) = PEtabConditionGrid(remake(PDM.DM; kwargs...), P)

Base.summary(P::PEtabConditionGrid) = Base.summary(P.DM)
# Multi-line display when used on its own in REPL
Base.show(io::IO, m::MIME"text/plain", P::PEtabConditionGrid) = Base.show(io, m, P.DM)
# Single line display
Base.show(io::IO, P::PEtabConditionGrid) = Base.show(io, P.DM)


# Accept the same condition name aliases as elsewhere (cf. GetConditionIndex) for ConditionNames kwarg
for F in [:plot, :plot!]
    @eval function RecipesBase.$F(CG::AbstractPEtabBasedConditionGrid, mle::AbstractVector{<:Number}=MLE(CG), args...; dof::Int=InformationGeometry.DOF(CG), ConditionNames=nothing, kwargs...)
        isnothing(ConditionNames) && return RecipesBase.$F(CG.DM, mle, args...; dof, kwargs...)
        inds = [ConditionIndex(CG, S) for S in (ConditionNames isa StringOrSymb ? [ConditionNames] : ConditionNames)]
        CG.DM isa DataModel && return RecipesBase.$F(CG.DM, mle, args...; dof, kwargs...)
        RecipesBase.$F(CG.DM, mle, args...; dof, ConditionNames=InformationGeometry.ConditionNames(CG)[inds], kwargs...)
    end
end


#### Conditions
## PEtab identifies each simulation by conditionids[:experiment], i.e. the concatenation pre_equilibration_id * simulation_id (or
## just simulation_id without pre-equilibration). PEtab v2 problems are internally rewritten to v1 tables, where the simulation_id
## becomes "<experimentId>_<conditionId>" (or "<experimentId>" without conditionId, or "__c0__" without experiments table).
## All names are derived from the PEtabODEProblem rather than its tables, since `remake` can restrict the simulated conditions.

GetConditionIds(P::PEtabODEProblem) = P.model_info.simulation_info.conditionids

"""
    GetUniqueConditions(P::PEtabODEProblem) -> Vector{Symbol}
Names of all conditions, in the order used by PEtab. These are the `simulationConditionId`s, except where the same id is simulated
from different pre-equilibrations, in which case the unique concatenation `preequilibrationConditionId * simulationConditionId` is used.
"""
function GetUniqueConditions(P::PEtabODEProblem)
    ids = GetConditionIds(P)
    [count(isequal(sim), ids[:simulation]) == 1 ? sim : exper for (sim, exper) in zip(ids[:simulation], ids[:experiment])]
end

# Original experimentId and conditionId (at the initial time) of PEtab v2 tables for each condition, both empty for PEtab v1
function GetPEtabV2Ids(P::PEtabODEProblem)
    experiments = get(P.model_info.model.petab_tables, :experiments, DataFrame())
    isempty(experiments) && return Symbol[], Symbol[]
    OriginalIds = Dict{Symbol,NTuple{2,Symbol}}()
    for df in groupby(experiments, :experimentId)
        # Only pre-equilibration if there are no finite times
        t0 = minimum(filter(isfinite, df.time); init=Inf);    t0 == Inf && (t0 = -Inf)
        exper = string(first(df.experimentId));    conds = string.(skipmissing(df.conditionId[df.time .== t0]))
        OriginalIds[Symbol(join([exper; conds], "_"))] = (Symbol(exper), Symbol(join(conds, "_")))
    end
    Ids = [get(OriginalIds, sim, (sim, sim)) for sim in GetConditionIds(P)[:simulation]]
    first.(Ids), last.(Ids)
end

"""
    GetConditionIndex(P::PEtabODEProblem, S::Union{Symbol,AbstractString}) -> Int
Finds a condition from any of its names, in order of precedence:
- name as returned by `GetUniqueConditions`,
- PEtab-internal id, i.e. `preequilibrationConditionId * simulationConditionId`,
- `simulationConditionId`,
- `experimentId` (PEtab v2),
- `conditionId` which applies at the initial time of the experiment (PEtab v2).
Throws an error if no condition matches or if the name is ambiguous.
"""
function GetConditionIndex(P::PEtabODEProblem, S::StringOrSymb)
    ids = GetConditionIds(P);    Names = GetUniqueConditions(P)
    for Candidates in (Names, ids[:experiment], ids[:simulation], GetPEtabV2Ids(P)...)
        inds = findall(isequal(Symbol(S)), Candidates)
        length(inds) == 1 && return only(inds)
        length(inds) > 1 && throw(ArgumentError("Condition name $S is ambiguous, use one of $(Names[inds]) instead."))
    end
    throw(ArgumentError("Condition $S not found. Available conditions: $Names" * (isempty(GetPEtabV2Ids(P)[1]) ? "." : " with experimentIds $(GetPEtabV2Ids(P)[1]).")))
end
GetConditionName(P::PEtabODEProblem, S::StringOrSymb) = GetUniqueConditions(P)[GetConditionIndex(P, S)]
# Id which is matched against by PEtab internals
GetInternalConditionId(P::PEtabODEProblem, S::StringOrSymb) = GetConditionIds(P)[:experiment][GetConditionIndex(P, S)]

# Row indices of the measurements table belonging to given condition
GetMeasurementInds(P::PEtabODEProblem, C::StringOrSymb) = P.model_info.simulation_info.imeasurements[GetInternalConditionId(P, C)]
GetObservablesInCondition(P::PEtabODEProblem, C::StringOrSymb) = unique(P.model_info.petab_measurements.observable_id[GetMeasurementInds(P, C)])
GetObservablesInConditionDict(P::PEtabODEProblem) = Dict(C => GetObservablesInCondition(P, C) for C in GetUniqueConditions(P))


#### Objective functions of individual conditions

# Copy of struct with some fields exchanged
WithFields(X::T; kwargs...) where T = T((get(kwargs, F, getfield(X, F)) for F in fieldnames(T))...)

"""
    RestrictToConditions(P::PEtabODEProblem, Conds) -> ModelInfo
`ModelInfo` which only simulates the given conditions, with separate storage for the ODE solutions so that those of `P` are not overwritten.
All PEtab functions operating on this `ModelInfo` are thereby restricted to `Conds`, including the required pre-equilibrations.
"""
function RestrictToConditions(P::PEtabODEProblem, Conds::AbstractVector{<:StringOrSymb})
    sim = P.model_info.simulation_info;    inds = sort!([GetConditionIndex(P, C) for C in Conds])
    conditionids = Dict(key => ids[inds] for (key, ids) in sim.conditionids)
    WithFields(P.model_info; simulation_info=WithFields(sim; conditionids, has_pre_equilibration=any(!=(:None), conditionids[:pre_equilibration]),
        odesols=empty(sim.odesols), odesols_derivatives=empty(sim.odesols_derivatives), odesols_preeq=empty(sim.odesols_preeq), could_solve=[true],
        tsaves=copy(sim.tsaves), tmaxs=copy(sim.tmaxs)))
end

# Sensitivities from previous gradient evaluation can belong to other conditions
IndependentProbInfo(P::PEtabODEProblem) = P.probinfo.reuse_sensitivities ? WithFields(P.probinfo; reuse_sensitivities=false) : P.probinfo

# PEtab only implements the prior for `Vector`, but e.g. lifted models evaluate it on a view of their parameters.
# The gradient and Hessian of the prior also call this method.
PEtab.prior(x::SubArray{<:Real}, xnames::Vector{Symbol}, priors::PEtab.Priors, xindices::PEtab.ParameterIndices) = PEtab.prior(collect(x), xnames, priors, xindices)

GetPriors(P::PEtabODEProblem, prior::Bool) = prior ? PEtab._get_prior(P.model_info) : ntuple(i->Returns(false), 3)

## Methods for the negative log-likelihood and its (in-place, out-of-place) derivatives given only the conditions `cids`
GetNllh(P::PEtabODEProblem; cids::AbstractVector{<:StringOrSymb}=GetUniqueConditions(P), prior::Bool=true) =
    PEtab._get_nllh(IndependentProbInfo(P), RestrictToConditions(P, cids), GetPriors(P, prior)[1], false)
GetNllhGrads(P::PEtabODEProblem; cids::AbstractVector{<:StringOrSymb}=GetUniqueConditions(P), prior::Bool=true) =
    PEtab._get_grad(Val(P.probinfo.gradient_method), IndependentProbInfo(P), RestrictToConditions(P, cids), GetPriors(P, prior)[2])
function GetNllhHesses(P::PEtabODEProblem; cids::AbstractVector{<:StringOrSymb}=GetUniqueConditions(P), prior::Bool=true, FIM::Bool=false)
    probinfo, model_info = IndependentProbInfo(P), RestrictToConditions(P, cids)
    hess!, hess = PEtab._get_hess(probinfo, model_info, GetPriors(P, prior)[3]; FIM)
    (FIM ? probinfo.FIM_method : probinfo.hessian_method) === :ForwardDiff || return hess!, hess
    # Here, PEtab only computes the Hessian if the previously stored solution was successful, so ensure that it belongs to the current parameters
    nllh = PEtab._get_nllh(probinfo, model_info, Returns(false), false)
    (H, x; kwargs...) -> (nllh(x);  hess!(H, x; kwargs...)), (x; kwargs...) -> (nllh(x);  hess(x; kwargs...))
end



#### Predictions of individual conditions

"""
    SameStructContents(A::T, B::T; verbose::Bool=false) where T
Compare all fields of an arbitrary struct individually.
"""
function SameStructContents(A::T, B::T; verbose::Bool=false) where T
    for Name in fieldnames(T)
        if !isequal(getproperty(A, Name), getproperty(B, Name))
            verbose && println("Test failed due to $Name: $(getproperty(A, Name)) != $(getproperty(B, Name))")
            return false
        end
    end;    true
end

## Prediction of all observables (or their uncertainties if Error=true) for a single condition.
## Deliberately not specialized on PEtabODEProblemInfo to avoid recompilation for each problem.
struct ConditionPredictor <: Function
    name::Symbol
    id::Symbol # PEtab-internal id
    model_info::ModelInfo # restricted to condition
    probinfo::PEtabODEProblemInfo
    observables::Vector{Symbol}
    maps::Vector{PEtab.ObservableNoiseMap} # observable / noise parameters, taken from first measurement of each observable
    tmax::Float64 # last measurement
    Error::Bool
end
function ConditionPredictor(P::PEtabODEProblem, C::StringOrSymb; Error::Bool=false, verbose::Bool=true)
    @unpack petab_measurements, simulation_info, xindices = P.model_info
    name = GetConditionName(P, C);    id = GetInternalConditionId(P, C);    observables = GetObservablesInCondition(P, C)
    AllMaps = Error ? xindices.xnoise_maps : xindices.xobservable_maps
    MapsPerObservable = [AllMaps[filter(i -> petab_measurements.observable_id[i] === obs, GetMeasurementInds(P, C))] for obs in observables]
    if verbose && !all(maps -> all(M -> SameStructContents(M, maps[1]), maps), MapsPerObservable)
        @warn "$(Error ? "Noise" : "Observable") parameters in condition $name differ between measurements of the same observable, using those of the first measurement for predictions."
    end
    ConditionPredictor(name, id, RestrictToConditions(P, [C]), P.probinfo, observables, first.(MapsPerObservable), simulation_info.tmaxs[id], Error)
end

# Solve condition with output at times `ts`, using the same solver options and handling of events and pre-equilibration as the likelihood.
# Returns `nothing` if unsuccessful, otherwise the solution and the index in `sol.t` for each of the `ts`.
function SolveCondition(C::ConditionPredictor, ts::AbstractVector{Float64}, xdynamic::AbstractVector{T}, x_ml_models) where T<:Number
    sim = C.model_info.simulation_info;    derivative = T <: ForwardDiff.Dual
    all(≥(sim.tstarts[C.id]), ts) || throw(ArgumentError("Condition $(C.name) starts at t=$(sim.tstarts[C.id]), cannot predict for earlier times."))
    sim.tsaves[C.id] = sort(unique(ts))
    # Only simulate to steady state if requested
    sim.tmaxs[C.id] = isfinite(C.tmax) ? max(C.tmax, maximum(ts)) : maximum(ts)
    xdynamic_ps = PEtab.transform_x(xdynamic, C.model_info.xindices, :xdynamic_mech, C.probinfo.cache)
    PEtab.solve_conditions!(C.model_info, xdynamic_ps, x_ml_models, C.probinfo; derivative) || return nothing
    sol = (derivative ? sim.odesols_derivatives : sim.odesols)[C.id]
    # If an event coincides with one of the `ts`, the state is saved before and after, where PEtab uses the latter
    sol, [isinf(t) ? lastindex(sol.t) : findlast(==(t), sol.t) for t in ts]
end

# Evaluate observable `observables[k]` (or its uncertainty if C.Error=true) at time `ts[k]` for all k, given the solution `sol.u[inds[k]]` at these times
function EvaluateFormulas(C::ConditionPredictor, sol, inds::AbstractVector{Int}, ts::AbstractVector{Float64}, observables::AbstractVector{Symbol}, maps::AbstractVector,
                            x_formula::AbstractVector, xnondynamic::AbstractVector, x_ml_models)
    @unpack model, xindices, petab_parameters = C.model_info
    cache = C.probinfo.cache
    PEtab._set_condition_id_ml_models!(model.ml_models, C.id)
    p = PEtab._get_tunables(sol.prob.p, xindices.get_ps_mtk_parameters)
    x_formula_ps = PEtab.transform_x(x_formula, xindices, C.Error ? :xnoise : :xobservable, cache)
    xnondynamic_ps = PEtab.transform_x(xnondynamic, xindices, :xnondynamic_mech, cache)
    Formula = C.Error ? PEtab._sd : PEtab._h
    T = promote_type(eltype(sol.u[1]), eltype(p), eltype(x_formula_ps), eltype(xnondynamic_ps))
    T[Formula(sol.u[inds[k]], ts[k], p, x_formula_ps, xnondynamic_ps, x_ml_models, cache.x_ml_models_constant, model, maps[k], observables[k], petab_parameters.nominal_value) for k in eachindex(ts)]
end
# All observables for each of the `ts`
function EvaluateFormulas(C::ConditionPredictor, (sol, inds)::Tuple, ts::AbstractVector{Float64}, args...)
    N, M = length(C.observables), length(ts)
    EvaluateFormulas(C, sol, repeat(inds; inner=N), repeat(ts; inner=N), repeat(C.observables, M), repeat(C.maps, M), args...)
end

(C::ConditionPredictor)(t::Number, θ::AbstractVector{<:Number}) = C([t], θ)
function (C::ConditionPredictor)(ts::AbstractVector{<:Number}, θ::AbstractVector{T}) where T<:Number
    times = convert(Vector{Float64}, ts)
    xdynamic, xobservable, xnoise, xnondynamic, x_ml_models = PEtab.split_x(collect(θ), C.model_info.xindices, C.probinfo.cache)
    Solution = SolveCondition(C, times, xdynamic, x_ml_models)
    if isnothing(Solution)
        @warn "Failed to solve ODE for condition $(C.name), returning NaN." maxlog=1
        return fill(convert(float(T), NaN), length(times) * length(C.observables))
    end
    EvaluateFormulas(C, Solution, times, C.Error ? xnoise : xobservable, xnondynamic, x_ml_models)
end

"""
    GetModelFunction(P::PEtabODEProblem; cid, Error::Bool=false)
Prediction `(ts, θ) -> y` for condition `cid`, or the associated standard deviations if `Error=true`.
"""
GetModelFunction(P::PEtabODEProblem; cid::StringOrSymb=GetUniqueConditions(P)[1], Error::Bool=false, verbose::Bool=true) = ConditionPredictor(P, cid; Error, verbose)


"""
    GetPredictionsJacobian(P::PEtabODEProblem; cid)
Jacobian `(ts, θ) -> ∂y/∂θ` of the prediction for condition `cid`. Only the dynamic parameters are propagated through the ODE solver, since
the remaining parameters just enter the observables. Returns `nothing` if dual numbers are not supported by the problem.
"""
function GetPredictionsJacobian(P::PEtabODEProblem; cid::StringOrSymb=GetUniqueConditions(P)[1], verbose::Bool=true)
    HasML = !isempty(P.model_info.xindices.ids[:ml])
    if HasML || !SciMLBase.isautodifferentiable(P.probinfo.solver_gradient.solver)
        verbose && @warn "GetPredictionsJacobian does not support $(HasML ? "ML (neural network) models" : "the configured non-dual gradient solver"), falling back to numerically differentiated dmodel for condition $cid."
        return nothing
    end
    C = ConditionPredictor(P, cid; verbose=false)
    @unpack xindices = C.model_info;    cache = C.probinfo.cache
    dyn, notsys = xindices.indices_est[:est_to_dynamic], xindices.indices_est[:est_to_not_system]

    PredictionsJacobian(t::Number, θ::AbstractVector{<:Number}) = PredictionsJacobian([t], θ)
    function PredictionsJacobian(ts::AbstractVector{<:Number}, θ::AbstractVector{<:Number})
        x = collect(float.(θ));    times = convert(Vector{Float64}, ts)
        length(x) == length(xindices.ids[:estimate]) || throw(DimensionMismatch("Expected $(length(xindices.ids[:estimate])) parameters for condition $(C.name), got $(length(x))."))
        J = zeros(eltype(x), length(times) * length(C.observables), length(x))
        xdynamic, xobservable, _, xnondynamic, x_ml_models = map(copy, PEtab.split_x(x, xindices, cache))
        Failed(T::Type) = (@warn "Failed to solve ODE for the prediction jacobian of condition $(C.name), zeroing out the corresponding block." maxlog=1;    zeros(T, size(J,1)))

        if !isempty(dyn)
            function DynamicPart(xdyn::AbstractVector{T}) where T
                Solution = SolveCondition(C, times, xdyn, x_ml_models)
                isnothing(Solution) ? Failed(T) : EvaluateFormulas(C, Solution, times, xobservable, xnondynamic, x_ml_models)
            end
            chunk = PEtab._get_chunksize(C.probinfo.chunksize, x[dyn])
            J[:, dyn] = ForwardDiff.jacobian(DynamicPart, x[dyn], ForwardDiff.JacobianConfig(DynamicPart, x[dyn], chunk))
        end
        if !isempty(notsys)
            Solution = SolveCondition(C, times, xdynamic, x_ml_models)
            function NotSystemPart(xns::AbstractVector{T}) where T
                isnothing(Solution) && return Failed(T)
                _, xobs, xnondyn, _ = PEtab.split_x_notsystem(xns, xindices, cache)
                EvaluateFormulas(C, Solution, times, xobs, xnondyn, x_ml_models)
            end
            J[:, notsys] = ForwardDiff.jacobian(NotSystemPart, x[notsys])
        end;    J
    end
end



#### Datasets of individual conditions

"""
    Long2WidePEtabMeasurements(P::PEtabODEProblem, C, Values=measurements; prefix="") -> DataFrame
Rearranges the entries of `Values` (one for each measurement of condition `C`) to a table with one column per observable, sorted by time.
The k-th replicates of all observables at the same time share a row and unavailable entries are `NaN`.
"""
function Long2WidePEtabMeasurements(P::PEtabODEProblem, C::StringOrSymb, Values::AbstractVector{<:Number}=P.model_info.petab_measurements.measurements[GetMeasurementInds(P, C)]; prefix::AbstractString="")
    @unpack time, observable_id = P.model_info.petab_measurements
    inds = GetMeasurementInds(P, C);    observables = GetObservablesInCondition(P, C)
    Replicates = Dict{Tuple{Float64,Symbol},Int}()
    Rows = map(inds) do i
        key = (time[i], observable_id[i])
        Replicates[key] = get(Replicates, key, 0) + 1
        (time[i], Replicates[key])
    end
    UniqueRows = sort(unique(Rows))
    Y = fill(NaN, length(UniqueRows), length(observables))
    for (row, i, val) in zip(Rows, inds, Values)
        Y[searchsortedfirst(UniqueRows, row), findfirst(isequal(observable_id[i]), observables)] = val
    end
    insertcols!(DataFrame(Y, Symbol.(prefix, observables)), 1, :time => first.(UniqueRows))
end
Long2WidePEtabMeasurements(P::PEtabODEProblem) = Dict(C => Long2WidePEtabMeasurements(P, C) for C in GetUniqueConditions(P))


# Parsed noise formula of each observable in condition
function GetNoiseFormulas(P::PEtabODEProblem, C::StringOrSymb)
    @unpack observableId, noiseFormula = P.model_info.model.petab_tables[:observables]
    Formulas = Dict(Symbol.(observableId) .=> noiseFormula)
    Dict(obs => (Formulas[obs] isa AbstractString ? Meta.parse(Formulas[obs]) : Formulas[obs]) for obs in GetObservablesInCondition(P, C))
end

# Whether a noise formula only consists of numbers and noise parameters from the measurements table which are not estimated
IsConstantFormula(x, obs::Symbol, M::PEtab.ObservableNoiseMap) = x isa Number
IsConstantFormula(x::Symbol, obs::Symbol, M::PEtab.ObservableNoiseMap) = any(j -> !M.estimate[j] && x === Symbol(:noiseParameter, j, :_, obs), eachindex(M.estimate))
IsConstantFormula(x::Expr, obs::Symbol, M::PEtab.ObservableNoiseMap) = x.head === :call && all(a -> IsConstantFormula(a, obs, M), x.args[2:end])

# Whether the uncertainties are not just given by constants
function HasErrorModel(P::PEtabODEProblem, C::StringOrSymb)
    @unpack xindices, petab_measurements = P.model_info;    Formulas = GetNoiseFormulas(P, C)
    !all(i -> (obs = petab_measurements.observable_id[i];  IsConstantFormula(Formulas[obs], obs, xindices.xnoise_maps[i])), GetMeasurementInds(P, C))
end

# Estimated parameters which constitute the noise formula of an observable, either directly or via the noiseParameters column of the measurements table
function GetErrorParametersInCondition(P::PEtabODEProblem, C::StringOrSymb)
    @unpack ids, xnoise_maps = P.model_info.xindices
    Direct = filter(x -> x isa Symbol && x ∈ ids[:estimate], collect(values(GetNoiseFormulas(P, C))))
    Mapped = [ids[:noise][j] for i in GetMeasurementInds(P, C) for j in xnoise_maps[i].xindices[xnoise_maps[i].estimate]]
    unique(Symbol[Direct; Mapped])
end

"""
    GetFixedDataUncertainty(P::PEtabODEProblem, C, θ=MLE(P)) -> Vector{Float64}
Standard deviations at parameters `θ` for each measurement in condition `C`, using the individual noise parameters of each measurement.
"""
function GetFixedDataUncertainty(P::PEtabODEProblem, C::StringOrSymb, θ::AbstractVector{<:Number}=MLE(P))
    inds = GetMeasurementInds(P, C);    maps = P.model_info.xindices.xnoise_maps[inds]
    @unpack time, observable_id = P.model_info.petab_measurements
    # Only skip evaluating the noise formula if it is just the noise parameter itself. Otherwise, PEtab._sd is used for consistency with the likelihood,
    # since older versions of PEtab ignore the noise formula if its only noise parameter is not estimated
    Formulas = GetNoiseFormulas(P, C)
    all(((M, obs),) -> M.single_constant && Formulas[obs] === Symbol(:noiseParameter1_, obs), zip(maps, observable_id[inds])) && return [M.constant_values[1] for M in maps]
    Predictor = ConditionPredictor(P, C; Error=true, verbose=false)
    xdynamic, _, xnoise, xnondynamic, x_ml_models = PEtab.split_x(collect(θ), P.model_info.xindices, P.probinfo.cache)
    Solution = SolveCondition(Predictor, time[inds], xdynamic, x_ml_models)
    isnothing(Solution) && error("Could not solve PEtab condition $C to evaluate measurement uncertainties.")
    EvaluateFormulas(Predictor, Solution..., time[inds], observable_id[inds], maps, xnoise, xnondynamic, x_ml_models)
end

"""
    GetConditionData(P::PEtabODEProblem, C; FixedError::Bool=true, Mle=MLE(P), BesselCorrection::Bool=false)
Dataset for condition `C`. If `FixedError=true`, the uncertainties are fixed to their values at `Mle`, otherwise the error model is used.
"""
function GetConditionData(P::PEtabODEProblem, C::StringOrSymb=GetUniqueConditions(P)[1]; FixedError::Bool=true, Mle::AbstractVector{<:Number}=MLE(P), BesselCorrection::Bool=false)
    @nospecialize P # Avoid specialization on solver types
    name = GetConditionName(P, C)
    df = Long2WidePEtabMeasurements(P, name);    Xdf, Ydf = df[!, [:time]], df[!, Not(:time)]
    kwargs = (; xnames=names(Xdf), ynames=names(Ydf), name)
    if FixedError || !HasErrorModel(P, name)
        Sdf = Long2WidePEtabMeasurements(P, name, GetFixedDataUncertainty(P, name, Mle); prefix="sd_")[!, Not(:time)]
        return (any(isnan, Matrix(Ydf)) ? CompositeDataSet : DataSet)(Xdf, Ydf, Sdf; kwargs...)
    end
    σErrorModel = GetModelFunction(P; cid=name, Error=true)
    # is σ^(-1), must be a number for a single observable
    yinverrormod = length(kwargs.ynames) == 1 ? ((x, y, p) -> inv(only(σErrorModel(x, p)))) : ((x, y, p) -> inv.(σErrorModel(x, p)))
    ## xindices.ids[:noise] is unreliable since it only contains noise parameters from the measurements table
    DataSetUncertain(Xdf, Ydf, yinverrormod, Identity2Splitter, Mle; BesselCorrection, nerrorparameters=length(GetErrorParametersInCondition(P, name)), kwargs...)
end

GetDataSets(P::PEtabODEProblem; UniqueConds::AbstractVector{<:StringOrSymb}=GetUniqueConditions(P), kwargs...) = [GetConditionData(P, C; kwargs...) for C in UniqueConds]

InformationGeometry.DataSet(P::PEtabODEProblem, C::StringOrSymb=GetUniqueConditions(P)[1]; kwargs...) = GetConditionData(P, C; kwargs...)
InformationGeometry.DataSet(M::PEtabModel, args...; kwargs...) = DataSet(PEtabODEProblem(M), args...; kwargs...)


SplitParamsIntoCategories(P::PEtabODEProblem, args...; kwargs...) = SplitParamsIntoCategories(P.model_info, args...; kwargs...)
SplitParamsIntoCategories(model_info::PEtab.ModelInfo, args...; kwargs...) = SplitParamsIntoCategories(model_info.xindices, args...; kwargs...)
function SplitParamsIntoCategories(xindices::PEtab.ParameterIndices)
    LogDict = xindices.xscale
    Merger(S::Symbol) = (X=LogDict[S];  X === :lin ? S : Symbol(string(X)*"_"*string(S)))
    (Merger.(xindices.ids[:dynamic]), Merger.(xindices.ids[:noise]), Merger.(xindices.ids[:nondynamic_mech]), Merger.(xindices.ids[:observable]))
end
GetDynamicParams(args...; kwargs...) = SplitParamsIntoCategories(args...; kwargs...)[1]
GetErrorParams(args...; kwargs...) = SplitParamsIntoCategories(args...; kwargs...)[2]
GetNondynamicParams(args...; kwargs...) = SplitParamsIntoCategories(args...; kwargs...)[3]
GetObservableParams(args...; kwargs...) = SplitParamsIntoCategories(args...; kwargs...)[4]

GetDynamicParamInds(X::PEtabODEProblem) = InformationGeometry.GetNamesSymb(get_x(X)) .∈ Ref(SplitParamsIntoCategories(X)[1])
GetErrorParamInds(X::PEtabODEProblem) = InformationGeometry.GetNamesSymb(get_x(X)) .∈ Ref(SplitParamsIntoCategories(X)[2])
GetNondynamicParamInds(X::PEtabODEProblem) = InformationGeometry.GetNamesSymb(get_x(X)) .∈ Ref(SplitParamsIntoCategories(X)[3])
GetObservableParamInds(X::PEtabODEProblem) = InformationGeometry.GetNamesSymb(get_x(X)) .∈ Ref(SplitParamsIntoCategories(X)[4])


#### Parameter names
# Still need to broadcast apply latexstring, apply EscapeStr before
NicifyPEtabNames(PNames::AbstractVector{Symbol}; kwargs...) = NicifyPEtabNames(string.(PNames); kwargs...)
NicifyPEtabNames(PNames::StringOrSymb; kwargs...) = NicifyPEtabNames([string(PNames)]; kwargs...)[1]
function NicifyPEtabNames(PNames::AbstractVector{<:AbstractString}; Textifier::AbstractString="text")
    # Don't look for underscore after log, may already be escaped
    IsLog10 = [startswith(x, "log10") for x in PNames]
    IsLog = [!startswith(x, "log10") && startswith(x, "log") for x in PNames]
    Clean = [IsLog10[i] || IsLog[i] ? PNames[i][findfirst('_',PNames[i])+1:end] : PNames[i] for i in eachindex(PNames)]
    length(Textifier) > 0 && (Clean = "\\"*Textifier*"{" .* Clean .* "}")
    [(IsLog[i] ? "\\log(" : "")* (IsLog10[i] ? "\\log_{10}(" : "") * Clean[i] *(IsLog10[i] || IsLog[i] ? ")" : "") for i in eachindex(PNames)]
end


# PEtab callbacks capture model-specific solver and generated-function types.
# Wrap with this struct to avoid specialization of constructors to speed up the conversion process to ConditionGrid / DataModel 
struct Despecialize <: Function
    f::Function
end
(f::Despecialize)(args...; kwargs...) = f.f(args...; kwargs...)
InformationGeometry.Negate(f::Despecialize) = Despecialize(Negate(f.f))
InformationGeometry.NegateBoth(f::Despecialize) = Despecialize(NegateBoth(f.f))


#### Conversion to DataModel / ConditionGrid

# Convert negative log-likelihood and its (in-place, out-of-place) derivatives to kwargs for DataModel / ConditionGrid
ObjectiveKwargs(nllh::Function, (grad!, grad), (FIM!, FIM), (hess!, hess)) = (; LogLikelihoodFn=Despecialize(Negate(nllh)), ScoreFn=Despecialize(MergedMethods(Negate(grad), Negate!!(grad!))),
    FisherInfoFn=Despecialize(MergedMethods(FIM, FIM!)), CostHessianFn=Despecialize(MergedMethods(hess, hess!)))

# M.name is only the name of the folder containing the yaml file (e.g. "v1"), therefore prefer the model name from the SBML file.
# Fall back to M.name if there is no symbolic system or if its name is a placeholder or was generated automatically
function GetPEtabModelName(M::PEtabModel)
    M.sys isa ModelingToolkitBase.AbstractSystem || return Symbol(M.name)
    S = string(nameof(M.sys))
    (isempty(S) || S == "SBML_model" || occursin('#', S)) ? Symbol(M.name) : Symbol(S)
end
GetPEtabModelName(P::PEtabODEProblem) = GetPEtabModelName(P.model_info.model)

InformationGeometry.ConditionGrid(M::PEtabModel; kwargs...) = ConditionGrid(PEtabODEProblem(M); kwargs...)
function InformationGeometry.ConditionGrid(P::PEtabODEProblem, Mle::AbstractVector=MLE(P); ADmode::Val=Val(:ForwardDiff), SkipOptim::Bool=true, FixedError::Bool=true, verbose::Bool=false, SortConditions::Bool=false, 
                    pnames::AbstractVector{<:StringOrSymb}=InformationGeometry.GetNamesSymb(P.xnominal_transformed), BesselCorrection::Bool=false, kwargs...)
    @nospecialize P
    SkipOptim && @info "Not optimizing given PEtabODEProblem automatically. To optimize, use SkipOptim=false in the ConditionGrid constructor."
    UniqueConds = GetUniqueConditions(P) # keep original order
    SortConditions && sort!(UniqueConds)
    # Since P is not specialized on, inferring through the dataset construction takes minutes instead of seconds
    DSs = Base.inferencebarrier(GetDataSets)(P; UniqueConds, FixedError, Mle, BesselCorrection)
    mle = convert(Vector, Mle);    Cube = HyperCube(P);    @assert mle ∈ Cube
    GridKwargs = (; name=GetPEtabModelName(P), SkipOptim, verbose, ObjectiveKwargs(P.nllh, (P.grad!, P.grad), (P.FIM!, P.FIM), (P.hess!, P.hess))..., kwargs...)

    ToModelMap(F::Function, DS::AbstractDataSet) = ModelMap(F, Cube, (1, ydim(DS), length(mle)); startp=mle, pnames, inplace=false, IsCustom=true)
    ## Use dedicated prediction jacobian for ADmode=Val(:ForwardDiff), otherwise (or if unsupported by the problem) generate dmodel from ADmode
    function ToDataModel(DS::AbstractDataSet, C::Symbol, LogPriorFn; kwargs...)
        Model = ToModelMap(GetModelFunction(P; cid=C), DS)
        Jac = ADmode === Val(:ForwardDiff) ? GetPredictionsJacobian(P; cid=C, verbose) : nothing
        if isnothing(Jac)
            DataModel(DS, Model, mle, LogPriorFn; ADmode=(ADmode === Val(:ForwardDiff) ? Val(:FiniteDifferences) : ADmode), kwargs...)
        else
            DataModel(DS, Model, ToModelMap(Jac, DS), mle, LogPriorFn; kwargs...)
        end
    end

    length(UniqueConds) == 1 && return PEtabConditionGrid(ToDataModel(DSs[1], UniqueConds[1], P.prior; GridKwargs...), P)

    # Prior only enters in ConditionGrid, not individual DataModels
    DMs = map(DSs, UniqueConds) do DS, C
        Sel = (; cids=[C], prior=false)
        ToDataModel(DS, C, nothing; name=C, SkipTests=true, SkipOptim=true, verbose, 
            ObjectiveKwargs(GetNllh(P; Sel...), GetNllhGrads(P; Sel...), GetNllhHesses(P; Sel..., FIM=true), GetNllhHesses(P; Sel...))...)
    end
    PEtabConditionGrid(ConditionGrid(DMs, fill(identity, length(DMs)), P.prior, mle; ADmode, Domain=Cube, pnames, GridKwargs...), P)
end

@deprecate InformationGeometry.DataModel(P::PEtabODEProblem, Mle::AbstractVector=MLE(P); kwargs...) ConditionGrid(P, Mle; kwargs...) false

end # module