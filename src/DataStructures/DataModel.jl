


"""
In addition to storing a `DataSet`, a `DataModel` also contains a function `model(x,θ)` and its derivative `dmodel(x,θ)` where `x` denotes the x-value of the data and `θ` is a vector of parameters on which the model depends.
Crucially, `dmodel` contains the derivatives of the model with respect to the parameters `θ`, not the x-values.
For example
```julia
DS = DataSet([1,2,3,4], [4,5,6.5,7.8], [0.5,0.45,0.6,0.8])
model(x::Number, θ::AbstractVector{<:Number}) = θ[1] * x + θ[2]
DM = DataModel(DS, model)
```
In cases where the output of the model has more than one component (i.e. `ydim > 1`), it is advisable to define the model function in such a way that it outputs static vectors using **StaticArrays.jl** for increased performance.
For `ydim = 1`, **InformationGeometry.jl** expects the model to output a number instead of a vector with one component. In contrast, the parameter configuration `θ` must always be supplied as a vector (even if it only has a single component).

An initial guess for the maximum likelihood parameters can optionally be passed to the `DataModel` as a vector via
```julia
DM = DataModel(DS, model, [1.0,2.5])
```
During the construction of a `DataModel` process which includes the search for the maximum likelihood estimate ``\\theta_\\text{MLE}``, multiple tests are run.
If necessary, the maximum likelihood estimation and subsequent tests are both skipped by appending `true` as the last argument in the constructor or by using the respective kwargs `SkipTests=false` or `SkipOptim=false`:
```julia
DM = DataModel(DS, model, [-Inf,π,1], true)
```

If a `DataModel` is constructed as shown in the above examples, the gradient of the model with respect to the parameters `θ` (i.e. its "Jacobian") will be calculated using automatic differentiation. Alternatively, an explicit analytic expression for the Jacobian can be specified by hand:
```julia
using StaticArrays
function dmodel(x::Number, θ::AbstractVector{<:Number})
   @SMatrix [x  1.]     # ∂(model)/∂θ₁ and ∂(model)/∂θ₂
end
DM = DataModel(DS, model, dmodel)
```
The output of the Jacobian must be a matrix whose columns correspond to the partial derivatives with respect to different components of `θ` and whose rows correspond to evaluations at different components of `x`.
Again, although it is not strictly required, outputting the Jacobian in form of a static matrix is typically beneficial for the overall performance.

It is also possible to specify a (logarithmized) prior distribution on the parameter space to the `DataModel` constructor after the initial guess for the MLE. For example:
```julia
using Distributions
Dist = MvNormal(ones(2), [1 0; 0 3.])
LogPriorFn(θ) = logpdf(Dist, θ)
DM = DataModel(DS, model, [1.0,2.5], LogPriorFn)
```

The `DataSet` contained in a `DataModel` named `DM` can be accessed via `Data(DM)`, whereas the model and its Jacobian can be used via `Predictor(DM)` and `dPredictor(DM)` respectively. The MLE and the value of the log-likelihood at the MLE are accessible via `MLE(DM)` and `LogLikeMLE(DM)`. The logarithmized prior can be accessed via `LogPrior(DM)`.
"""
struct DataModel{DS<:AbstractDataSet,PVec<:AbstractVector,M<:ModelOrFunction,dM<:ModelOrFunction} <: AbstractNonConditionGrid
    Data::DS
    model::M
    dmodel::dM
    MLE::PVec
    LogLikeMLE::Real
    LogPrior::Union{Function,Nothing}
    LogLikelihoodFn::Function
    ScoreFn::Function
    FisherInfoFn::Function
    CostHessianFn::Function
    name::Symbol
    DataModel(DF::DataFrame, args...; kwargs...) = DataModel(DataSet(DF), args...; kwargs...)
    function DataModel(DS::AbstractDataSet, model::ModelOrFunction, SkipOptimAndTests::Bool=false; custom::Bool=iscustommodel(model), ADmode::Union{Symbol,Val}=Val(:ForwardDiff),kwargs...)
        DataModel(DS,model,DetermineDmodel(DS,model; custom, ADmode), SkipOptimAndTests; ADmode, kwargs...)
    end
    function DataModel(DS::AbstractDataSet, model::ModelOrFunction, mle::AbstractVector, SkipOptimAndTests::Bool=false; custom::Bool=iscustommodel(model), ADmode::Union{Symbol,Val}=Val(:ForwardDiff), kwargs...)
        DataModel(DS, model, DetermineDmodel(DS,model; custom, ADmode), mle, SkipOptimAndTests; ADmode, kwargs...)
    end
    function DataModel(DS::AbstractDataSet, model::ModelOrFunction, dmodel::ModelOrFunction, mle::AbstractVector{<:Number}, SkipOptimAndTests::Bool=false; kwargs...)
        DataModel(DS, model, dmodel, mle, nothing, SkipOptimAndTests; kwargs...)
    end
    function DataModel(DS::AbstractDataSet, model::ModelOrFunction, mle::AbstractVector, LogPriorFn::Union{Function,Nothing}, SkipOptimAndTests::Bool=false; custom::Bool=iscustommodel(model), ADmode::Union{Symbol,Val}=Val(:ForwardDiff), kwargs...)
        DataModel(DS, model, DetermineDmodel(DS, model; custom, ADmode), mle, LogPriorFn, SkipOptimAndTests; ADmode, kwargs...)
    end
    function DataModel(DS::AbstractDataSet, model::ModelOrFunction, dmodel::ModelOrFunction, SkipOptimAndTests::Bool=false; tol::Real=1e-12, OptimTol::Real=tol, meth=DefaultFirstOrderOptimizer, OptimMeth=meth, startp::AbstractVector{<:Number}=GetStartP(DS,model), 
                                    ADmode::Union{Symbol,Val}=Val(:ForwardDiff), ADmodeOptim::Union{Symbol,Val}=ADmode, SkipOptim::Bool=SkipOptimAndTests, SkipTests::Bool=SkipOptimAndTests, ModifyModelMap::Bool=true, verbose::Bool=true, kwargs...)
        if model isa ModelMap && length(Domain(model)) < length(startp) && ModifyModelMap && DS isa AbstractUnknownUncertaintyDataSet
            if xpars(DS) + length(Domain(model)) + errormoddim(DS) == length(startp)
                # Error parameters and xpars not accounted for in Domain yet, only the bare model parameters
                verbose && @warn "Appending range [-5,5] for $(errormoddim(DS)) error parameter(s) to the given Domain. If this fails as well, provide both correct Domain including error parameters AND appropriate initial parameter configuration."
                PNames = vcat(Symbol.(CreateSymbolNames(xpars(DS),"x")), Pnames(model), Symbol.(CreateSymbolNames(errormoddim(DS),"σ")))
                σDomain = FullDomain(errormoddim(DS), 5)
                Dom = xpars(DS) > 0 ? vcat(FullDomain(xpars(DS)), Domain(model), σDomain) : vcat(Domain(model), σDomain)
                model = FixModelMapDomain(DS, model; pnames=PNames, Domain=Dom)
                dmodel isa ModelMap && (dmodel = FixModelMapDomain(DS, dmodel; pnames=PNames, Domain=Dom))
            else
                verbose && @warn "Given ModelMap Domain $(Domain(model)) appears not to account for error parameters (and xpars) yet, guessed pdim=$(length(startp)). Either omit Domain, extend appropriately and / or provide initial parameter configuration. Attempting to continue anyway."
            end
        end
        mle = SkipOptim ? startp : FindMLE(DS, model, dmodel, startp; tol=OptimTol, meth=OptimMeth, ADmode=ADmodeOptim)
        # Optimization already happened, propagate SkipOptim=true explicitly for later
        DataModel(DS, model, dmodel, mle, SkipOptimAndTests; SkipTests, SkipOptim=true, ADmode, kwargs...)
    end
    function DataModel(DS::AbstractDataSet, model::ModelOrFunction, dmodel::ModelOrFunction, mle::AbstractVector{<:Number}, logPriorFn::Union{Function,Nothing}, SkipOptimAndTests::Bool=false; SkipOptim::Bool=SkipOptimAndTests, SkipTests::Bool=SkipOptimAndTests,
                        ADmode::Union{Symbol,Val}=Val(:ForwardDiff), ADmodeOptim::Union{Symbol,Val}=ADmode, LogLikelihoodFn::Union{Nothing,Function}=nothing, tol::Real=1e-12, OptimTol::Real=tol, meth=DefaultFirstOrderOptimizer, OptimMeth=meth, ModifyModelMap::Bool=true, verbose::Bool=true, kwargs...)
        LogPriorFn = logPriorFn # Prior(logPriorFn, mle, (-1,length(mle)))
        if model isa ModelMap && length(Domain(model)) < length(mle) && ModifyModelMap && DS isa AbstractUnknownUncertaintyDataSet
            if xpars(DS) + length(Domain(model)) + errormoddim(DS) == length(mle)
                # Error parameters and xpars not accounted for in Domain yet, only the bare model parameters
                verbose && @warn "Appending range [-5,5] for $(errormoddim(DS)) error parameter(s) to the given Domain. If this fails as well, provide both correct Domain including error parameters AND appropriate initial parameter configuration."
                PNames = vcat(Symbol.(CreateSymbolNames(xpars(DS),"x")), Pnames(model), Symbol.(CreateSymbolNames(errormoddim(DS),"σ")))
                σDomain = FullDomain(errormoddim(DS), 5)
                Dom = xpars(DS) > 0 ? vcat(FullDomain(xpars(DS)), Domain(model), σDomain) : vcat(Domain(model), σDomain)
                model = FixModelMapDomain(DS, model; pnames=PNames, Domain=Dom)
                dmodel isa ModelMap && (dmodel = FixModelMapDomain(DS, dmodel; pnames=PNames, Domain=Dom))
            else
                verbose && @warn "Given ModelMap Domain $(Domain(model)) appears not to account for error parameters (and xpars) yet for given pdim $(length(mle)) of parameters $mle. Either omit Domain, extend appropriately and / or provide initial parameter configuration. Attempting to continue anyway."
            end
        end
        logLikelihoodFn = isnothing(LogLikelihoodFn) ? GetLogLikelihoodFn(DS, model, logPriorFn; ADmode) : LogLikelihoodFn
        Mle = SkipOptim ? mle : FindMLE(DS, model, dmodel, mle, LogPriorFn; LogLikelihoodFn=logLikelihoodFn, tol=OptimTol, meth=OptimMeth, ADmode=ADmodeOptim)
        LogLikeMLE = SkipTests ? (try logLikelihoodFn(Mle) catch; -Inf end) : logLikelihoodFn(Mle)
        DataModel(DS, model, dmodel, Mle, LogLikeMLE, LogPriorFn, SkipOptimAndTests; LogLikelihoodFn=logLikelihoodFn, SkipTests, SkipOptim=true, ADmode, kwargs...)
    end
    function DataModel(DS::AbstractDataSet, model::ModelOrFunction, dmodel::ModelOrFunction, Mle::AbstractVector{<:Number}, LogLikeMLE::Real, SkipOptimAndTests::Bool=false; kwargs...)
        DataModel(DS, model, dmodel, Mle, LogLikeMLE, nothing, SkipOptimAndTests; kwargs...)
    end
    # Block kwargs here.
    function DataModel(DS::AbstractDataSet,model::ModelOrFunction,dmodel::ModelOrFunction,MLE::AbstractVector{<:Number},LogLikeMLE::Real, Logprior::Union{Function,Nothing}, SkipOptimAndTests::Bool=false; ADmode::Union{Symbol,Val}=Val(:ForwardDiff), ADmodeOptim::Union{Symbol,Val}=ADmode,
                                    SafeScore::Bool=UnsafeScore(ADmode), LogPriorFn::Union{Function,Nothing}=Logprior, # Prior(Logprior, MLE, (-1,length(MLE))), 
                                    LogLikelihoodFn::Function=GetLogLikelihoodFn(DS,model,LogPriorFn; ADmode),
                                    ScoreFn::Function=GetScoreFn(DS,model,dmodel,LogPriorFn,LogLikelihoodFn; SafeScore, ADmode=EnsureNoSymbolic(ADmode)), 
                                    FisherInfoFn::Function=GetFisherInfoFn(DS,model,dmodel,LogPriorFn,LogLikelihoodFn; ADmode=EnsureNoSymbolic(ADmode)),
                                    CostHessianFn::Function=MergedMethods(GetHess(EnsureNoSymbolic(ADmode), Negate(LogLikelihoodFn)), GetHess!(EnsureNoSymbolic(ADmode), Negate(LogLikelihoodFn))),
                                    SkipTests::Bool=SkipOptimAndTests, SkipOptim::Bool=false, name::StringOrSymb=name(model), ModifyModelMap::Bool=true, verbose::Bool=true)
        MLE isa ComponentVector && !(model isa ModelMap) && (model = ModelMap(model, MLE))
        # length(MLE) < 20 && (MLE = SVector{length(MLE)}(MLE))
        
        # Assert that LogPriorFn has MaximalNumberOfArguments == 1, otherwise DFunction will interpret it as in-place
        @assert isnothing(LogPriorFn) || MaximalNumberOfArguments(LogPriorFn) == 1
        
        SkipTests || TestDataModel(DS, model, dmodel, MLE, LogLikeMLE, LogPriorFn, LogLikelihoodFn, ScoreFn, FisherInfoFn; ADmode)
        
        new{typeof(DS), typeof(MLE), typeof(model), typeof(dmodel)}(DS, model, dmodel, MLE, LogLikeMLE, LogPriorFn, LogLikelihoodFn, ScoreFn, FisherInfoFn, CostHessianFn, Symbol.(name))
    end
end


function TestDataModel(DS::AbstractDataSet, model::ModelOrFunction, dmodel::ModelOrFunction, MLE::AbstractVector{<:Number}, LogLikeMLE::Real, LogPriorFn::Union{Function,Nothing},
                                    LogLikelihoodFn::Function, ScoreFn::Function, FisherInfoFn::Function; ADmode::Union{Symbol,Val}=Val(:ForwardDiff))
    CheckModelHealth(DS, model, MLE)
    if model isa ModelMap
        !IsInDomain(model, MLE) && @warn "Supposed MLE $MLE not inside valid parameter domain specified for ModelMap. Consider specifying an appropriate intial parameter configuration."
    end
    if LogPriorFn isa Function
        @assert LogPriorFn(MLE) isa Real
        PriorHess = EvalLogPriorHess(LogPriorFn, MLE)
        # Singular values are always ≥ 0, i.e. need eigenvalues here. Allow for numerical noise in zero eigenvalues.
        !all(x->x ≤ sqrt(eps())*norm(PriorHess), eigvals(Symmetric(PriorHess))) && @warn "Hessian of specified LogPrior does not appear to be negative-semidefinite at MLE."
    end
    !isfinite(LogLikeMLE) && @warn "Got non-finite likelihood value $LogLikeMLE at MLE $MLE."
    S = ScoreFn(MLE)
    !all(isfinite, S) && @warn "Got non-finite gradient $S at MLE $MLE."
    norm(S) > sqrt(length(MLE)*1e-4) && @warn "Norm of gradient of log-likelihood at supposed MLE $MLE comparatively large: $(norm(S))."
    g = FisherInfoFn(MLE)
    !all(isfinite, g) && @warn "Got non-finite Hessian $g at MLE $MLE."
    !(det(g) > 0) && @warn "Model appears to contain superfluous parameters since it is not structurally identifiable at supposed MLE $MLE."
    !isposdef(Symmetric(g)) && @warn "Hessian of likelihood at supposed MLE $MLE not negative-definite: Consider passing an appropriate initial parameter configuration 'init' for the estimation of the MLE to DataModel e.g. via DataModel(DS,model,init)."
end

# For SciMLBase.remake
DataModel(;
Data::AbstractDataSet=DataSet([0.], [0.], [1.]),
model::ModelOrFunction=(x,p)->-Inf,
dmodel::ModelOrFunction=(x,p)->[-Inf],
MLE::AbstractVector{<:Number}=[-Inf],
LogLikeMLE::Real=-Inf,
LogPrior::Union{Function,Nothing}=nothing,
LogLikelihoodFn::Function=p->0.0,
ScoreFn::Function=p->Ones(length(p)),
FisherInfoFn::Function=p->Diagonal(Ones(length(p))),
CostHessianFn::Function=p->Diagonal(Ones(length(p))),
kwargs...,
) = DataModel(Data, model, dmodel, MLE, LogLikeMLE, LogPrior; LogLikelihoodFn, ScoreFn, FisherInfoFn, CostHessianFn, SkipTests=true, kwargs...)


function (::Type{T})(DM::DataModel; kwargs...) where T<:Number
    @inline ConvertModelMap(F::Function) = F
    @inline ConvertModelMap(M::ModelMap) = T(M)
    # Want to rebuild cost function to use new data here
    DataModel(T(Data(DM)), ConvertModelMap(Predictor(DM)), ConvertModelMap(dPredictor(DM)), T.(MLE(DM)), LogPrior(DM), true; name=name(DM), kwargs...)
end

# Specialized methods for DataModel
Conditions(DM::DataModel) = [DM]
ConditionNames(DM::DataModel) = [Symbol(name(DM))]
Trafos(DM::DataModel) = [identity]
Domain(DM::DataModel) = Domain(Predictor(DM))
Data(DM::DataModel) = DM.Data
Predictor(DM::DataModel) = DM.model
dPredictor(DM::DataModel) = DM.dmodel
LogPrior(DM::DataModel) = DM.LogPrior
LogPrior(DM::DataModel, θ::AbstractVector{<:Number}) = EvalLogPrior(LogPrior(DM), θ)
loglikelihood(DM::DataModel) = DM.LogLikelihoodFn
Score(DM::DataModel) = DM.ScoreFn
FisherMetric(DM::DataModel) = DM.FisherInfoFn

CostHessian(DM::DataModel) = DM.CostHessianFn
AutoMetric(DM::DataModel) = CostHessian(DM)
AutoMetric!(DM::DataModel) = CostHessian(DM)

HasPrior(DM::DataModel) = !isnothing(LogPrior(DM))

"""
    MLE(DM::DataModel) -> Vector
Returns the parameter configuration ``\\theta_\\text{MLE} \\in \\mathcal{M}`` which is estimated to have the highest likelihood of producing the observed data (under the assumption that the specified model captures the true relationship present in the data).
For performance reasons, the maximum likelihood estimate is stored as a part of the `DataModel` type.
"""
MLE(DM::DataModel) = DM.MLE

"""
    LogLikeMLE(DM::DataModel) -> Real
Returns the value of the log-likelihood ``\\ell`` when evaluated at the maximum likelihood estimate, i.e. ``\\ell(\\mathrm{data} \\, | \\, \\theta_\\text{MLE})``.
For performance reasons, this value is stored as a part of the `DataModel` type.
"""
LogLikeMLE(DM::DataModel) = DM.LogLikeMLE

pdim(DM::DataModel) = length(MLE(DM))

name(DM::DataModel) = DM.name


InformNames(DM::AbstractDataModel, xnames::AbstractVector{<:StringOrSymb}, ynames::AbstractVector{<:StringOrSymb}) = DataModel(InformNames(Data(DM), xnames, ynames), Predictor(DM), dPredictor(DM), MLE(DM), LogLikeMLE(DM), LogPrior(DM), true)


# Dot not create Prior object when there is no prior.
Prior(Func::Nothing, args...; kwargs...) = nothing
# DFunction uses :Symbolic by default which can lead to problems
Prior(args...; ADmode::Union{Symbol,Val}=Val(:ForwardDiff), kwargs...) = DFunction(args...; ADmode, kwargs...)
Prior(D::DFunction, args...; kwargs...) = D

function EvalLogPrior(P, θ::AbstractVector{T}; kwargs...)::T where T<:Number
    EvalF(P, θ; kwargs...)
end
function EvalLogPriorGrad(P, θ::AbstractVector{<:Number}; ADmode::Val=Val(:ForwardDiff), DerivOp=DerivableFunctionsBase._GetGrad(ADmode), kwargs...)
    DerivOp(P, θ)
end
function EvalLogPriorHess(P, θ::AbstractVector{<:Number}; ADmode::Val=Val(:ForwardDiff), DerivOp=DerivableFunctionsBase._GetHess(ADmode), kwargs...)
    DerivOp(P, θ)
end

function EvalLogPrior(D::Nothing, x::AbstractVector{T}; kwargs...)::T where T<:Number
    zero(T)
end
EvalLogPriorGrad(D::Nothing, x::AbstractVector{T}; kwargs...) where T<:Number = Zeros(T, length(x))
EvalLogPriorHess(D::Nothing, x::AbstractVector{T}; kwargs...) where T<:Number = Zeros(T, length(x), length(x))


"""
   AddLogPrior(DM::AbstractDataModel, NewLogPrior::Function; kwargs...)
Add `NewLogPrior` to `DM`, potentially on top of already existing log-prior.
"""
function AddLogPrior(DM::AbstractDataModel, NewLogPrior::Union{Function,Nothing}; kwargs...)
    DataModel(Data(DM), Predictor(DM), dPredictor(DM), MLE(DM), CombinePriors(LogPrior(DM), NewLogPrior); kwargs...)
end
function CombinePriors(LogPriorFn::Union{Function,Nothing}, NewLogPrior::Union{Function,Nothing})
    function CombinedLogPrior(θ::AbstractVector{T})::T where T<:Number
        EvalLogPrior(LogPriorFn,θ) + EvalLogPrior(NewLogPrior,θ)
    end
end
@deprecate _AddLogPrior CombinePriors false


AddPriorToLogLikelihood(L::Function, ::Nothing) = L
function AddPriorToLogLikelihood(L::Function, P::Function; kwargs...)
    CombinedLogLikelihood(θ::AbstractVector; Kwargs...) = L(θ; kwargs..., Kwargs...) + P(θ)
end


"""
    InformDataSetErrors(DM::DataModel, MLE::AbstractVector=MLE(DM); kwargs...)
Overwrites the initial guesses for error parameters in dataset object `Data(DM)` contained in given `DM`.
"""
function InformDataSetErrors(DM::DataModel, MLE::AbstractVector=MLE(DM); kwargs...)
    @assert HasEstimatedUncertainties(DM)
    InformData(DS::DataSetUncertain) = remake(DS; testpy=yerrorparams(DS,MLE), BesselCorrection=HasBessel(DS))
    InformData(DS::UnknownVarianceDataSet) = remake(DS; testpx=xerrorparams(DS,MLE), testpy=yerrorparams(DS,MLE), BesselCorrection=HasBessel(DS))
    remake(DM; Data=InformData(Data(DM)), kwargs...)
end
