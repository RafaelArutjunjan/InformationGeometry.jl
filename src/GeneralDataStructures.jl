

function ConsistentElDims(X::AbstractVector)
    elDim = length(X[1])
    all(x -> length(x) == elDim, X) ? elDim : throw("Inconsistent element lengths for given Vector.")
end
ConsistentElDims(X::AbstractVector{<:Number}) = 1
ConsistentElDims(M::AbstractMatrix{<:Number}) = size(M,2)
ConsistentElDims(T::Tuple) = ConsistentElDims(collect(T))



function HealthyCovariance(M::AbstractMatrix{<:Number}; verbose::Bool=true, tol::Real=1e-20, kwargs...)
    M = size(M,1) > size(M,2) ? Unwind(M) : M
    M = if isdiag(M)
        Diagonal(floatify(M))
    elseif sum(abs, M - Diagonal(floatify(M))) < tol
        Diagonal(floatify(M))
    else
        floatify(M)
    end
    if !isposdef(M)
        verbose && @warn "Given Matrix not perfectly positive-definite. Using only upper half and symmetrizing."
        M = Symmetric(M)
        !isposdef(M) && throw("Matrix still not positive-definite after symmetrization.")
        M = convert(Matrix, M)
    end
    return M
end
HealthyCovariance(D::DiagonalType; kwargs...) = all(x->x>0, D.diag) ? D : throw("Given covariance Matrix has non-positive values on diagonal: $(D.diag)")
# Interpret vector as uncertainties, therefore square before converting to Matrix
HealthyCovariance(X::AbstractVector{<:Number}; kwargs...) = all(x->x>0, X) ? Diagonal(floatify(X).^2) : throw("Not all given uncertainties positive: $(X)")
HealthyCovariance(X::AbstractVector{<:AbstractVector{<:Number}}; kwargs...) = HealthyCovariance(Unwind(X); kwargs...)



# Need to implement for each DataSet:   xdata, ydata, sigma, xsigma, ysigma, InvCov, Npoints, xdim, ydim, dims
#                                       WoundX (already generic), logdetInvCov (already generic), length (already generic)
# Need to implement for each DataModel: the above and: Data, model (Predictor), dmodel (dPredictor),
#                                       pdim, MLE, LogLikeMLE,
#                                       EmbeddingMap (already (kind of) generic), EmbeddingMatrix (already (kind of) generic)
#                                       Score (already (kind of) generic), FisherMetric (already (kind of) generic)


# Generic Methods for AbstractDataSets      -----       May be superceded by more specialized functions!
Base.length(DS::AbstractDataSet) = Npoints(DS)
WoundX(DS::AbstractDataSet) = Windup(xdata(DS),xdim(DS))
WoundY(DS::AbstractDataSet) = Windup(ydata(DS),ydim(DS))

WoundYmasked(DS::AbstractDataSet) = WoundY(DS)

WoundInvCov(DS::AbstractDataSet) = _WoundMatrix(yInvCov(DS), ydim(DS))
_WoundMatrix(D::DiagonalType, Yd::Int) = Windup(D.diag, Yd)
_WoundMatrix(M::AbstractMatrix, Yd::Int) = throw("WoundInvCov can only be used with diagonal covariance matrices.")

# Becomes dangerous now that there is a distinction between yInvCov and xInvCov
# logdetInvCov(DS::AbstractDataSet) = logdet(InvCov(DS))
DataspaceDim(DS::AbstractDataSet) = Npoints(DS) * ydim(DS)
#sigma(DS::AbstractDataSet) = ysigma(DS)
@deprecate sigma ysigma

xdist(DS::AbstractDataSet) = xDataDist(DS)
ydist(DS::AbstractDataSet) = yDataDist(DS)

HasXerror(DS::AbstractDataSet; verbose::Bool=false, kwargs...) = any(x->x>0.0, xsigma(DS; verbose, kwargs...))

dist(DS::AbstractDataSet) = GeneralProduct([xdist(DS), ydist(DS)])

## Npoints is number of independent variables at which data was recorded overall
## I.e. Npoints = length(xdata) / xdim
Npoints(DS::AbstractDataSet) = Npoints(dims(DS))
xdim(DS::AbstractDataSet) = xdim(dims(DS))
ydim(DS::AbstractDataSet) = ydim(dims(DS))
Npoints(dims::Tuple{Int,Int,Int}) = dims[1]
xdim(dims::Tuple{Int,Int,Int}) = dims[2]
ydim(dims::Tuple{Int,Int,Int}) = dims[3]


_WoundX(DS::AbstractDataSet, WoundX::Nothing) = xdata(DS)
_WoundX(DS::AbstractDataSet, WoundX::AbstractVector) = WoundX

# Can eliminate specialized methods
function InformNames(DS::AbstractDataSet, XNames::AbstractVector{<:StringOrSymb}, YNames::AbstractVector{<:StringOrSymb})
    @assert length(XNames) == xdim(DS) && length(YNames) == ydim(DS)
    remake(DS; xnames=XNames, ynames=YNames)
end


SplitErrorParams(DS::AbstractFixedUncertaintyDataSet) = X::AbstractVector{<:Number} -> (X, 0:-1)

SkipXs(DS::AbstractDataModel) = SkipXs(Data(DS))
SkipXs(DS::AbstractDataSet) = identity

## DataModel not defined yet
GetOnlyModelParams(DS::AbstractNonConditionGrid) = GetOnlyModelParams(Data(DS))
## For ConditionGrid or fixed uncertainty dataset, MLE has no error params or xpars
GetOnlyModelParams(DS::AbstractFixedUncertaintyDataSet) = SkipXs(DS)
function GetOnlyModelParams(DS::AbstractUnknownUncertaintyDataSet)
    Splitter = SplitErrorParams(DS);    Skipper = SkipXs(DS)
    mle::AbstractVector->Skipper(Splitter(mle)[1])
end
GetOnlyModelParams(CG::AbstractConditionGrid) = SkipXs(CG)

IsCG(CG::AbstractNonConditionGrid) = false
IsCG(CG::AbstractConditionGrid) = true


# Generic Methods for AbstractDataModels      -----       May be superceded by more specialized functions!
pdim(DM::AbstractDataModel) = pdim(Data(DM), Predictor(DM))
MLE(DM::AbstractDataModel) = FindMLE(DM)
LogLikeMLE(DM::AbstractDataModel) = loglikelihood(DM, MLE(DM))
LogPrior(DM::AbstractDataModel) = x::AbstractVector->zero(eltype(x))


xpdim(DM::AbstractDataModel) = Npoints(DM) * xdim(DM) + pdim(DM)

"""
    MLEuncert(DM::AbstractDataModel, mle::AbstractVector=MLE(DM), F::AbstractMatrix=FisherMetric(DM, mle); Safe::Bool=false, threshold::Real=1e-10, verbose::Bool=true)
Returns vector of type `Measurements.Measurement` where the parameter uncertainties are approximated via the diagonal of the inverse Fisher metric.
That is, the stated uncertainties are a linearized symmetric approximation of the true parameter uncertainties around the MLE.

If `Safe=false`, infinite values are only imputed for parameters which are structurally non-identifiable themselves, i.e. about which no information contained in the data.
However, as a secondary effect, many more parameters than these can also exhibit flat profile likelihoods, if their effects are related to (and can be compensated for by) the degenerate parameters.
Nevertheless, upon fixing or removing the purely degenerate parameters, the additional parameters whose profiles were only flat as a secondary effect become structurally identifiable.
For `Safe=true`, infinite values are also imputed for any parameters related to the degenerate parameters, whose profiles may be secondarily affected.
"""
MLEuncert(DM::AbstractDataModel, mle::AbstractVector=MLE(DM), F::AbstractMatrix=try AutoMetric(DM, mle) catch; FisherMetric(DM, mle) end; scale::Real=1, kwargs...) = mle .± scale .* abs.(MLEuncertStd(F; kwargs...))
MLEuncertStd(DM::AbstractDataModel, mle::AbstractVector=MLE(DM), F::AbstractMatrix=try AutoMetric(DM, mle) catch; FisherMetric(DM, mle) end; kwargs...) = MLEuncertStd(F; kwargs...)

function MLEuncertStd(F::AbstractMatrix; verbose::Bool=true, kwargs...)
    # AutoMetric since significantly more performant than FisherMetric for large datasets due to reduced allocations, diagonal basically unaffected in terms of precision
    verbose && NotPosDef(F) && @warn "MLEuncert: FisherMetric singular, trying to estimate conservative uncertainties for non-degenerate eigendirections."
    # Conservative inverse larger than Diagonal∘pinv
    # SafeSqrt since submatrix preserving inversion not necessarily stable if pdim > DataspaceDim
    SafeSqrt.(Diagonal(ConservativeInverse(F; kwargs...)).diag)
end


xdataMat(DM::Union{AbstractDataModel,AbstractDataSet}, args...; kwargs...) = ReconstructDataMatrices(DM, args...; kwargs...)[1]
ydataMat(DM::Union{AbstractDataModel,AbstractDataSet}, args...; kwargs...) = ReconstructDataMatrices(DM, args...; kwargs...)[2]



Base.keys(DS::AbstractDataSet) = 1:Npoints(DS)


# Generic passthrough of queries from AbstractDataModel to AbstractDataSet for following functions:
for F in [  :xdata, :ydata,
            :dims, :length, :Npoints, :xdim, :ydim, :DataspaceDim, :ReconstructDataMatrices,
            :logdetInvCov, :WoundX, :WoundY, :WoundYmasked, :WoundInvCov, :HasEstimatedUncertainties,
            :xnames, :ynames, :Xnames, :Ynames, :xdist, :ydist, :dist, :HasXerror, :HasMissingValues,
            :SplitErrorParams]
    @eval $F(DM::AbstractDataModel) = $F(Data(DM))
end


# Generic Methods which are not simply passed through
pnames(DM::AbstractDataModel) = pnames(DM, Predictor(DM))
pnames(DM::AbstractDataModel, M::ModelMap) = pnames(M)
pnames(DM::AbstractDataModel, F::Function) = CreateSymbolNames(pdim(DM),"θ")

Pnames(DM::AbstractDataModel) = Pnames(DM, Predictor(DM))
Pnames(DM::AbstractDataModel, M::ModelMap) = Pnames(M)
Pnames(DM::AbstractDataModel, F::Function) = CreateSymbolNames(pdim(DM),"θ") .|> Symbol


xerrorparams(DM::AbstractDataModel, mle::AbstractVector=MLE(DM)) = xerrorparams(Data(DM), mle)
yerrorparams(DM::AbstractDataModel, mle::AbstractVector=MLE(DM)) = yerrorparams(Data(DM), mle)

xerrorparams(DS::AbstractFixedUncertaintyDataSet, mle::AbstractVector) = nothing
yerrorparams(DS::AbstractFixedUncertaintyDataSet, mle::AbstractVector) = nothing


# For first arg DM, expect full MLE, for first arg DS, expect error params only
xsigma(DM::AbstractDataModel, mle::AbstractVector=MLE(DM); kwargs...) = xsigmadecide(Data(DM), mle; kwargs...)
ysigma(DM::AbstractDataModel, mle::AbstractVector=MLE(DM); kwargs...) = ysigmadecide(Data(DM), mle; kwargs...)
xInvCov(DM::AbstractDataModel, mle::AbstractVector=MLE(DM); kwargs...) = xInvCovdecide(Data(DM), mle; kwargs...)
yInvCov(DM::AbstractDataModel, mle::AbstractVector=MLE(DM); kwargs...) = yInvCovdecide(Data(DM), mle; kwargs...)

# Reduce from full MLE to error params
xsigmadecide(DS::AbstractUnknownUncertaintyDataSet, mle::AbstractVector; kwargs...) = xsigma(DS, xerrorparams(DS, mle); kwargs...)
ysigmadecide(DS::AbstractUnknownUncertaintyDataSet, mle::AbstractVector; kwargs...) = ysigma(DS, yerrorparams(DS, mle); kwargs...)
xInvCovdecide(DS::AbstractUnknownUncertaintyDataSet, mle::AbstractVector; kwargs...) = xInvCov(DS, xerrorparams(DS, mle); kwargs...)
yInvCovdecide(DS::AbstractUnknownUncertaintyDataSet, mle::AbstractVector; kwargs...) = yInvCov(DS, yerrorparams(DS, mle); kwargs...)

# Pass params unaffected since dropped in next step
xsigmadecide(DS::AbstractFixedUncertaintyDataSet, mle::AbstractVector; kwargs...) = xsigma(DS, mle; kwargs...)
ysigmadecide(DS::AbstractFixedUncertaintyDataSet, mle::AbstractVector; kwargs...) = ysigma(DS, mle; kwargs...)
xInvCovdecide(DS::AbstractFixedUncertaintyDataSet, mle::AbstractVector; kwargs...) = xInvCov(DS, mle; kwargs...)
yInvCovdecide(DS::AbstractFixedUncertaintyDataSet, mle::AbstractVector; kwargs...) = yInvCov(DS, mle; kwargs...)

# Drop params since uncertainty fixed
xsigma(DS::AbstractFixedUncertaintyDataSet, mle::AbstractVector; verbose::Bool=true) = xsigma(DS)
ysigma(DS::AbstractFixedUncertaintyDataSet, mle::AbstractVector; verbose::Bool=true) = ysigma(DS)
xInvCov(DS::AbstractFixedUncertaintyDataSet, mle::AbstractVector; verbose::Bool=true) = xInvCov(DS)
yInvCov(DS::AbstractFixedUncertaintyDataSet, mle::AbstractVector; verbose::Bool=true) = yInvCov(DS)


### Computes uncertainties based on model predictions instead of data
ysigmaProper(DM::AbstractConditionGrid, mle::AbstractVector=MLE(DM); kwargs...) = throw("Cannot compute ysigmaProper for ConditionGrid.")
function ysigmaProper(DM::AbstractDataModel, mle::AbstractVector=MLE(DM); ParamGetter::Function=GetOnlyModelParams(DM), kwargs...)
    !HasEstimatedUncertainties(DM) && return ysigma(DM, mle; kwargs...)
    woundX = WoundX(DM);    woundY = Windup(EmbeddingMap(Val(true), Predictor(DM), ParamGetter(mle), woundX), ydim(DM))
    _ysigma_internal(Data(DM), (SplitErrorParams(DM)(mle))[end], woundX, woundY, yinverrormodel(Data(DM)))
end

function yInvCovProper(CG::AbstractConditionGrid, mle::AbstractVector=MLE(CG); kwargs...)
    trafos = Trafos(CG)
    blocks = [yInvCovProper(DM, trafos[i](mle); kwargs...) for (i,DM) in enumerate(Conditions(CG))]
    # isempty(blocks) && return _PromotedBlockDiagonal(blocks, Union{})
    _PrecisionBlockDiagonal(blocks, eltype(first(blocks)))
end
function _PrecisionBlockDiagonal(blocks, ::Type{T}) where T
    # The common case needs neither type promotion nor block conversion
    all(B -> eltype(B) === T, blocks) && return BlockDiagonal(blocks)
    _PromotePrecisionBlocks(blocks)
end
# Estimated blocks can have dual entries, while fixed blocks always non-dual
function _PromotePrecisionBlocks(blocks)
    # Conditional type conversion
    _PromotePrecisionBlock(::Type{T}, B::AbstractMatrix{T}) where T = B
    _PromotePrecisionBlock(::Type{T}, B::AbstractMatrix) where T = T.(B)
    # Blocks may have different matrix representations even with a common eltype
    _PromotedBlockDiagonal(blocks, ::Type{T}) where T = BlockDiagonal(AbstractMatrix{T}[_PromotePrecisionBlock(T, B) for B in blocks])
    # left fold avoids allocating and splatting a type vector for large grids
    promoted = foldl((T,B)->promote_type(T, eltype(B)), blocks; init=Union{})
    _PromotedBlockDiagonal(blocks, promoted)
end


function yInvCovProper(DM::AbstractDataModel, mle::AbstractVector=MLE(DM); ParamGetter::Function=GetOnlyModelParams(DM), kwargs...)
    !HasEstimatedUncertainties(DM) && return yInvCov(DM, mle; kwargs...)
    woundX = WoundX(DM);    woundY = Windup(EmbeddingMap(Val(true), Predictor(DM), ParamGetter(mle), woundX), ydim(DM))
    _yInvCov_internal(Data(DM), (SplitErrorParams(DM)(mle))[end], woundX, woundY, yinverrormodel(Data(DM)))
end


function ReconstructDataMatrices(DS::AbstractDataSet, args...)
    @assert !HasMissingValues(DS) "Need to implement a specialized ReconstructDataMatrices method for Dataset type $(typeof(DS)) first."
    (_ReconstructDataMatrix(xdata(DS), nothing, xdim(DS)), _ReconstructDataMatrix(ydata(DS), nothing, ydim(DS)))
end

function ReconstructYdataSigmaMatrix(DM::AbstractDataModel, MLE::AbstractVector{<:Number}=MLE(DM), args...; kwargs...)
    ReconstructYdataSigmaMatrix(Data(DM), SplitErrorParams(DM)(MLE)[end], args...; kwargs...)
    # Ysig = ysigma(DM, SplitErrorParams(DM)(MLE)[end]; kwargs...)
    # Keeper = HasMissingValues(DM) ? try Data(DM).datakeep catch E; println(E);  nothing end : nothing
    # _ReconstructDataMatrix(Ysig, Keeper, ydim(DM))
end

function ReconstructYdataSigmaMatrix(DSU::AbstractUnknownUncertaintyDataSet, testpy::AbstractVector=try DSU.testpy catch; Float64[] end, Ysig=ysigma(DSU,testpy))
    _ReconstructDataMatrix(Ysig, try DSU.datakeep catch E; println(E);  nothing end, ydim(DSU))
end
function ReconstructYdataSigmaMatrix(DSU::AbstractFixedUncertaintyDataSet, testpy::AbstractVector=Float64[], Ysig=ysigma(DSU,testpy))
    _ReconstructDataMatrix(Ysig, nothing, ydim(DSU))
end


HasEstimatedUncertainties(DM::AbstractUnknownUncertaintyDataSet) = true
HasEstimatedUncertainties(DM::AbstractFixedUncertaintyDataSet) = false
HasEstimatedUncertainties(DM::AbstractConditionGrid) = any(HasEstimatedUncertainties, Conditions(DM))

yinverrormodel(DS::AbstractFixedUncertaintyDataSet) = nothing
xinverrormodel(DS::AbstractFixedUncertaintyDataSet) = nothing

HasMissingValues(DM::AbstractConditionGrid) = any(HasMissingValues, Conditions(DM))
HasMissingValues(DS::AbstractDataSet) = false

## Is the likelihood Gaussian?
IsGaussian(DS::AbstractDataSet) = ydist(DS) isa MvNormal && (Xd = xdist(DS);    Xd isa MvNormal || Xd isa InformationGeometry.Dirac)
IsGaussian(DS::AbstractUnknownUncertaintyDataSet) = true
IsGaussian(DM::AbstractDataModel) = IsGaussian(Data(DM))
IsGaussian(CG::AbstractConditionGrid) = all(IsGaussian, Conditions(CG))


# How many error parameters do the containing datasets have?
NumberOfErrorParameters(DM::AbstractDataModel, mle::AbstractVector=MLE(DM)) = NumberOfErrorParameters(Data(DM), mle)
NumberOfErrorParameters(DS::AbstractUnknownUncertaintyDataSet, mle::AbstractVector) = sum(length, (SplitErrorParams(DS)(mle))[2:end])
NumberOfErrorParameters(DS::AbstractFixedUncertaintyDataSet, mle::AbstractVector) = 0
## Currently not possible for CDS to have error parameters yet.
# NumberOfErrorParameters(CDS::CompositeDataSet, mle::AbstractVector) = sum(sum(length, (SplitErrorParams(DS)(mle))[2:end]) for DS in Data(CDS))

errormoddim(DS::AbstractFixedUncertaintyDataSet; kwargs...) = 0
xpars(DS::AbstractDataSet) = 0

# How many degrees of freedom does the model have?
# Error parameters and latent x parameters should not be counted
"""
    DOF(DM::AbstractDataModel)
Parameter degrees of freedom of given model not counting error parameters or latent x parameters.
"""
DOF(DM::AbstractDataModel, mle::AbstractVector=MLE(DM)) = DOF(Data(DM), mle)
DOF(DS::AbstractDataSet, mle::AbstractVector) = length(GetOnlyModelParams(DS)(mle))


name(DS::Union{AbstractDataSet, AbstractVector{<:Union{<:AbstractDataSet,<:AbstractDataModel}}}) = ""


Christen(DS::Union{ModelMap,AbstractDataSet}, name::StringOrSymb) = remake(DS; name=Symbol(name))
Christen(F::Function, name::StringOrSymb) = (@warn "Cannot add name to function, needs to be wrapped in ModelMap first.";   ModelMap(F; name=Symbol(name)))
Christen(DM::AbstractDataModel, name::StringOrSymb) = remake(DM; name=Symbol(name))


function AutoDiffDmodel(DS::AbstractDataSet, model::Function; custom::Bool=false, ADmode::Union{Symbol,Val}=Val(:ForwardDiff), inplace::Bool=isinplacemodel(model), makeinplace::Bool=false, Kwargs...)
    ADmode isa Symbol && (ADmode = Val(ADmode))
    Grad, Jac = DerivableFunctionsBase._GetGrad(ADmode; Kwargs...), DerivableFunctionsBase._GetJac(ADmode; Kwargs...)
    GradPass, JacPass = DerivableFunctionsBase._GetGradPass, DerivableFunctionsBase._GetJacPass
    ## Allow for symbolic passthrough here
    Autodmodel(x::Number,θ::AbstractVector{<:Number}; kwargs...) = transpose(Grad(z->model(x,z; kwargs...),θ))
    Autodmodel(x::Number,θ::AbstractVector{<:Num}; kwargs...) = transpose(GradPass(z->model(x,z; kwargs...),θ))
    NAutodmodel(x::AbstractVector{<:Number},θ::AbstractVector{<:Number}; kwargs...) = transpose(Grad(z->model(x,z; kwargs...),θ))
    NAutodmodel(x::AbstractVector{<:Number},θ::AbstractVector{<:Num}; kwargs...) = transpose(GradPass(z->model(x,z; kwargs...),θ))
    AutodmodelN(x::Number,θ::AbstractVector{<:Number}; kwargs...) = Jac(p->model(x,p; kwargs...), θ)
    AutodmodelN(x::Number,θ::AbstractVector{<:Num}; kwargs...) = JacPass(p->model(x,p; kwargs...), θ)
    NAutodmodelN(x::AbstractVector{<:Number},θ::AbstractVector{<:Number}; kwargs...) = Jac(p->model(x,p; kwargs...),θ)
    NAutodmodelN(x::AbstractVector{<:Number},θ::AbstractVector{<:Num}; kwargs...) = JacPass(p->model(x,p; kwargs...),θ)
    # Getting extract_gradient! error from ForwardDiff when using gradient method with observables
    # CustomAutodmodel(x::Union{Number,AbstractVector{<:Number}},θ::AbstractVector{<:Number}) = transpose(Grad(p->model(x,p),θ))
    CustomAutodmodelN(x,θ::AbstractVector{<:Number}; kwargs...) = try Jac(p->model(x,p; kwargs...),θ) catch; transpose(Grad(p->model(x,p; kwargs...),θ)) end
    CustomAutodmodelN(x,θ::AbstractVector{<:Num}; kwargs...) = JacPass(p->model(x,p; kwargs...),θ)
    # Add option for overloading model with inplace version
    function FakeInplaceWrapper(F::Function; verbose::Bool=true)
        FakeInplaceWrap(y, x, θ::AbstractVector; kwargs...) = (verbose && @warn "Using fake in-place method generated in AutoDiffDmodel";   copyto!(y, F(x, θ; kwargs...)))
        FakeInplaceWrap(x, θ::AbstractVector; kwargs...) = F(x, θ; kwargs...)
    end
    dM = if ydim(DS) == 1
        custom && return CustomAutodmodelN
        return xdim(DS) == 1 ? Autodmodel : NAutodmodel
    else
        custom && return CustomAutodmodelN
        return xdim(DS) == 1 ? AutodmodelN : NAutodmodelN
    end
    (!inplace && makeinplace) ? FakeInplaceWrapper(DM) : dM
end


function AutoDiffDmodelInplace(DS::AbstractDataSet, model::Function; custom::Bool=false, ADmode::Union{Symbol,Val}=Val(:ForwardDiff), inplace::Bool=isinplacemodel(model), levels::Int=3, Kwargs...)
    ADmode isa Symbol && (ADmode = Val(ADmode))
    !inplace && throw("AutoDiffDmodelInplace requires an in-place model of signature (y,x,p).")
    Jac! = DerivableFunctionsBase._GetJac!(ADmode; Kwargs...);    JacPass! = DerivableFunctionsBase._GetJacPass!
    Yd, Xd = ydim(DS), xdim(DS);    BaseOutLen = custom ? Npoints(DS) * Yd : Yd;    IsCustomVal = Val(custom)
    Ycache = DiffCache(Vector{eltype(ydata(DS))}(undef, BaseOutLen); levels)

    _OutputLengthInplace(::Val, x, Xd::Int, Yd::Int) = Yd
    function _OutputLengthInplace(::Val{true}, x::AbstractVector, Xd::Int, Yd::Int)
        Xlen = length(x)
        @boundscheck @assert Xlen % Xd == 0 "Custom in-place model received x of length $Xlen, which is incompatible with xdim=$Xd."
        (Xlen * Yd) ÷ Xd
    end
    OutputLength(x) = _OutputLengthInplace(IsCustomVal, x, Xd, Yd)

    function _ModelOut(x, θ::AbstractVector; NeedLength::Int=OutputLength(x), kwargs...)
        Yraw = UnrollCache(Ycache, θ, x)
        Y = length(Yraw) == NeedLength ? Yraw : Vector{suff(θ)}(undef, NeedLength)
        model(Y, x, θ; kwargs...);    Y
    end


    function _GenericJacobianStep!(J::AbstractMatrix{<:Number}, x, θ::AbstractVector{<:Number}; NeedLength::Int=OutputLength(x), kwargs...)
        Jac!(J, p->_ModelOut(x, p; NeedLength, kwargs...), θ)
    end
    JacobianStep! = if ADmode isa Val{:ForwardDiff}
        # Keep Jacobian config to reduce allocations on new calls.
        # Tag and buffers of config are specific to the types of the closure and θ, i.e. must be rebuilt when switching e.g. from Float64 to Dual.
        ForwardCfg = Ref{Any}(nothing)
        CachedTypes = Ref{Any}(nothing)
        CachedLen = Ref(-1)
        function _ForwardDiffJacobianStep!(J::AbstractMatrix{<:Number}, x::X, θ::Θ; NeedLength::Int, kwargs...) where {X,Θ<:AbstractVector{<:Number}}
            F = p->_ModelOut(x, p; NeedLength, kwargs...)
            if CachedLen[] != length(θ) || CachedTypes[] !== Tuple{typeof(F),Θ}
                ForwardCfg[] = ForwardDiff.JacobianConfig(F, θ)
                CachedTypes[] = Tuple{typeof(F),Θ}
                CachedLen[] = length(θ)
            end
            ForwardDiff.jacobian!(J, F, θ, ForwardCfg[])
        end
    else
        _GenericJacobianStep!
    end

    function AutodmodelInplace(J::AbstractMatrix{<:Number}, x, θ::AbstractVector{<:Number}; NeedLength::Int=OutputLength(x), kwargs...)
        JacobianStep!(J, x, θ; NeedLength, kwargs...)
    end
    function AutodmodelInplace(J::AbstractMatrix{<:Num}, x, θ::AbstractVector{<:Num}; NeedLength::Int=OutputLength(x), kwargs...)
        JacPass!(J, p->_ModelOut(x, p; NeedLength, kwargs...), θ)
    end
    function AutodmodelInplace(x, θ::AbstractVector{<:Number}; NeedLength::Int=OutputLength(x), kwargs...)
        J = Matrix{suff(θ)}(undef, NeedLength, length(θ))
        AutodmodelInplace(J, x, θ; NeedLength, kwargs...);    J
    end
    function AutodmodelInplace(x, θ::AbstractVector{<:Num}; NeedLength::Int=OutputLength(x), kwargs...)
        J = Matrix{suff(θ)}(undef, NeedLength, length(θ))
        AutodmodelInplace(J, x, θ; NeedLength, kwargs...);    J
    end
    AutodmodelInplace
end

"""
    DetermineDmodel(DS::AbstractDataSet, model::Function; ADmode::Union{Symbol,Val}=:ForwardDiff)::Function
Returns appropriate function which constitutes the automatic derivative of the `model(x,θ)` with respect to the parameters `θ` depending on the format of the x-values and y-values of the DataSet.
"""
function DetermineDmodel(DS::AbstractDataSet, model::Function; custom::Bool=false, ADmode::Union{Symbol,Val}=Val(:ForwardDiff), inplace::Bool=isinplacemodel(model), kwargs...)
    # For the symbolically generated jacobians to work with MArrays, it requires ≥ v0.11.3 of SymbolicUtils.jl:  https://github.com/JuliaSymbolics/SymbolicUtils.jl/pull/286
    if ADmode === :Symbolic || ADmode isa Val{:Symbolic}
        Symbolic_dmodel = OptimizeModel(DS, model)[2]
        !isnothing(Symbolic_dmodel) && return Symbolic_dmodel
        # Fall back to ForwardDiff if Symbolic differentiation did not work
        @info "Falling back to ForwardDiff for model jacobian."
        ADmode = Val(:ForwardDiff)
    end
    (inplace ? AutoDiffDmodelInplace : AutoDiffDmodel)(DS, model; custom, ADmode, kwargs...)
end
function DetermineDmodel(DS::AbstractDataSet, M::ModelMap; custom::Bool=iscustommodel(M), inplace::Bool=isinplacemodel(M), makeinplace::Bool=inplace, ADmode::Union{Symbol,Val}=Val(:ForwardDiff), kwargs...)
    if ADmode === :Symbolic || ADmode isa Val{:Symbolic}
        # Already returns ModelMap with correct inplace and custom information
        Symbolic_dmodel = OptimizeModel(DS, M; inplace=makeinplace)[2]
        !isnothing(Symbolic_dmodel) && return Symbolic_dmodel
        @info "Falling back to ForwardDiff for model jacobian."
        ADmode = Val(:ForwardDiff)
    end
    ModelMap(DetermineDmodel(DS, M.Map; custom, inplace, makeinplace, ADmode, kwargs...), M; inplace=makeinplace)
end

"""
    MeasureAutoDiffPerformance(DM::DataModel; modes=diff_backends())
Tests the performance of various AD backends for performance one on the given DataModel.
See `diff_backends()` for the available backends currently loaded.
"""
MeasureAutoDiffPerformance(DM::AbstractDataModel; kwargs...) = MeasureAutoDiffPerformance(Data(DM), Predictor(DM), MLE(DM); kwargs...)
function MeasureAutoDiffPerformance(DS::AbstractDataSet, model::ModelOrFunction, mle::AbstractVector; modes::AbstractVector{<:Union{Val,Symbol}}=diff_backends(), kwargs...)
    perfs = Vector{Float64}(undef, length(modes))
    for (i,mode) in enumerate(modes)
        perfs[i] = try
            dmodel = DetermineDmodel(DS, model; ADmode=mode, kwargs...)
            @assert EmbeddingMatrix(DS, dmodel, mle) isa AbstractMatrix
            @belapsed EmbeddingMatrix($DS, $dmodel, $mle)
        catch;
            Inf
        end
    end
    M = sortslices([round.(perfs;sigdigits=4) modes]; dims=1)
    Res = [M[:,2] M[:,1]]

    println("$(Res)")
    println("$(Res[1,1]) performed best at $(Res[1,2])s. Second best was $(Res[2,1]) at $(Res[2,2])s.")
    Res
end

function CheckModelHealth(DS::AbstractDataSet, model::ModelOrFunction, P::AbstractVector=GetStartP(DS, model); verbose::Bool=true)
    X0 = WoundX(DS)[1];    Pmodel = GetOnlyModelParams(DS)(P)
    out = try   model(X0, Pmodel)   catch Err
        if xdim(DS) == 1 && X0 isa Number
            try  model([X0], Pmodel) catch;  throw("Model evaluation failed for x=$X0 and θ=$P and also x=$([X0]).")  end
        else  throw("Model evaluation failed for x=$X0 and θ=$P.")  end
    end
    size(out,1) != ydim(DS) && @warn "Got ydim=$(ydim(DS)) but output of model does not have this size."
    # if verbose && !isinplacemodel(model) && !(out isa SVector || out isa MVector) && (1 < ydim(DS) < 90)
    #     @info "It may be beneficial for the overall performance to define the model function such that it outputs static vectors, i.e. SVectors."
    # end
    return nothing
end



DataDist(Y::AbstractVector, Sig::AbstractVector, Dist=Normal) = product_distribution([Dist(Y[i],Sig[i]) for i in eachindex(Y)])
DataDist(Y::AbstractVector, Sig::AbstractMatrix, Dist=MvNormal) = Dist(Y, HealthyCovariance(Sig))
yDataDist(DS::AbstractDataSet) = DataDist(ydata(DS), ysigma(DS))
xDataDist(DS::AbstractDataSet) = xsigma(DS) == Zeros(Npoints(DS)*xdim(DS)) ? InformationGeometry.Dirac(xdata(DS)) : DataDist(xdata(DS), HealthyCovariance(xsigma(DS)))
yDataDist(DM::AbstractDataModel) = yDataDist(Data(DM))
xDataDist(DM::AbstractDataModel) = xDataDist(Data(DM))

"""
    ScaledResiduals(DM::AbstractDataModel, mle::AbstractVector=MLE(DM))
Computes residuals with additional scaling by the cholesky decomposition of the inverse ``y``-covariance matrix.
"""
function ScaledResiduals(DM::AbstractDataModel, mle::AbstractVector=MLE(DM); xerrors::Bool=false, verbose::Bool=true, kwargs...)
    Ypred = if xerrors && HasXerror(DM)
        try
            Xsig = xsigma(DM, mle) isa AbstractVector ? xsigma(DM, mle) : sqrt.(Diagonal(xsigma(DM, mle)).diag)
            EmbeddingMap(DM, mle, Measurement.(collect(xdata(DM)), Xsig))
        catch;
            verbose && @warn "Ignoring x-uncertainties in computatation of Residuals."
            EmbeddingMap(DM, mle)
        end
    else
        EmbeddingMap(DM, mle)
    end
    cholesky(yInvCov(DM, mle)).U * (ydata(DM) - Ypred)
end


# Called by GetStartP
"""
    pdim(DS::AbstractDataSet, model::ModelOrFunction; max::Int=200) -> Int
Infers the (minimal) number of components that the given function `F` accepts as input by successively testing it on vectors of increasing length.
"""
function pdim(DS::AbstractDataSet, model::Function; max::Int=MaxArgLen)
    pModel = if !isinplacemodel(model)
        GetArgLength(p->model(WoundX(DS)[1],p); max)
    else #inplace model
        GetArgLength((Res,p)->model(Res,WoundX(DS)[1],p); max)
    end
    # Error parameter definitely not accounted for in pModel yet
    pModel + errormoddim(DS)
end
pdim(DS::AbstractFixedUncertaintyDataSet, M::ModelMap) = pdim(M)
function pdim(DS::AbstractUnknownUncertaintyDataSet, M::ModelMap)
    # Check if given ModelMap Domain already includes error parameters
    try
        # Should already compensate for in-place models
        M(WoundX(DS)[1],GetOnlyModelParams(DS)(ElaborateGetStartP(M)))
        pdim(M)
    catch E;
        @warn "pdim(DS,M): It appears that error parameters are not included in given ModelMap Domain $(Domain(M)) yet? Got error $E. Appending $(errormoddim(DS)) component(s) for error parameters and $(xpars(DS)) xpars to initial parameter guess and trying to continue."
        xpars(DS) + pdim(M) + errormoddim(DS)
    end
end


# DataSet types not defined at point of loading this
function Base.join(DS1::T, DS2::T) where T <: AbstractDataSet
    @assert !HasXerror(DS1) && !HasXerror(DS2)
    !(xdim(DS1) == xdim(DS2) && ydim(DS1) == ydim(DS2)) && throw("DataSets incompatible.")
    NewΣ = if typeof(ysigma(DS1)) <: AbstractVector && typeof(ysigma(DS2)) <: AbstractVector
        vcat(ysigma(DS1), ysigma(DS2))
    else
        BlockMatrix(ysigma(DS1), ysigma(DS2))
    end
    DataSet(vcat(xdata(DS1), xdata(DS2)), vcat(ydata(DS1), ydata(DS2)), NewΣ, (Npoints(DS1)+Npoints(DS2), xdim(DS1), ydim(DS1));
        xnames=Xnames(DS1), ynames=Ynames(DS1), name=string(name(DS1)) * " + " * string(name(DS2)))
end
"""
    join(DM1::AbstractDataModel, DM2::AbstractDataModel) -> DataModel
Joins the data from two different models while keeping the model and prior of the first.
"""
Base.join(DM1::AbstractDataModel, DM2::AbstractDataModel) = DataModel(join(Data(DM1),Data(DM2)), Predictor(DM1), dPredictor(DM1), MLE(DM1), LogPrior(DM1))
Base.join(DS1::T, DS2::T, args...) where T <: Union{AbstractDataSet,AbstractDataModel} = join(join(DS1,DS2), args...)
Base.join(DSVec::AbstractVector{T}) where T <: Union{AbstractDataSet,AbstractDataModel} = join(DSVec...)

SortDataSet(DS::AbstractDataSet) = DS |> DataFrame |> sort |> DataSet
SortDataModel(DM::AbstractDataModel) = remake(DM; Data=SortDataSet(Data(DM)))


"""
    AddDataPoint(DS::AbstractDataSet, Tup::Tuple) -> AbstractDataSet
Given a tuple `Tup = (x,y,σ)`, with `σ` the standard deviation(s), this data point is added to `DS`.
"""
function AddDataPoint(DS::AbstractDataSet, Tup::Tuple{<:Union{Number,AbstractVector{<:Number}}, <:Union{Number,AbstractVector{<:Number}}, <:Union{Number,AbstractVector{<:Number}}}; kwargs...)
    @assert !(DS isa CompositeDataSet) "Cannot handle CompositeDataSets."
    @assert length(Tup[1]) == xdim(DS) && length(Tup[2]) == ydim(DS) && length(Tup[3]) == ydim(DS)
    x = [xdata(DS);Tup[1]];    InvCov = BlockMatrix(yInvCov(DS), Diagonal([Tup[3][i]^(-2) for i in eachindex(Tup[3])]))
    # Keep cached fields consistent with the new data
    remake(DS; x, y=[ydata(DS);Tup[2]], InvCov, logdetInvCov=logdet(InvCov), WoundX=(xdim(DS) == 1 ? nothing : [SVector{xdim(DS)}(Z) for Z in Windup(x,xdim(DS))]),
                dims=(Npoints(DS)+1, xdim(DS), ydim(DS)), kwargs...)
end

"""
    AddDataPoint(DS::AbstractDataSet, Tup::Tuple) -> AbstractDataSet
Given a tuple `Tup = (x,xσ,y,yσ)`, with `σ` the standard deviation(s), this data point is added to `DS`.
"""
function AddDataPoint(DS::AbstractDataSet, Tup::Tuple{<:Union{Number,AbstractVector{<:Number}}, <:Union{Number,AbstractVector{<:Number}}, <:Union{Number,AbstractVector{<:Number}}, <:Union{Number,AbstractVector{<:Number}}}; kwargs...)
    @assert !(DS isa CompositeDataSet) "Cannot handle CompositeDataSets."
    @assert length(Tup[1]) == xdim(DS) && length(Tup[2]) == xdim(DS)
    @assert length(Tup[3]) == ydim(DS) && length(Tup[4]) == ydim(DS)
    throw("Not implemented yet.")
end


"""
    SubDataSetComponent(DS::AbstractDataSet, i::Int)
Get a dataset containing only the `i`-th y-components as observations.
"""
function SubDataSetComponent(DS::AbstractFixedUncertaintyDataSet, i::Union{Int,AbstractVector{<:Int}})
    idxs = i isa AbstractVector ? i : [i]
    DS isa CompositeDataSet && return (length(idxs) == 1 ? Data(DS)[idxs[1]] : CompositeDataSet(Data(DS)[idxs])) # CompositeDataSet defined downstream
    @assert all(1 .≤ idxs .≤ ydim(DS)) && allunique(idxs)
    keep = repeat([j ∈ idxs for j in 1:ydim(DS)], Npoints(DS))
    @assert !HasMissingValues(DS)
    if !HasXerror(DS)
        DataSet(xdata(DS), ydata(DS)[keep], (ysigma(DS) isa AbstractVector ? ysigma(DS)[keep] : ysigma(DS)[keep,keep]), (Npoints(DS), xdim(DS), length(idxs));
                xnames=Xnames(DS), ynames=Ynames(DS)[idxs], name=name(DS))
    else
        DataSetExact(xdata(DS), xsigma(DS), ydata(DS)[keep], (ysigma(DS) isa AbstractVector ? ysigma(DS)[keep] : ysigma(DS)[keep,keep]), (Npoints(DS), xdim(DS), length(idxs));
                xnames=Xnames(DS), ynames=Ynames(DS)[idxs], name=name(DS))
    end
end


"""
    SubDataSet(DS::AbstractDataSet, range::Union{AbstractVector{<:Int},BoolVector,Int})
Shorten the dataset by restricting to the data points specified by `range`.
"""
function SubDataSet(DS::AbstractDataSet, range::Union{AbstractVector{<:Int},BoolVector,Int}; verbose::Bool=true, kwargs...)
    @assert DS isa DataSet || xdist(DS) isa InformationGeometry.Dirac
    Npoints(DS) < length(range) && throw("Length of given range unsuitable for DataSet.")
    verbose && !allunique(range) && @warn "Not all given indices unique!"
    points = range isa Int ? [range] : range
    X = WoundX(DS)[points] |> Unwind
    # Indices of all y-components belonging to the selected points
    yinds = [(i-1)*ydim(DS) + j for i in (1:Npoints(DS))[points] for j in 1:ydim(DS)]
    Y = ydata(DS)[yinds]
    Σ = ysigma(DS)
    Σ = Σ isa AbstractVector ? Σ[yinds] : Σ[yinds,yinds]
    DataSet(X,Y,Σ, (Int(length(X)/xdim(DS)),xdim(DS),ydim(DS)); xnames=Xnames(DS), ynames=Ynames(DS), name=name(DS), kwargs...)
end
function SubDataModel(DM::AbstractDataModel, range::Union{AbstractVector{<:Int},BoolVector}; SkipOptim::Bool=false, SkipTests=false, verbose::Bool=true, kwargs...)
    DataModel(SubDataSet(Data(DM), range; verbose, kwargs...), Predictor(DM), dPredictor(DM), MLE(DM), LogPrior(DM); verbose, SkipOptim, SkipTests)
end

Base.getindex(DS::AbstractDataSet, x) = SubDataSet(DS, x)
Base.firstindex(DS::AbstractDataSet) = 1
Base.lastindex(DS::AbstractDataSet) = Npoints(DS)

# Check if independent variables sorted
Base.issorted(DS::AbstractDataSet) = (@assert xdim(DS) == 1;    issorted(xdata(DS)))
Base.sort(DS::AbstractDataSet; rev::Bool=false, kwargs...) = (@assert xdim(DS)==1;    P=sortperm(xdata(DS); rev);    SubDataSet(DS, P; kwargs...))


Sparsify(DS::AbstractDataSet) = SubDataSet(DS, rand(Bool,Npoints(DS)))
Sparsify(DM::AbstractDataModel) = SubDataModel(DM, rand(Bool,Npoints(DM)))
