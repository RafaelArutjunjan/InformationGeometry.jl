
## Todo: also check via ForwardDiff whether error model as x / y dependence.
## Add optimized inplace methods and full matrix builder
function ErrorModelTester(inverrormodelraw::Function, testoutput)
    Inverrormodelraw, Inverrormodel = if testoutput isa AbstractVector
        inverrormodelraw, (x,y,c::AbstractVector)->Diagonal(inverrormodelraw(x,y,c)) # Wrap vector in Diagonal
    elseif testoutput isa Diagonal
        (x,y,c::AbstractVector)->inverrormodelraw(x,y,c).diag, inverrormodelraw # Unwrap Diagonal in raw model
    elseif testoutput isa Number || testoutput isa AbstractMatrix
        inverrormodelraw, inverrormodelraw # Do nothing
    else
        throw("Not implemented for error model output $testoutput of type $(typeof(testoutput)) yet.")
    end
    ## First output as vector, second as matrix
    Inverrormodelraw, Inverrormodel
end


"""
    GetPredKeep(T::AbstractVector{<:Number}, Ydata::AbstractMatrix{<:Number})
Returns minimal `Tstar = sort!(unique(T))` for evaluating predictions on, as well as vector `predkeep` such that
`Pred(Tstar)[predkeep] = Pred(T)`
By further masking `predkeep` with `datakeep`, missing values can be accounted for.
"""
function GetPredKeep(T::AbstractVector, Ydata::AbstractMatrix)
    @boundscheck @assert length(T) == size(Ydata,1)
    @assert !any(z->!any(x->!ismissing(x) && isfinite(x),z), eachrow(Ydata)) "Whole rows in ydata matrix missing, remove empty rows and corresponding times first."
    Ydim = size(Ydata,2);    RowIndices(row::Int) = (row-1)*Ydim+1:row*Ydim
    Tstar = sort!(unique(T))
    predkeep = reduce(vcat, [RowIndices(row) for row in Int.(indexin(T, Tstar))])
    Tstar, predkeep
end

using DerivableFunctionsBase: SymbolicPassthrough
function ErrorModelDependencies(DS::AbstractUnknownUncertaintyDataSet, errmodraw::Function=yinverrormodelraw(DS), ptest::AbstractVector=DS.testpy; verbose::Bool=true)
    ErrorModelDependencies(errmodraw, Xnames(DS), Ynames(DS), Symbol.(CreateSymbolNames(length(ptest))); verbose)
end
function ErrorModelDependencies(errmodraw::Function, Xnames::AbstractVector{<:StringOrSymb}, Ynames::AbstractVector{<:StringOrSymb}, Pnames::AbstractVector{<:StringOrSymb}; verbose::Bool=true)
    Xs = MakeSymbolicPars(Symbol.(Xnames));    Ys = MakeSymbolicPars(Symbol.(Ynames));    Ps = MakeSymbolicPars(Symbol.(Pnames))
    length(Xs) == 1 && (Xs = Xs[1]);    length(Ys) == 1 && (Ys = Ys[1])
    # [:derivative, :gradient, :jacobian, :hessian, :doublejacobian, :matrixjacobian]
    DerivType(Z::AbstractVector, P::AbstractVector) = :jacobian
    DerivType(Z::Number, P::AbstractVector) = :gradient
    DerivType(Z::Number, P::Number) = :derivative
    DerivType(Z::AbstractMatrix, P::AbstractVector) = :matrixjacobian
    try
        Z = errmodraw(Xs, Ys, Ps)
        Xdep = !all(isequal(zero(Num)), SymbolicPassthrough(Z, Xs, DerivType(Z, Xs)))
        Ydep = !all(isequal(zero(Num)), SymbolicPassthrough(Z, Ys, DerivType(Z, Ys)))
        Pdep = !all(isequal(zero(Num)), SymbolicPassthrough(Z, Ps, DerivType(Z, Ps)))
        (Xdep, Ydep, Pdep)
    catch E;
        verbose && println("ErrorModelDependencies: $E")
        (true, true, true)
    end
end


"""
    ProportionalInvErrorModelFixed(Ts::AbstractVector, YsigmaInvHalf::AbstractVector)
Creates error model which scales errors of known magnitude based on given x-values.
Allows one to estimate overall error to correct size while keeping relative weights between data points fixed.
Checks for equality between inputs `t` and given `Ts`.
"""
function ProportionalInvErrorModelFixed(Ts::AbstractVector, YsigmaInvHalf::AbstractVector)
    @assert length(Ts) == length(YsigmaInvHalf)
    @assert allunique(Ts)
    ExpScale(c::AbstractVector, YsigmaInvHalf::AbstractVector) = exp10.(-c) .* YsigmaInvHalf
    ExpScale(c::AbstractVector, YsigmaInvHalf::Number) = exp10(-c[1]) * YsigmaInvHalf
    function ScaledKnownErrors(x, y, c::AbstractVector)
        i = findfirst(isequal(x), Ts)
        isnothing(i) && throw("Given inputs x=$x not in recorded X=$Ts.")
        ExpScale(c, YsigmaInvHalf[i])
    end
end
ProportionalErrorModelFixed(Ts::AbstractVector, Ysigma::AbstractVector; kwargs...) = ProportionalInvErrorModelFixed(Ts, inv.(Ysigma); kwargs...)

# Also works when Ts slightly deviate from observed, i.e. not testing for exact equality
"""
    ProportionalInvErrorModelFixed(Ts::AbstractVector, YsigmaInvHalf::AbstractVector)
Creates error model which scales errors of known magnitude based on given x-values.
Allows one to estimate overall error to correct size while keeping relative weights between data points fixed.
Matches closest entry of given `Ts` to inputs `t`, i.e. does not test for exact equality.
"""
function ProportionalInvErrorModel(Ts::AbstractVector, YsigmaInvHalf::AbstractVector; MaxDiff::Real=MaxDiff=minimum(diff(sort(Ts))))
    @assert length(Ts) == length(YsigmaInvHalf)
    @assert allunique(Ts)
    ExpScale(c::AbstractVector, YsigmaInvHalf::AbstractVector) = exp10.(-c) .* YsigmaInvHalf
    ExpScale(c::AbstractVector, YsigmaInvHalf::Number) = exp10(-c[1]) * YsigmaInvHalf
    function ScaledKnownErrors(x, y, c::AbstractVector)
        f, i = findmin(t->abs(t-x), Ts)
        @assert f < MaxDiff "Error in proportional error model for: x=$x, Ts=$Ts."
        ExpScale(c, YsigmaInvHalf[i])
    end
end
ProportionalErrorModel(Ts::AbstractVector, Ysigma::AbstractVector; kwargs...) = ProportionalInvErrorModel(Ts, inv.(Ysigma); kwargs...)


"""
    DataSetUncertain(x::AbstractVector, y::AbstractVector, σ⁻¹::Function, c::AbstractVector; BesselCorrection::Bool=false)
    DataSetUncertain(x::AbstractVector, y::AbstractVector, σ⁻¹::Function, errorparamsplitter::Function, c::AbstractVector, dims::Tuple{Int,Int,Int}; BesselCorrection::Bool=false)
The `DataSetUncertain` type encodes data for which the size of the variance is unknown a-priori but whose error is specified via an error model of the form `σ(x, y_pred, c)` where `c` is a vector of error parameters.
This parametrized error model is subsequently used to estimate the standard deviations in the observations `y`.
!!! note
    To enhance performance, the implementation actually requires the specification of a *reciprocal* error model, i.e. a function `σ⁻¹(x, y_pred, c)`.
    If `ydim` is larger than one, the reciprocal error model should output a matrix, i.e. the cholesky decomposition `S` of the covariance `Σ` such that `Σ == S' * S`.

To construct a `DataSetUncertain`, one has to specify a vector of independent variables `x`, a vector of dependent variables `y`, a reciprocal error model `σ⁻¹(x, y_pred, c)` and an initial guess for the vector of error parameters `c`.
Optionally, an explicit `errorparamsplitter` function of the form `θ -> (modelparams, errorparams)` may be specified, which splits the parameters into a tuple of model parameters, which are subsequently forwarded into the model, and error parameters `c`, which are only passed to the reciprocal error model `σ⁻¹`.
!!! warning
    The parameters which are visible to the outside are processed by `errorparamsplitter` FIRST, before forwarding into the model, where `modelparams` might be further modified by embedding transformations.

# Examples:

In the simplest case, where all data points are mutually independent and have a single ``x``-component and a single ``y``-component each, a `DataSet` consisting of four points can be constructed via
```julia
DS = DataSetUncertain([1,2,3,4], [4,5,6.5,7.8], (x,y,c)->1/exp10(c[1]), [0.5])
```
!!! note
    It is generally advisable to exponentiate error parameters, since they are penalized poportional to `log(c)` in the normalization term of Gaussian likelihoods.
    A Bessel correction `sqrt((length(ydata(DS))-length(params))/length(ydata(DS)))` can be applied to the reciprocal error to account for the fact that the maximum likelihood estimator for the variance is biased via kwarg `BesselCorrection`.
"""
struct DataSetUncertain{BesselCorrection, Keep, X<:AbstractVector, Y<:AbstractVector, ER<:Function, SP<:Function, WXpred<:Union{Nothing, AbstractVector}} <: AbstractUnknownUncertaintyDataSet
    x::X
    y::Y
    dims::Tuple{Int,Int,Int} # Nxy
    inverrormodelraw::ER # 1/errormodel as Number, Vector or Matrix
    testout::Union{Number,<:AbstractVector,<:AbstractMatrix}
    inverrormodel::Function # 1./errormodel wrapped as AbstractMatrix, e.g. Diagonal
    testpy::AbstractVector{<:Number}
    errorparamsplitter::SP # θ -> (view(θ, MODEL), view(θ, ERRORMODEL))
    datakeep::Union{Nothing, AbstractVector{<:Bool}} ## falses correspond to locations of missing values
    predkeep::Union{Nothing, AbstractVector{<:Int}} ## Which ys to keep from EmbeddingMap evaluated at sparsified woundXpred to reconstruct ydata
    woundXpred::WXpred # sorted woundX with duplicates removed
    nerrorparameters::Int
    ErrorModelDependencies::Tuple{Bool,Bool,Bool}
    xnames::AbstractVector{Symbol}
    ynames::AbstractVector{Symbol}
    name::Symbol

    DataSetUncertain(DM::AbstractDataModel, args...; kwargs...) = DataSetUncertain(Data(DM), args...; kwargs...)
    DataSetUncertain(DS::AbstractDataSet, args...; kwargs...) = DataSetUncertain(WoundX(DS), WoundY(DS), args...; xnames=Xnames(DS), ynames=Ynames(DS), name=name(DS), kwargs...)
    function InformationGeometry.DataSetUncertain(DS::CompositeDataSet, args...; kwargs...)
        X, Y = ReconstructDataMatrices(DS)
        DataSetUncertain(X, Y, (size(Y,1), size(X,2), size(Y,2)), args...; xnames=Xnames(DS), ynames=Ynames(DS), name=name(DS), kwargs...)
    end
    function DataSetUncertain(X::AbstractArray, Y::AbstractArray, dims::Tuple{Int,Int,Int}=(size(X,1), ConsistentElDims(X), ConsistentElDims(Y)); verbose::Bool=true, kwargs...)
        verbose && @info "Assuming error model σ(x,y,c) = exp10.(c)"
        errmod = ydim(dims) == 1 ? ((x,y,c::AbstractVector)->exp10(-c[1])) : ((x,y,c::AbstractVector)->exp10.(-c))
        DataSetUncertain(Unwind(X), Unwind(Y), errmod, Fill(0.1,ydim(dims)), dims; verbose, kwargs...)
    end
    function DataSetUncertain(X::AbstractArray{<:Number}, Y::AbstractArray{<:Number}, inverrormodel::Function, testpy::AbstractVector; kwargs...)
        size(X,1) != size(Y,1) && throw("Inconsistent number of x-values and y-values given: $(size(X,1)) != $(size(Y,1)). Specify a tuple (Npoints, xdim, ydim) in the constructor.")
        DataSetUncertain(collect(eachrow(X)), collect(eachrow(Y)), inverrormodel, testpy; kwargs...)
    end
    function DataSetUncertain(X::AbstractDataFrame, Y::AbstractDataFrame, args...; xnames=names(X), ynames=names(Y), kwargs...)
        DataSetUncertain(collect.(eachrow(X)), collect.(eachrow(Y)), args...; xnames, ynames, kwargs...)
    end
    function DataSetUncertain(X::AbstractArray, Y::AbstractArray, inverrormodel::Function, testpy::AbstractVector; kwargs...)
        size(X,1) != size(Y,1) && throw("Inconsistent number of x-values and y-values given: $(size(X,1)) != $(size(Y,1)). Specify a tuple (Npoints, xdim, ydim) in the constructor.")
        DataSetUncertain(Unwind(X), Unwind(Y), inverrormodel, testpy, (size(X,1), ConsistentElDims(X), ConsistentElDims(Y)); kwargs...)
    end
    function DataSetUncertain(x::AbstractVector, y::AbstractVector, inverrormodel::Function, testpy::AbstractVector, dims::Tuple{Int,Int,Int}; verbose::Bool=true, kwargs...)
        verbose && @info "Assuming error parameters always given by last $(length(testpy)) parameters."
        DataSetUncertain(x, y, inverrormodel, DefaultErrorModelSplitter(length(testpy)), testpy, dims; verbose, kwargs...)
    end
    function DataSetUncertain(x::AbstractVector, y::AbstractVector, inverrormodel::Function, errorparamsplitter::Function, testpy::AbstractVector, dims::Tuple{Int,Int,Int}=(size(x,1), ConsistentElDims(x), ConsistentElDims(y));
                xnames::AbstractVector{<:StringOrSymb}=CreateSymbolNames(xdim(dims),"x"), ynames::AbstractVector{<:StringOrSymb}=CreateSymbolNames(ydim(dims),"y"), name::StringOrSymb=Symbol(), kwargs...)
        DataSetUncertain(Unwind(x), Unwind(y), dims, inverrormodel, errorparamsplitter, testpy, xnames, ynames, name; kwargs...)
    end
    function DataSetUncertain(x::AbstractVector, y::AbstractVector, dims::Tuple{Int,Int,Int}, inverrormodelraw::Function, errorparamsplitter::Function, testpy::AbstractVector,
                xnames::AbstractVector{<:StringOrSymb}=CreateSymbolNames(xdim(dims),"x"), ynames::AbstractVector{<:StringOrSymb}=CreateSymbolNames(ydim(dims),"y"), name::StringOrSymb=Symbol(); 
                nerrorparameters::Int=length(testpy), ErrorModelDependencies::Tuple{Bool,Bool,Bool}=(true, true, true), # ErrorModelDependencies(inverrormodelraw, xnames, ynames, CreateSymbolNames(length(testpy))), 
                datakeep::Union{Nothing,AbstractVector{<:Bool}}=map(z->!ismissing(z) && isfinite(z), y), predkeep::Union{Nothing,AbstractVector{<:Int}}=nothing, woundXpred::Union{Nothing,AbstractVector}=nothing, kwargs...)
        testout = inverrormodelraw(Windup(x, xdim(dims))[1], Windup(y, ydim(dims))[1], testpy)
        Inverrormodelraw, Inverrormodel = ErrorModelTester(inverrormodelraw, testout)

        WoundXpred, Keep = if !all(datakeep)
            if !isnothing(predkeep) && !isnothing(woundXpred)
                woundXpred, predkeep
            else
                sparseX, predkeepraw = GetPredKeep(x, transpose(reshape(y, ydim(dims), :)))
                sparseX, predkeepraw[datakeep]
            end
        else  woundXpred, predkeep  end
        DataSetUncertain(x, (!all(datakeep) ? y[datakeep] : y), dims, Inverrormodelraw, testout, Inverrormodel, testpy, errorparamsplitter, (!all(datakeep) ? datakeep : nothing), Keep, WoundXpred, 
                            nerrorparameters, ErrorModelDependencies, xnames, ynames, name; kwargs...)
    end
    ## Assume missings already removed and accounted for in keep and WoundX
    function DataSetUncertain(x::AbstractVector{<:Number}, y::AbstractVector{<:Number}, dims::Tuple{Int,Int,Int}, inverrormodelraw::Function, testout::Union{Number,<:AbstractVector,<:AbstractMatrix}, inverrormodel::Function, 
                testpy::AbstractVector, errorparamsplitter::Function, datakeep::Union{Nothing,AbstractVector{<:Bool}}, predkeep::Union{Nothing,AbstractVector{<:Int}}, woundXpred::Union{Nothing,AbstractVector}, 
                nerrorparameters::Int, ErrorModelDependencies::Tuple{Bool,Bool,Bool}, xnames::AbstractVector{<:StringOrSymb}, ynames::AbstractVector{<:StringOrSymb}, name::StringOrSymb=Symbol(); BesselCorrection::Bool=false, verbose::Bool=true)
        @assert all(x->(x > 0), dims) "Not all dims > 0: $dims."
        @assert Npoints(dims) == Int(length(x)/xdim(dims)) "Inconsistent input dimensions. Specify a tuple (Npoints, xdim, ydim) in the constructor."
        @assert length(xnames) == xdim(dims) && length(ynames) == ydim(dims)
        @assert !any(z->ismissing(z) || !isfinite(z), y)
        @assert (isnothing(datakeep) && isnothing(predkeep) && Npoints(dims) == Int(length(y)/ydim(dims))) || (!isnothing(datakeep) && !isnothing(predkeep) && length(y) == length(predkeep) && length(predkeep) ≤ ydim(dims)*Npoints(dims))

        # Check that inverrormodel either outputs Matrix for ydim > 1
        ydim(dims) == 1 && (@assert testout isa Number && testout > 0)
        ydim(dims) > 1 && @assert (testout isa AbstractVector && length(testout) == ydim(dims) && all(testout .> 0)) || (testout isa AbstractMatrix && size(testout,1) == size(testout,2) == ydim(dims) && det(testout) > 0)
        
        new{BesselCorrection, typeof(predkeep), typeof(x), typeof(y), typeof(inverrormodelraw), typeof(errorparamsplitter), typeof(woundXpred)}(x, y, dims, inverrormodelraw, testout, 
                        inverrormodel, testpy, errorparamsplitter, datakeep, predkeep, woundXpred, nerrorparameters, ErrorModelDependencies, Symbol.(xnames), Symbol.(ynames), Symbol(name))
    end
end

function (::Type{T})(DS::DataSetUncertain{B}; kwargs...) where T<:Number where B
    remake(DS; x=T.(xdata(DS)), y=T.(ydata(DS)), testpy=T.(DS.testpy), testout=T.(DS.testout), BesselCorrection=B, (!isnothing(DS.woundXpred) ? (;woundXpred=map(T, DS.woundXpred)) : (;))...,kwargs...)
end

# For SciMLBase.remake
DataSetUncertain(;
x::AbstractVector=[0.],
y::AbstractVector=[0.],
dims::Tuple{Int,Int,Int}=(1,1,1),
inverrormodelraw::Function=identity,
testout::Union{Number,<:AbstractVector,<:AbstractMatrix}=5,
inverrormodel::Function=identity, 
testpy::AbstractVector{<:Number}=[0.],
errorparamsplitter::Function=x->(x[1], x[2]),
datakeep::Union{Nothing,AbstractVector{<:Bool}}=nothing, 
predkeep::Union{Nothing,AbstractVector{<:Int}}=nothing,
woundXpred::Union{Nothing,AbstractVector}=nothing,
nerrorparameters::Int=length(testpy), 
ErrorModelDependencies::Tuple{Bool,Bool,Bool}=(true,true,true), 
xnames::AbstractVector{<:StringOrSymb}=[:x],
ynames::AbstractVector{<:StringOrSymb}=[:y],
BesselCorrection::Bool=false,
verbose::Bool=true,
name::StringOrSymb=Symbol()) = DataSetUncertain(x, y, dims, inverrormodelraw, testout, inverrormodel, testpy, errorparamsplitter, datakeep, predkeep, 
                            woundXpred, nerrorparameters, ErrorModelDependencies, xnames, ynames, name; BesselCorrection, verbose)

function DefaultErrorModelSplitter(n::Int)
    Splitter(θ::AbstractVector{<:Number}; kwargs...) = @views (θ[1:end-n], θ[end-n+1:end])
    Splitter(θ::ComponentVector{<:Number}; kwargs...) = (L=length(θ);    (θ[KeepIndex(1:L-n)], θ[KeepIndex(L-n+1:L)]))
end
Identity2Splitter = ((θ::AbstractVector{<:Number}; kwargs...) -> (θ, θ))

xdata(DS::DataSetUncertain) = DS.x
ydata(DS::DataSetUncertain) = DS.y
dims(DS::DataSetUncertain) = DS.dims
xnames(DS::DataSetUncertain) = Xnames(DS) .|> string
ynames(DS::DataSetUncertain) = Ynames(DS) .|> string
Xnames(DS::DataSetUncertain) = DS.xnames
Ynames(DS::DataSetUncertain) = DS.ynames
name(DS::DataSetUncertain) = DS.name

## More robust than Npoints * ydim for missing data
DataspaceDim(DS::DataSetUncertain) = length(ydata(DS))

xsigma(DS::DataSetUncertain, mle::AbstractVector=Float64[]) = Zeros(length(xdata(DS)))

HasXerror(DS::DataSetUncertain) = false

xerrormoddim(DS::DataSetUncertain) = 0
yerrormoddim(DS::DataSetUncertain) = length(DS.testpy)
errormoddim(DS::DataSetUncertain; kwargs...) = length(DS.testpy)


SplitErrorParams(DS::DataSetUncertain) = DS.errorparamsplitter

yinverrormodel(DS::DataSetUncertain) = DS.inverrormodel
yinverrormodelraw(DS::DataSetUncertain) = DS.inverrormodelraw

xerrorparams(DS::DataSetUncertain, mle::AbstractVector) = nothing
yerrorparams(DS::DataSetUncertain, mle::AbstractVector) = (SplitErrorParams(DS)(mle))[2]

HasBessel(DS::DataSetUncertain{T}) where T = T

HasMissingValues(CDS::DataSetUncertain{<:Any, <:AbstractVector}) = true
HasMissingValues(CDS::DataSetUncertain{<:Any, <:Nothing}) = false

NumberOfErrorParameters(DS::DataSetUncertain, mle::AbstractVector) = DS.nerrorparameters


## Map WoundY to WoundYmasked for DataSetUncertain, since the only reason to want to wind up is for predictions without missings
WoundY(DS::DataSetUncertain) = WoundYmasked(DS)

WoundYSigmaMasked(DS::DataSetUncertain{<:Any,<:Nothing}, testpy::AbstractVector=DS.testpy) = Windup(ysigma(DS, testpy), ydim(DS))
WoundYSigmaMasked(DS::DataSetUncertain{<:Any,<:AbstractVector}, testpy::AbstractVector=DS.testpy) = (YsigmaNan = ReconstructYdataSigmaMatrix(DS, testpy);    [view(YsigmaNan, i, :) for i in axes(YsigmaNan,1)])

WoundYmasked(DS::DataSetUncertain{<:Any,<:Nothing}) = Windup(ydata(DS), ydim(DS))
WoundYmasked(DS::DataSetUncertain{<:Any,<:AbstractVector}) = (Ynan = ReconstructDataMatrices(DS)[2];    [view(Ynan, i, :) for i in axes(Ynan,1)])


_TryVectorizeNoSqrt(X::AbstractVector{<:Number}) = X
_TryVectorizeNoSqrt(X::AbstractVector{<:AbstractArray}) = BlockMatrix(X) |> _TryVectorizeNoSqrt
_TryVectorizeNoSqrt(M::AbstractMatrix) = isdiag(M) ? Diagonal(M).diag : M
_TryVectorizeNoSqrt(D::DiagonalType) = D.diag

## Get submatrix specified via BitVector
MaskedSymmetricMatrix(M::AbstractMatrix, ::Nothing) = M
MaskedSymmetricMatrix(M::Diagonal, keep::AbstractVector) = Diagonal(view(M.diag,keep))
MaskedSymmetricMatrix(M::AbstractMatrix, keep::AbstractVector) = view(M, keep, keep)

## Subset which rows are kept
MaskedJacobian(J::AbstractMatrix, ::Nothing) = J
MaskedJacobian(J::AbstractMatrix, keep::AbstractVector) = view(J, keep, :)


function _ReconstructDataMatrix(Ydata::AbstractVector, datakeep::AbstractVector{<:Bool}, Ydim::Int)
    @assert sum(datakeep) == length(Ydata)
    Res = fill(NaN, length(datakeep));    k = 1
    for i in eachindex(Res)
        datakeep[i] && (Res[i] = Ydata[k];    k += 1)
    end;    _ReconstructDataMatrix(Res, nothing, Ydim)
end
_ReconstructDataMatrix(Ydata::AbstractVector, ::Nothing, Ydim::Int) = transpose(reshape(Ydata, Ydim, :))

## Returns Xmatrix, Ymatrix
ReconstructDataMatrices(DSU::DataSetUncertain) = _ReconstructDataMatrix(xdata(DSU), nothing, xdim(DSU)), _ReconstructDataMatrix(ydata(DSU), DSU.datakeep, ydim(DSU))

ReconstructYdataSigmaMatrix(DSU::DataSetUncertain, testpy::AbstractVector=DSU.testpy, Ysig=ysigma(DSU,testpy)) = _ReconstructDataMatrix(Ysig, DSU.datakeep, ydim(DSU))


# using non-raw out-of-place version of error model here
function _InvCov(inverrmod::Function, errorparams::AbstractVector, woundX::AbstractVector, woundY::AbstractVector, testout=nothing)
    ErrorPrediction = (x,y) -> (S=inverrmod(x,y,errorparams);      S' * S) ## inplace-ify this step
    map(ErrorPrediction, woundX, woundY) |> BlockMatrix
end


# using raw in-place version of error model here
function _InvCov!(Σ⁻¹::AbstractVector, inverrmod!::Function, errorparams::AbstractVector, woundX::AbstractVector, woundY::AbstractVector, testout::AbstractVector=woundY[1])
    # @boundscheck @assert length(woundX) == length(woundY)
    # @boundscheck @assert length(Σ⁻¹) == length(woundY)*length(woundY[1])
    for (i,Σ⁻¹chunk) in enumerate(Iterators.partition(Σ⁻¹, length(woundY[1])))
        inverrmod!(Σ⁻¹chunk, woundX[i], woundY[i], errorparams)
    end
    Σ⁻¹ .*= Σ⁻¹;    Diagonal(Σ⁻¹)
end


## Bessel correction should only be applied in likelihood for correct weighting, not in ysigma and YInvCov

# Uncertainty must be constructed around prediction!
function ysigma(DS::DataSetUncertain{BesselCorrection,Nothing}, c::AbstractVector{<:Number}=DS.testpy; verbose::Bool=true) where BesselCorrection
    C = if length(c) != length(DS.testpy)
        verbose && @warn "ysigma: Given parameters not of expected length - expected $(length(DS.testpy)) got $(length(c)). Only pass error params!"
        (SplitErrorParams(DS)(c))[end]
    else
        verbose && c === DS.testpy && @warn "ysigma: Cheating by not constructing uncertainty around given prediction."
        c
    end;    _ysigma_internal(DS, C, WoundX(DS), WoundY(DS), yinverrormodel(DS))
end

function yInvCov(DS::DataSetUncertain{BesselCorrection,Nothing}, c::AbstractVector{<:Number}=DS.testpy; verbose::Bool=true) where BesselCorrection
    C = if length(c) != length(DS.testpy)
        verbose && @warn "yInvCov: Given parameters not of expected length - expected $(length(DS.testpy)) got $(length(c)). Only pass error params."
        (SplitErrorParams(DS)(c))[end]
    else
        verbose && c === DS.testpy && @warn "yInvCov: Cheating by not constructing uncertainty around given prediction."
        c
    end;    _yInvCov_internal(DS, C, WoundX(DS), WoundY(DS), yinverrormodel(DS))
end
    

## Masked versions for missing data
function ysigma(DS::DataSetUncertain{BesselCorrection,Keep}, c::AbstractVector{<:Number}=DS.testpy; verbose::Bool=true) where {BesselCorrection,Keep}
    C = if length(c) != length(DS.testpy)
        verbose && @warn "ysigma: Given parameters not of expected length - expected $(length(DS.testpy)) got $(length(c)). Only pass error params!"
        (SplitErrorParams(DS)(c))[end]
    else
        verbose && c === DS.testpy && @warn "ysigma: Cheating by not constructing uncertainty around given prediction."
        c
    end;    _ysigma_internal(DS, C, WoundX(DS), WoundYmasked(DS), yinverrormodel(DS))
end

function yInvCov(DS::DataSetUncertain{BesselCorrection,Keep}, c::AbstractVector{<:Number}=DS.testpy; verbose::Bool=true) where {BesselCorrection,Keep}
    C = if length(c) != length(DS.testpy)
        verbose && @warn "yInvCov: Given parameters not of expected length - expected $(length(DS.testpy)) got $(length(c)). Only pass error params."
        (SplitErrorParams(DS)(c))[end]
    else
        verbose && c === DS.testpy && @warn "yInvCov: Cheating by not constructing uncertainty around given prediction."
        c
    end;    _yInvCov_internal(DS, C, WoundX(DS), WoundY(DS), yinverrormodel(DS))
end


function _ysigma_internal(DS::DataSetUncertain{BesselCorrection,Nothing}, C::AbstractVector{<:Number}, woundX::AbstractVector=WoundX(DS), 
                        woundY::AbstractVector=WoundY(DS), errmod::Function=yinverrormodel(DS)) where BesselCorrection
    map((x,y)->inv(errmod(x,y,C)), woundX, woundY) |> _TryVectorizeNoSqrt
end
function _yInvCov_internal(DS::DataSetUncertain{BesselCorrection,Nothing}, C::AbstractVector{<:Number}, woundX::AbstractVector=WoundX(DS), 
                        woundY::AbstractVector=WoundY(DS), errmod::Function=yinverrormodel(DS)) where BesselCorrection
    _InvCov(errmod, C, woundX, woundY, DS.testout)
end
function _ysigma_internal(DS::DataSetUncertain{BesselCorrection,Keep}, C::AbstractVector{<:Number}, woundX::AbstractVector=WoundX(DS), 
                        woundY::AbstractVector=WoundYmasked(DS), errmod::Function=yinverrormodel(DS)) where {BesselCorrection,Keep}
    try
        map((x,y)->inv(errmod(x,y,C)), woundX, woundY) |> _TryVectorizeNoSqrt |> x->view(x, DS.datakeep)
    catch E;
        verbose && println(E)
        Fill(NaN, length(ydata(DS)))
    end
end
function _yInvCov_internal(DS::DataSetUncertain{BesselCorrection,Keep}, C::AbstractVector{<:Number}, woundX::AbstractVector=WoundX(DS), 
                        woundY::AbstractVector=WoundYmasked(DS), errmod::Function=yinverrormodel(DS)) where {BesselCorrection,Keep}
    try
        MaskedSymmetricMatrix(_InvCov(errmod, C, woundX, woundY, DS.testout), DS.datakeep)
    catch E;
        verbose && println(E)
        Diagonal(Fill(NaN, length(ydata(DS))))
    end
end


function EmbeddingMap(DSU::DataSetUncertain{<:Any,<:AbstractVector}, model::ModelOrFunction, θ::AbstractVector{<:Number}, woundX::AbstractVector=WoundX(DSU); kwargs...)
    EmbeddingMap(Val(:Masked), model, θ, woundX, DSU.datakeep; kwargs...)
end
function EmbeddingMatrix(DSU::DataSetUncertain{<:Any,<:AbstractVector}, dmodel::ModelOrFunction, θ::AbstractVector{<:Number}, woundX::AbstractVector=WoundX(DSU); kwargs...)
    EmbeddingMatrix(Val(:Masked), dmodel, θ, woundX, DSU.datakeep; kwargs...)
end


function _EvalWoundsLogLikelihood(woundYpred::AbstractVector{<:AbstractVector{T}}, woundInvσ::AbstractVector{<:AbstractMatrix}, woundY::AbstractVector{<:AbstractVector}) where T<:Number
    Res::T = -(length(woundY)*length(woundY[1]))*log(2T(π))
    @inbounds for i in eachindex(woundY)
        Res += 2logdet(woundInvσ[i])
        # Could use loop to avoid intermediate allocation of Matrix-Vector product but also cannot exploit multiplication of specialized matrix types anymore
        Res -= sum(abs2, woundInvσ[i] * (woundY[i] - woundYpred[i]))
    end;    Res *= 0.5;    Res
end
function _EvalWoundsLogLikelihood(woundYpred::AbstractVector{<:AbstractVector{T}}, woundInvσ::AbstractVector{<:AbstractVector}, woundY::AbstractVector{<:AbstractVector}) where T<:Number
    Res::T = -(length(woundY)*length(woundY[1]))*log(2T(π))
    @inbounds for i in eachindex(woundY)
        d = woundInvσ[i];    ypred = woundYpred[i];    ydat = woundY[i]
        @inbounds for k in eachindex(d)
            Res += 2log(d[k]) - abs2(d[k]*(ydat[k] - ypred[k]))
        end
    end;    Res *= 0.5;    Res
end
function _EvalWoundsLogLikelihood(woundYpred::AbstractVector{T}, woundInvσ::AbstractVector{<:Number}, woundY::AbstractVector{<:Number}) where T<:Number
    Res::T = -(length(woundY)*length(woundY[1]))*log(2T(π))
    @inbounds for i in eachindex(woundY)
        Res += 2log(woundInvσ[i]) - abs2(woundInvσ[i]*(woundY[i] - woundYpred[i]))
    end;    Res *= 0.5;    Res
end


function _loglikelihood(DS::DataSetUncertain{BesselCorrection,Nothing}, model::ModelOrFunction, θ::AbstractVector{T}; dof::Int=DOF(DS, θ), kwargs...)::T where T<:Number where BesselCorrection
    Splitter = SplitErrorParams(DS);    normalparams, errorparams = Splitter(θ);    yinverrmodraw = yinverrormodelraw(DS)
    woundYpred = Windup(EmbeddingMap(DS, model, normalparams; kwargs...), ydim(DS))
    Bessel = BesselCorrection ? sqrt((length(ydata(DS))-dof)/(length(ydata(DS)))) : one(T)
    woundY = WoundY(DS);    woundX = WoundX(DS)
    woundInvσ = map((x,y)->Bessel .* yinverrmodraw(x,y,errorparams), woundX, woundYpred)
    _EvalWoundsLogLikelihood(woundYpred, woundInvσ, woundY)
end

### Missing data
function _loglikelihood(DS::DataSetUncertain{BesselCorrection,Keep}, model::ModelOrFunction, θ::AbstractVector{T}; dof::Int=DOF(DS, θ), kwargs...)::T where T<:Number where {BesselCorrection,Keep}
    Splitter = SplitErrorParams(DS);    normalparams, errorparams = Splitter(θ);    yinverrmodraw = yinverrormodelraw(DS) ### raw here
    yPredSparse = EmbeddingMap(Val(true), model, normalparams, DS.woundXpred; kwargs...)
    woundYpredSparse = Windup(yPredSparse, ydim(DS))
    Bessel = BesselCorrection ? sqrt((length(ydata(DS))-dof)/(length(ydata(DS)))) : one(T)
    # Reallocation in BlockMatrix is limiting step for performance of matrix error models!
    # Could probably decrease by rewriting _Eval for Vector{Vector} and Vector{Matrix}
    InvσSparse = map((x,y)->Bessel .* yinverrmodraw(x,y,errorparams), DS.woundXpred, woundYpredSparse) |> BlockMatrix
    InvσSparseKeep = if InvσSparse isa Diagonal
        (@view InvσSparse.diag[DS.predkeep])
    else
        MaskedSymmetricMatrix(InvσSparse, DS.predkeep)
    end
    
    @inline function _Eval(Ypred, Invσ::AbstractVector, Ydat)
        @assert length(Ydat) == length(Ypred) == length(Invσ)
        Res::T = -length(Ydat)*log(2T(π))
        @inbounds for i in eachindex(Ydat)
            Res += 2log(Invσ[i]) - abs2(Invσ[i] * (Ydat[i] - Ypred[i]))
        end;    Res *= 0.5;    Res
    end
    @inline function _Eval(Ypred, Invσ::AbstractMatrix, Ydat)
        @assert length(Ydat) == length(Ypred) == size(Invσ,1) == size(Invσ,2)
        Res::T = -length(Ydat)*log(2T(π)) + 2logdet(Invσ)
        # Res -= sum(abs2, Invσ * (Ydat .- Ypred))
        ## Accumulate each component of Invσ * residual before squaring to retain all cross-terms
        @inbounds for j in eachindex(Ydat)
            z = zero(T)
            @inbounds for i in eachindex(Ydat)
                z += Invσ[j,i] * (Ydat[i] - Ypred[i])
            end
            Res -= abs2(z)
        end;    Res *= 0.5;    Res
    end;    _Eval((@view yPredSparse[DS.predkeep]), InvσSparseKeep, ydata(DS))
end

# Requires _Score !!!

# Build dedicated method for constructing full cholesky matrix from given error model and add to struct.

# AutoMetric SIGNIFICANTLY more performant for large datasets since orders of magnitude less allocations
function _FisherMetric(DS::DataSetUncertain{BesselCorrection}, model::ModelOrFunction, dmodel::ModelOrFunction, θ::AbstractVector{T}; ADmode::Val=Val(:ForwardDiff), kwargs...) where T<:Number where BesselCorrection
    Splitter = SplitErrorParams(DS);    normalparams, errorparams = Splitter(θ);    yinverrmod = yinverrormodel(DS);    yinverrmodraw = yinverrormodelraw(DS)
    woundX = WoundX(DS)
    woundYpred = Windup(EmbeddingMap(Val(true), model, normalparams, woundX), ydim(DS))
    Bessel = BesselCorrection ? sqrt((length(ydata(DS))-DOF(DS, θ))/(length(ydata(DS)))) : one(T)
    woundInvσ = map((x,y)->Bessel .* yinverrmod(x,y,errorparams), woundX, woundYpred)
    Σneghalf = MaskedSymmetricMatrix(BlockMatrix(woundInvσ), DS.datakeep)

    NormalParamJac = SplitterJacNormalParams(DS)(θ)
    SJ = (Σneghalf * MaskedJacobian(EmbeddingMatrix(Val(true), dmodel, normalparams, woundX), DS.datakeep)) * NormalParamJac
    F_m = transpose(SJ) * SJ

    Σposhalf = inv(Σneghalf)
    ΣneghalfJac = if Σneghalf isa Diagonal
        function InvSqrtCovFromFullDiagonal(θ::AbstractVector)
            normalparams, errorparams = Splitter(θ)
            Res = reduce(vcat, map((x,y)->Bessel .* yinverrmodraw(x,y,errorparams), woundX, Windup(EmbeddingMap(Val(true), model, normalparams, woundX), ydim(DS))))
            isnothing(DS.datakeep) ? Res : view(Res,DS.datakeep)
        end
        GetJac(ADmode, InvSqrtCovFromFullDiagonal, length(θ))(θ)
    else
        function InvSqrtCovFromFull(θ::AbstractVector)
            normalparams, errorparams = Splitter(θ)
            MaskedSymmetricMatrix(BlockMatrix(map((x,y)->Bessel .* yinverrmod(x,y,errorparams), woundX, Windup(EmbeddingMap(Val(true), model, normalparams, woundX), ydim(DS)))), DS.datakeep)
        end
        GetMatrixJac(ADmode, InvSqrtCovFromFull, length(θ), size(Σposhalf))(θ)
    end

    @inline AddCovarianceContribution!(F_m::AbstractMatrix, Σposhalf::AbstractMatrix, ΣneghalfJac::AbstractArray{<:Number,3}) = @tullio F_m[i,j] += 2 * Σposhalf[a,b] * ΣneghalfJac[b,c,i] * Σposhalf[c,d] * ΣneghalfJac[d,a,j]
    @inline function AddCovarianceContribution!(F_m::AbstractMatrix, Σposhalf::Diagonal, ΣneghalfJac::AbstractMatrix) # (N × θ) in diagonal case
        s = Σposhalf.diag;  @tullio F_m[i,j] += 2 * s[a]^2 * ΣneghalfJac[a,i] * ΣneghalfJac[a,j]    # F_m .+= 2 .* (ΣneghalfJac' * Diagonal(s.^2) * ΣneghalfJac)
    end
    AddCovarianceContribution!(F_m, Σposhalf, ΣneghalfJac)
    F_m
end

# function _Score(DSE::DataSetExact, model::ModelOrFunction, dmodel::ModelOrFunction, θ::AbstractVector{<:Number}, ADmode::Val{false}; kwargs...)
#     transpose(EmbeddingMatrix(DSE,dmodel,θ; kwargs...)) * gradlogpdf(ydist(DSE), EmbeddingMap(DSE,model,θ; kwargs...))
# end
