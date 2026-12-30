

function _TestOut(model::Function, startp::AbstractVector, xlen::Int; inplace::Bool=isinplacemodel(model), max::Int=100)
    if !inplace
        model((xlen < 2 ? rand() : rand(xlen)), startp)
    else
        Res = fill(-Inf, max);    xvec = rand(xlen);    xscalar = xlen == 1 ? rand() : xvec;    ind = nothing
        ExpectedFallback = "_TestOut: Could not infer unique output length. Maybe model broadcasts to always fill entire output?"
        ind = try
            fill!(Res, -Inf);    model(Res, xvec, startp);    ind = findfirst(isinf, Res)
            if isnothing(ind) && xlen == 1
                fill!(Res, -Inf)
                model(Res, xscalar, startp)
                ind = findfirst(isinf, Res)
            end
            isnothing(ind) && error(ExpectedFallback)
            ind
        catch E;
            IsExpectedFallback = E isa ErrorException && E.msg == ExpectedFallback
            !IsExpectedFallback && @warn "Got error $E during attempted evaluation of model."
            ResInd = nothing
            for i in 1:max
                try (model(Res[1:i], xvec, startp);  ResInd=i+1) catch; end
                isnothing(ResInd) && xlen == 1 && (try (model(Res[1:i], xscalar, startp);  ResInd=i+1) catch; end)
                !isnothing(ResInd) && break
            end
            if isnothing(ResInd)
                # model output scalar?
                try
                    res = zero(eltype(startp));    model(res, xvec, startp);    return res
                catch E2;
                    if xlen == 1
                        try
                            res = zero(eltype(startp));    model(res, xscalar, startp);    return res
                        catch E3; @warn "Got error $E3 in attempt to get scalar output." end
                    else @warn "Got error $E2 in attempt to get scalar output." end
                end
            end;    ResInd
        end
        isnothing(ind) && throw("Could not determine model output size. Consider providing tuple (xdim, ydim, pdim).")
        Res[1:(ind-1)]
    end
end
function CheckIfIsCustom(model::Function, startp::AbstractVector, xyp::Tuple, IsInplace::Bool)
    woundX = Windup(collect(1:2xyp[1]) .+ 0.1 .* rand(2xyp[1]), xyp[1])
    if !IsInplace
        try   length(model(woundX, startp)) == 2xyp[2]   catch;  false   end
    else
        Res = fill(-Inf, 2xyp[2])
        try   model(Res, woundX, startp);   !any(isinf, Res)    catch; false  end
    end
end

# Catch in-place models which only rebind `y = ...` and thus never store their predictions.
function _CheckWritesOutput(model!::Function, startp::AbstractVector, xyp::Tuple{Int,Int,Int})
    marker = -1.2345678912345e300
    for x in (xyp[1] == 1 ? (0.5, [0.5]) : (fill(0.5, xyp[1]),))
        Y = fill(marker, max(1, xyp[2]))
        try   model!(Y, x, startp)   catch;  continue   end
        all(==(marker), Y) && throw(ArgumentError("In-place model (y,x,θ) never writes to y. Use `y .= ...` or `y[i] = ...` instead of `y = ...`, which only rebinds the local variable."))
        return nothing
    end
end

function ConstructModelxyp(model::Function; max::Int=MaxArgLen)
    xp = GetArgSize(model; max)
    (xp[1], length(_TestOut(model, GetStartP(xp[2]), xp[1])), xp[2])
end

# Callback triggers when Boundaries is `true`.
"""
    ModelMap(Map::Function, InDomain::Union{Nothing,Function}, Domain::HyperCube; startp::AbstractVector, pnames::AbstractVector{Symbol}, inplace::Bool)
    ModelMap(Map::Function, InDomain::Function, xyp::Tuple{Int,Int,Int}; kwargs...)
A container which stores additional information about a model map, in particular its domain of validity.
`Map` is the actual map `(x,θ) -> model(x,θ)`. `Domain` is a `HyperCube` which allows one to roughly specify the ranges of the various parameters.
For more complicated boundary constraints, a function `InDomain(θ)` can be specified, for which all outputted components should be .≥ 0 on the valid parameter domain.
Alternatively, `InDomain` may also be a bool-valued function, evaluating to `true` in admissible parts of the parameter domain.

!!! note
    A suitable starting parameter configuration can be passed to the ModelMap via the `startp` kwarg.
"""
struct ModelMap{Inplace, Custom, FuncType<:Function}
    Map::FuncType
    InDomain::Union{Nothing,Function}
    Domain::Cuboid
    xyp::Tuple{Int,Int,Int}
    pnames::AbstractVector{Symbol}
    inplace::Val
    CustomEmbedding::Val
    name::Symbol
    Meta
    SymbolicCache
    # Given: Bool-valued domain function
    ModelMap(model::Function, InDomain::Function, xyp::Tuple{Int,Int,Int}; kwargs...) = ModelMap(model, InDomain, nothing, xyp; kwargs...)
    # Given: HyperCube
    function ModelMap(model::Function, Domain::Cuboid, xyp::Union{Tuple{Int,Int,Int},Bool}=false; kwargs...)
        xyp isa Bool ? ModelMap(model, nothing, Domain; kwargs...) : ModelMap(model, nothing, Domain, xyp; kwargs...)
    end
    # Given: xyp
    ModelMap(model::Function, xyp::Tuple{Int,Int,Int}; kwargs...) = ModelMap(model, nothing, nothing, xyp; kwargs...)
    # Given: Function only (potentially) -> Find xyp
    function ModelMap(model::Function, InDomain::Union{Nothing,Function}=nothing, Domain::Union{Cuboid,Nothing}=nothing; 
                            startp::Union{Nothing,AbstractVector{<:Number}}=nothing, kwargs...)
        ModelMap(model, !isnothing(startp) ? startp : (isnothing(Domain) ? GetStartP(GetArgSize(model)[2]) : ElaborateGetStartP(Domain, InDomain)), InDomain, Domain; kwargs...)
    end
    function ModelMap(model::Function, startp::AbstractVector{<:Number}, InDomain::Union{Nothing,Function}=nothing, Domain::Union{Cuboid,Nothing}=nothing; inplace::Bool=isinplacemodel(model), kwargs...)
        xlen = try 
            inplace ? GetArgLength((Res,x)->model(Res,x,startp); max=MaxArgLen) : GetArgLength(x->model(x,startp); max=MaxArgLen)
        catch;
            throw("Given model function errored while attempting to automatically infer input size. Make sure the model function is well-defined and consider passing a suitable starting configuration for the parameters via the `startp` kwarg.")
        end
        testout = _TestOut(model, startp, xlen; inplace)
        ModelMap(model, InDomain, Domain, (xlen, size(testout,1), length(startp)); inplace, startp=startp, kwargs...)
    end
    function ModelMap(model::Function, InDomain::Union{Nothing,Function}, Domain::Union{Cuboid,Nothing}, xyp::Tuple{Int,Int,Int}; name::StringOrSymb=Symbol(), Meta=nothing, 
                            startp::AbstractVector{<:Number}=isnothing(Domain) ? GetStartP(xyp[3]) : ElaborateGetStartP(Domain, InDomain), pnames::AbstractVector{<:StringOrSymb}=GetParameterNames(startp),
                            inplace::Bool=isinplacemodel(model), IsCustom::Bool=CheckIfIsCustom(model, startp, xyp, inplace), TrySymbolic::Bool=true, SymbolicCache=(TrySymbolic ? ToExpr(model, xyp) : nothing), kwargs...)
        inplace && _CheckWritesOutput(model, startp, xyp)
        ModelMap(model, InDomain, Domain, xyp, pnames, Val(inplace), Val(IsCustom), name, Meta, SymbolicCache; kwargs...)
    end
    "Construct new ModelMap from function `F` with data from `M`."
    # ModelMap(F::Function, M::ModelMap; inplace::Bool=isinplacemodel(M)) = ModelMap(F, InDomain(M), Domain(M), M.xyp, M.pnames, Val(inplace), M.CustomEmbedding, name(M), M.Meta)
    ModelMap(F::Function, M::ModelMap; inplace::Bool=isinplacemodel(M), IsCustom::Bool=iscustommodel(M), kwargs...) = remake(M; Map=F, inplace=Val(inplace), CustomEmbedding=Val(IsCustom), kwargs...)

    function ModelMap(Map::Function, InDomain::Union{Nothing,Function}, Domain::Union{Cuboid,Nothing}, xyp::Tuple{Int,Int,Int},
                        pnames::AbstractVector{<:StringOrSymb}, inplace::Val, CustomEmbedding::Val, name::StringOrSymb=Symbol(), Meta=nothing, symbolicCache=nothing; SymbolicCache=symbolicCache, SkipTests::Bool=false)
        if !SkipTests
            @assert allunique(pnames) "Parameter names must be unique within a model, got $pnames."
            isnothing(Domain) ? (Domain = FullDomain(xyp[3], Inf)) : (@assert length(Domain) == xyp[3] "Given Domain Hypercube $Domain does not fit inferred number of parameters $(xyp[3]).")
            InDomain isa Function && (@assert InDomain(Center(Domain)) isa Number "InDomain function must yield a scalar value, got $(typeof(InDomain(Center(Domain)))) at $(Center(Domain)).")
        end
        new{ValToBool(inplace), ValToBool(CustomEmbedding), typeof(Map)}(Map, InDomain, Domain, xyp, Symbol.(pnames), inplace, CustomEmbedding, Symbol(name), Meta, SymbolicCache)
    end
end
(M::ModelMap{false})(x, θ::AbstractVector{<:Number}; kwargs...) = M.Map(x, θ; kwargs...)
(M::ModelMap{true})(y, x, θ::AbstractVector{<:Number}; kwargs...) = M.Map(y, x, θ; kwargs...)

(M::ModelMap{false})(y, x, θ::AbstractVector{<:Number}; kwargs...) = copyto!(y, M.Map(x, θ; kwargs...))
function (M::ModelMap{true})(x, θ::AbstractVector{T}; kwargs...) where T<:Number
    try
        Res=Vector{T}(undef, M.xyp[2]);   M.Map(Res, x, θ; kwargs...);    Res
    catch
        Res=Matrix{T}(undef, M.xyp[2], M.xyp[3]);   M.Map(Res, x, θ; kwargs...);    Res
    end
end
const ModelOrFunction = Union{Function,ModelMap}


# For SciMLBase.remake
ModelMap(;
Map::Function=x->Inf,
InDomain::Union{Nothing,Function}=nothing,
Domain::Union{Cuboid,Nothing}=nothing,
xyp::Tuple{Int,Int,Int}=(1,1,1),
pnames::AbstractVector{<:StringOrSymb}=[:θ],
inplace::Val=Val(true),
CustomEmbedding::Val=Val(true),
name::Symbol=Symbol(),
SymbolicCache=nothing,
Meta=nothing, kwargs...) = ModelMap(Map, InDomain, Domain, xyp, pnames, inplace, CustomEmbedding, name, Meta, SymbolicCache; kwargs...)


function (::Type{T})(M::ModelMap; kwargs...) where T<:Number
    isnothing(Domain(M)) ? M : remake(M; Domain=T(Domain(M)), kwargs...)
end


function InformNames(M::ModelMap, pnames::AbstractVector{<:StringOrSymb})
    @assert length(pnames) == M.xyp[3]
    ModelMap(M.Map, InDomain(M), Domain(M), M.xyp, Symbol.(pnames), M.inplace, M.CustomEmbedding, name(M), M.Meta)
end


pnames(M::ModelMap) = M.pnames .|> string
Pnames(M::ModelMap) = M.pnames
name(M::ModelMap) = M.name
name(F::Function) = Symbol()
Domain(M::ModelMap) = M.Domain
Domain(arg) = throw("$arg does not have a Domain.")
InDomain(M::ModelMap) = M.InDomain
InDomain(arg) = throw("$arg does not have an InDomain function.")

iscustommodel(M::ModelMap) = ValToBool(M.CustomEmbedding)
iscustommodel(F::Function) = false

isinplacemodel(M::ModelMap) = ValToBool(M.inplace)
isinplacemodel(F::Function) = MaximalNumberOfArguments(F) == 3
isinplacemodel(DM::AbstractDataModel) = isinplacemodel(Predictor(DM))

IsInDomain(DM::AbstractDataModel) = IsInDomain(Predictor(DM))
IsInDomain(F::Function) = θ::AbstractVector -> true

IsInDomain(DM::AbstractDataModel, θ::AbstractVector) = IsInDomain(Predictor(DM), θ)
IsInDomain(F::Function, θ::AbstractVector) = true

IsInDomain(M::ModelMap) = θ::AbstractVector -> IsInDomain(M, θ)
IsInDomain(M::ModelMap, θ::AbstractVector) = _IsInDomain(InDomain(M), Domain(M), θ)
_IsInDomain(InDomain::Union{Nothing,Function}, Domain::Union{Nothing,Cuboid}, θ::AbstractVector) = (_TestInDomain(InDomain, θ) && _TestDomain(Domain, θ))

# Eval InDomain function
_TestInDomain(::Nothing, θ::AbstractVector) = true
_TestInDomain(InDomain::Function, θ::AbstractVector) = all(InDomain(θ) .≥ 0)
# Eval Domain HyperCube
_TestDomain(::Nothing, θ::AbstractVector) = true       # Excluded
_TestDomain(Domain::Cuboid, θ::AbstractVector) = θ ∈ Domain


MakeCustom(F::Function, Domain::Union{Bool,Nothing}=nothing; startp=nothing, kwargs...) = MakeCustom(ModelMap(F; startp); kwargs...)
MakeCustom(F::Function, Domain::Cuboid; startp=nothing, kwargs...) = MakeCustom(ModelMap(F, Domain; startp); kwargs...)
function MakeCustom(M::ModelMap; Meta=M.Meta, verbose::Bool=true)
    if iscustommodel(M)
        verbose && @warn "MakeCustom: Given Map already uses custom embedding."
        return remake(M; Meta)
    else
        return ModelMap(M.Map, InDomain(M), Domain(M), M.xyp, M.pnames, M.inplace, Val(true), name(M), Meta)
    end
end
function MakeNonCustom(M::ModelMap; Meta=M.Meta, verbose::Bool=true)
    if !iscustommodel(M)
        verbose && @warn "MakeNonCustom: Given Map already using non-custom embedding."
        return remake(M; Meta)
    else
        return ModelMap(M.Map, InDomain(M), Domain(M), M.xyp, M.pnames, M.inplace, Val(false), name(M), Meta)
    end
end


function ModelMap(F::Nothing, M::ModelMap)
    @warn "ModelMap: Got Nothing instead of Function to build new ModelMap."
    nothing
end

const subscriptnumberdict = Dict(string.(0:9) .=> ["₀","₁","₂","₃","₄","₅","₆","₇","₈","₉"])
function CreateSymbolNames(n::Int, base::AbstractString="θ")
    n == 1 && return [base]
    base .* [prod(get(subscriptnumberdict, string(x), "Q") for x in string(digit)) for digit in 1:n]
end
CreateSymbolNames(n::Int, base::Symbol) = CreateSymbolNames(n, string(base)) .|> Symbol

## Read names from ComponentArrays
function GetNamesSymb(@nospecialize p::ComponentArray)
    GetVal(X::Val{T}) where T = T
    GetVal.(collect(valkeys(p)))
end
GetNamesSymb(p::Array{<:Number}) = length(p) > 1 ? Symbol.(1:length(p)) : [Symbol()]
# No error for ReshapedArray{...,...,SubArray}
GetNamesSymb(@nospecialize p::Base.ReshapedArray) = length(p) > 1 ? Symbol.(1:length(p)) : [Symbol()]
GetNamesSymb(p::Base.SubArray{A, B, Vector{C}}) where {A,B,C} = length(p) > 1 ? Symbol.(1:length(p)) : [Symbol()]
function GetNamesSymb(p::AbstractArray{<:Number})
    @warn "Do not know how to read parameter names of $(typeof(p)), treating as type 'Array'."
    GetNamesSymb(convert(Array,p))
end

# Always output String.
GetNamesRecursive(p) = string.(GetNamesSymb(p))
function GetNamesRecursive(@nospecialize p_NN::ComponentVector)
    S = GetNamesSymb(p_NN)
    OuterNames = string.(S)
    length(OuterNames) == length(p_NN) && return OuterNames
    InnerS = map(s->GetNamesRecursive(getproperty(p_NN,s)), S)
    InnerNames = [string.(s) for s in InnerS]
    Res = String[]
    for i in eachindex(OuterNames)
        if length(InnerNames[i]) > 1
            for j in eachindex(InnerNames[i])
                push!(Res, OuterNames[i] * "_" * InnerNames[i][j])
                # push!(Res, OuterNames[i] * "(" * InnerNames[i][j] * ")")
            end
        else
            push!(Res, OuterNames[i] * InnerNames[i][1])
        end
    end;    Res
end

# Functions to be called for construction
GetParameterNames(p::ComponentVector) = GetNamesRecursive(p)
GetParameterNames(p::AbstractVector) = CreateSymbolNames(length(p), "θ")


# Includes names of estimated x-parameters
function _FullNames(DM::AbstractNonConditionGrid)
    if xdim(DM) == 1
        [CreateSymbolNames(Npoints(DM), "x"); pnames(DM)]
    else
        xMat = Matrix{String}(undef, Npoints(DM), xdim(DM))
        for i in 1:xdim(DM)
            xMat[:,i] = CreateSymbolNames(Npoints(DM), "("* xnames(DM)[i] *")")
        end
        [reduce(vcat,collect(eachrow(xMat))); pnames(DM)]
    end
end


xdim(M::ModelMap)::Int = M.xyp[1]
ydim(M::ModelMap)::Int = M.xyp[2]
pdim(M::ModelMap)::Int = M.xyp[3]

function ModelMappize(DM::AbstractNonConditionGrid; pnames::AbstractVector{<:StringOrSymb}=pnames(DM))
    NewMod = Predictor(DM) isa ModelMap ? Predictor(DM) : ModelMap(Predictor(DM), (xdim(DM), ydim(DM), pdim(DM)); pnames=pnames)
    NewdMod = dPredictor(DM) isa ModelMap ? dPredictor(DM) : ModelMap(dPredictor(DM), (xdim(DM), ydim(DM), pdim(DM)); pnames=pnames)
    DataModel(Data(DM), NewMod, NewdMod, MLE(DM), LogLikeMLE(DM), LogPrior(DM), true)
end


## If ModelMap domain does not include error parameters from AbstractUnknownUncertaintyDataSet yet, try appending this at the end
function FixModelMapDomain(DS::AbstractUnknownUncertaintyDataSet, M::ModelMap; 
                            pnames::AbstractVector{<:StringOrSymb}=vcat(Symbol.(CreateSymbolNames(xpars(DS),"x")), Pnames(M), Symbol.(CreateSymbolNames(errormoddim(DS),"σ"))), 
                            σDomain::HyperCube=FullDomain(errormoddim(DS), 5),
                            Domain::HyperCube=xpars(DS) > 0 ? vcat(FullDomain(xpars(DS)), Domain(M), σDomain) : vcat(Domain(M), σDomain), kwargs...)
    Xyp = (xdim(M), ydim(M), length(Domain))
    model = remake(M; pnames=Symbol.(pnames), xyp=Xyp, Domain=Domain, kwargs...)
end


"""
Only works for `DataSet` and `DataSetExact` but will output wrong order of components for `CompositeDataSet`!
"""
# ConcatenateModels(Mods::Vararg{ModelMap}) = ConcatenateModels([X for X in Mods])
function ConcatenateModels(Mods::AbstractVector{<:ModelMap})
    @assert ConsistentElDims((x->x.xyp[1]).(Mods)) > 0 && ConsistentElDims((x->x.xyp[3]).(Mods)) > 0
    EbdMap(model::Function, θ::AbstractVector, woundX::AbstractVector,custom::Val{false}; kwargs...) = Reduction(map(x->model(x,θ; kwargs...), woundX))
    EbdMap(model::Function, θ::AbstractVector, woundX::AbstractVector,custom::Val{true}; kwargs...) = model(woundX, θ; kwargs...)
    if Mods[1].xyp[1] == 1
        function ConcatenatedModel(x::Number, θ::AbstractVector{<:Number}; kwargs...)
            map(model->model(x, θ; kwargs...), Mods) |> Reduction
        end
        function ConcatenatedModel(X::AbstractVector{<:Number}, θ::AbstractVector{<:Number}; kwargs...)
            if any(iscustommodel, Mods)
                Res = if any(m->m.xyp[2]>1, Mods)
                    map(m->Windup(EbdMap(m.Map, θ, X, m.CustomEmbedding; kwargs...), m.xyp[2]), Mods)
                    # map(m->Windup(EmbeddingMap(DS, m, θ, X), m.xyp[2]), Mods)
                else
                    map(m->EbdMap(m.Map, θ, X, m.CustomEmbedding; kwargs...), Mods)
                    # map(m->EmbeddingMap(DS, m, θ, X), Mods)
                end
                return zip(Res...) |> Iterators.flatten |> collect |> Reduction
            else
                return map(z->ConcatenatedModel(z, θ; kwargs...), X) |> Reduction
            end
        end
        return ModelMap(ConcatenatedModel, reduce(Base.union, Domain.(Mods)), (Mods[1].xyp[1], sum((q->q.xyp[2]).(Mods)), Mods[1].xyp[3])) |> MakeCustom
    else
        function NConcatenatedModel(x::AbstractVector{<:Number}, θ::AbstractVector{<:Number}; kwargs...)
            map(model->model(x, θ; kwargs...), Mods) |> Reduction
        end
        function NConcatenatedModel(X::AbstractVector{<:AbstractVector{<:Number}}, θ::AbstractVector{<:Number}; kwargs...)
            if any(iscustommodel, Mods)
                Res = if any(m->m.xyp[2]>1, Mods)
                    map(m->Windup(EbdMap(m.Map, θ, X, m.CustomEmbedding; kwargs...), m.xyp[2]), Mods)
                else
                    map(m->EbdMap(m.Map, θ, X, m.CustomEmbedding; kwargs...), Mods)
                end
                return zip(Res...) |> Iterators.flatten |> collect |> Reduction
            else
                return map(z->NConcatenatedModel(z, θ; kwargs...), X) |> Reduction
            end
        end
        return ModelMap(NConcatenatedModel, reduce(Base.union, Domain.(Mods)), (Mods[1].xyp[1], sum((q->q.xyp[2]).(Mods)), Mods[1].xyp[3])) |> MakeCustom
    end
end

function SubComponentModel(M::ModelOrFunction, idxs::Union{Int, AbstractVector{<:Int}}, xdim::Int, ydim::Int)
    @assert all(1 .≤ idxs .≤ ydim) && allunique(idxs)
    V = ViewElements(idxs)
    SubModel(x::AbstractVector, p::AbstractVector{<:Number}) = (keep=repeat([j ∈ idxs for j in 1:ydim], length(x));   view(EmbeddingMap(Val(true), M, p, x), keep))
    SubModel(y, x, p) = copyto!(y, SubModel(x,p))
    SubModelOneDim(x::Number, p::AbstractVector{<:Number}) = V(M(x,p))
    SubModelOneDim(x, p) = SubModel(x, p);      SubModelOneDim(y, x, p) = SubModel(y, x, p)
    xdim == 1 ? SubModelOneDim : SubModel
end
function SubComponentDModel(dM::ModelOrFunction, idxs::Union{Int, AbstractVector{<:Int}}, xdim::Int, ydim::Int)
    @assert all(1 .≤ idxs .≤ ydim) && allunique(idxs)
    SubdModel(x::AbstractVector, p::AbstractVector{<:Number}) = (keep=repeat([j ∈ idxs for j in 1:ydim], length(x));   view(EmbeddingMatrix(Val(true), dM, p, x), keep, :))
    SubdModel(y, x, p) = copyto!(y, SubdModel(x,p))
    SubdModelOneDim(x::Number, p::AbstractVector{<:Number}) = view(dM(x,p), idxs, :)
    SubdModelOneDim(x, p) = SubdModel(x, p);      SubdModelOneDim(y, x, p) = SubdModel(y, x, p)
    xdim == 1 ? SubdModelOneDim : SubdModel
end

_Apply(x::AbstractVector, ComponentwiseF::Function, idxs::BoolVector) = (@assert length(x) == length(idxs); [@inbounds (idxs[i] ? ComponentwiseF(x[i]) : x[i]) for i in eachindex(idxs)])

MonotoneIncreasing(F::Function, Interval::Tuple{Number,Number}; kwargs...) = Monotonicity(F, Interval; kwargs...) === :increasing
MonotoneDecreasing(F::Function, Interval::Tuple{Number,Number}; kwargs...) = Monotonicity(F, Interval; kwargs...) === :decreasing
function Monotonicity(F::Function, Interval::Tuple{Number,Number}; length::Int=100)
    derivs = map(GetDeriv(Val(:ForwardDiff),F), range(Interval[1], Interval[2]; length=length))
    all(x-> x≥0., derivs) && return :increasing
    all(x-> x≤0., derivs) && return :decreasing
    :neither
end

# Check if anonymous function
GetFunctionName(F::Function, Fallback::AbstractString) = (S = string(nameof(F));    !contains(S, "#") ? S : Fallback)
GetTrafoName(F::Function) = GetFunctionName(F, "Trafo")

ComponentwiseModelTransform(model::Function, idxs::BoolVector, Transform::Function, InverseTransform::Function=x->invert(Transform,x); pnames::AbstractVector{<:StringOrSymb}=String[]) = _Transform(model, idxs, Transform, InverseTransform)

# Try to do a bit of inference for the new domain here!
# Aim for user convenience and generality rather than performance
function ComponentwiseModelTransform(M::ModelMap, idxs::BoolVector, Transform::Function, InverseTransform::Function=x->invert(Transform,x); 
                        InverseTransformName::AbstractString=GetTrafoName(InverseTransform),
                        pnames::AbstractVector{<:StringOrSymb}=_Apply(pnames(M), (p->"$InverseTransformName("*p*")"), idxs), kwargs...)
    @assert !isinplacemodel(M)
    TransformedDomain = InDomain(M) isa Function ? (θ::AbstractVector{<:Number} -> InDomain(M)(_Apply(θ, Transform, idxs))) : nothing
    mono = Monotonicity(Transform, (1e-12,50.))
    NewCube = if mono == :increasing
        HyperCube(_Apply(Domain(M).L, InverseTransform, idxs), _Apply(Domain(M).U, InverseTransform, idxs))
    elseif mono == :decreasing
        @warn "Detected monotone decreasing transformation."
        HyperCube(_Apply(Domain(M).U, InverseTransform, idxs), _Apply(Domain(M).L, InverseTransform, idxs))
    else
        @warn "Transformation does not appear to be monotone. Unable to infer new Domain."
        FullDomain(length(idxs), Inf)
    end
    ModelMap(_Transform(M.Map, idxs, Transform, InverseTransform), TransformedDomain, NewCube,
                        M.xyp, pnames, M.inplace, M.CustomEmbedding, name(M), _EmbedMeta(M.Meta, θ->_Apply(θ, Transform, idxs)); kwargs...)
end
# function ComponentwiseModelTransform(M::ModelMap, Transform::Function, InverseTransform::Function=x->invert(Transform,x))
#     ComponentwiseModelTransform(M, trues(M.xyp[3]), Transform, InverseTransform)
# end


function _Transform(F::Function, idxs::BoolVector, Transform::Function, InverseTransform::Function)
    function TransformedModel(x::Union{Number, AbstractVector{<:Number}}, θ::AbstractVector{<:Number}; kwargs...)
        F(x, _Apply(θ, Transform, idxs); kwargs...)
    end
end


"""
    ComponentwiseModelTransform(DM::AbstractDataModel, F::Function, idxs=trues(pdim(DM))) -> DataModel
    ComponentwiseModelTransform(model::Function, idxs, F::Function) -> Function
Transforms the parameters of the model by the given scalar function `F` such that `newmodel(x, θ) = oldmodel(x, F.(θ))`.
By providing `idxs`, one may restrict the application of the function `F` to broadcast only to specific parameter components.

For vector-valued transformations, see [`ModelEmbedding`](@ref).
"""
function ComponentwiseModelTransform(DM::AbstractDataModel, F::Function, idxs::BoolVector=trues(pdim(DM)); kwargs...)
    ComponentwiseModelTransform(DM, F, x->invert(F,x), idxs; kwargs...)
end
function ComponentwiseModelTransform(DM::AbstractNonConditionGrid, F::Function, inverseF::Function, idxs::BoolVector=trues(pdim(DM)); SkipOptim::Bool=true, SkipTests::Bool=true, kwargs...)
    @assert length(idxs) == pdim(DM) || HasEstimatedUncertainties(DM) # Error parameters not forwarded to model map anyway
    sum(idxs) == 0 && return DM
    DataModel(Data(DM), ComponentwiseModelTransform(Predictor(DM), idxs, F, inverseF), _Apply(MLE(DM), inverseF, idxs), EmbedLogPrior(DM, θ->_Apply(θ, F, idxs)); SkipOptim, SkipTests, kwargs...)
end

for (Name, F, Finv, TrafoName) in [(:LogTransform, :log, :exp, :log),
                                (:Log10Transform, :log10, :exp10, :log10),
                                (:ExpTransform, :exp, :log, :exp),
                                (:Exp10Transform, :exp10, :log10, :exp10),
                                (:BiLogTransform, :BiLog, :BiExp, :BiLog),
                                (:BiExpTransform, :BiExp, :BiLog, :BiExp),
                                (:BiRootTransform, :BiRoot, :BiPower, :BiRoot),
                                (:BiPowerTransform, :BiPower, :BiRoot, :BiPower),]
    @eval begin
        $Name(M::ModelOrFunction, idxs::BoolVector=(M isa ModelMap ? trues(M.xyp[3]) : trues(GetArgSize(M)[2]))) = ComponentwiseModelTransform(M, idxs, $F, $Finv)
        $Name(DM::AbstractDataModel, idxs::BoolVector=trues(pdim(DM)); kwargs...) = ComponentwiseModelTransform(DM, $F, $Finv, idxs; kwargs...)
        export $Name
    end
end


@deprecate Power10Transform(args...; kwargs...) Exp10Transform(args...; kwargs...)

ReflectionTransform(M::ModelOrFunction, idxs::BoolVector=(M isa ModelMap ? trues(M.xyp[3]) : trues(GetArgSize(M)[2]))) = ComponentwiseModelTransform(M, idxs, x-> -x, x-> -x)
ReflectionTransform(DM::AbstractDataModel, idxs::BoolVector=trues(pdim(DM)); kwargs...) = ComponentwiseModelTransform(DM, x-> -x, x-> -x, idxs; kwargs...)

ScaleTransform(M::ModelOrFunction, factor::Number, idxs::BoolVector=(M isa ModelMap ? trues(M.xyp[3]) : trues(GetArgSize(M)[2]))) = ComponentwiseModelTransform(M, idxs, x->factor*x, x->x/factor)
ScaleTransform(DM::AbstractDataModel, factor::Number, idxs::BoolVector=trues(pdim(DM)); kwargs...) = ComponentwiseModelTransform(DM, x->factor*x, x->x/factor, idxs; kwargs...)


function TranslationTransform(F::Union{ModelOrFunction, AbstractDataModel}, v::AbstractVector{T}; kwargs...) where T<:Number
    AffineTransform(F, Diagonal(Ones(T,length(v))), v; kwargs...)
end
function LinearTransform(F::Union{ModelOrFunction, AbstractDataModel}, A::AbstractMatrix{T}; kwargs...) where T<:Number
    AffineTransform(F, A, Zeros(T, size(A,1)); kwargs...)
end

function AffineTransform(F::Function, A::AbstractMatrix{<:Number}, v::AbstractVector{<:Number}; Domain::Union{HyperCube,Nothing}=nothing)
    @assert size(A,1) == size(A,2) == length(v)
    TranslatedModel(x, θ::AbstractVector{<:Number}; Kwargs...) = F(x, muladd(A,θ,v); Kwargs...)
end
function AffineTransform(M::ModelMap, A::AbstractMatrix{<:Number}, v::AbstractVector{<:Number}; OldDomain::Union{HyperCube,Nothing}=Domain(M), Domain::Union{HyperCube,Nothing}=nothing, Inverter::Function=pinv, kwargs...)
    @assert isnothing(Domain) || (length(Domain) == size(A,1) == size(A,2) == length(v))
    Ainv = Inverter(A);     Emb(θ) = muladd(A,θ,v);     invEmb(θ) = Ainv*(θ-v)
    NewDomain = isnothing(Domain) ? (try HyperCube(invEmb(OldDomain.L), invEmb(OldDomain.U)) catch; FullDomain(length(v),Inf) end) : Domain
    ModelMap(AffineTransform(M.Map, A, v), (!isnothing(InDomain(M)) ? (InDomain(M)∘Emb) : nothing), NewDomain,
                    M.xyp, M.pnames, M.inplace, M.CustomEmbedding, name(M), _EmbedMeta(M.Meta, Emb); kwargs...)
end
function AffineTransform(DM::AbstractDataModel, A::AbstractMatrix{<:Number}, v::AbstractVector{<:Number}; OldDomain::Union{HyperCube,Nothing}=GetDomain(DM), Domain::Union{HyperCube,Nothing}=nothing, Inverter::Function=pinv, kwargs...)
    @assert pdim(DM) == size(A,1) == size(A,2) == length(v)
    Ainv = Inverter(A);     Emb(θ) = muladd(A,θ,v);     invEmb(θ) = Ainv*(θ-v)
    NewDomain = isnothing(Domain) ? (try HyperCube(invEmb(OldDomain.L), invEmb(OldDomain.U)) catch; FullDomain(length(v),Inf) end) : Domain
    ModelEmbedding(DM, Emb, invEmb; Domain=NewDomain, kwargs...)
end


_GetDecorrelationTransform(DM::AbstractDataModel, mle::AbstractVector=MLE(DM), F::AbstractMatrix=FisherMetric(DM, mle); kwargs...) = _GetDecorrelationTransform(F; kwargs...)
_GetDecorrelationTransform(M::AbstractMatrix; Inverter::Function=inv, Diagonal::Bool=false) = (C=cholesky(Symmetric(Inverter(M))).L;   (Diagonal ? LinearAlgebra.Diagonal(C) : C))

function DecorrelationTransformsWithJac(F::AbstractMatrix, mle::AbstractVector; Inverter::Function=inv, kwargs...)
    M = _GetDecorrelationTransform(F; Inverter, kwargs...);      iM = Inverter(M)
    ForwardTransform(x::AbstractVector) = muladd(M, x, mle)
    InvTransform(x::AbstractVector) = iM * (x - mle)
    ForwardTransform, InvTransform, (Mres, θ)->(Mres .= M), M
end
DecorrelationTransformsWithJac(DM::AbstractDataModel, mle::AbstractVector=MLE(DM), F::AbstractMatrix=FisherMetric(DM, mle); kwargs...) = DecorrelationTransformsWithJac(F, mle; kwargs...)

DecorrelationTransforms(F::AbstractMatrix, mle::AbstractVector; kwargs...) = ((Emb, invEmb, _, _) = DecorrelationTransformsWithJac(F, mle; kwargs...);  (Emb,invEmb))
DecorrelationTransforms(DM::AbstractDataModel, mle::AbstractVector=MLE(DM), F::AbstractMatrix=FisherMetric(DM, mle); kwargs...) = DecorrelationTransforms(F, mle; kwargs...)


FullDecorrelationTransforms(DM::AbstractDataModel, mle::AbstractVector=TotalLeastSquaresV(DM), F::AbstractMatrix=FullFisherMetric(DM, mle); kwargs...) = DecorrelationTransforms(F, mle; kwargs...)

function LinearDecorrelation(DM::AbstractDataModel, mle::AbstractVector=MLE(DM), F::AbstractMatrix=FisherMetric(DM, mle); Inverter::Function=inv, Diagonal::Bool=false, kwargs...)
    Emb, invEmb, Jac!, _ = DecorrelationTransformsWithJac(F, mle; Inverter, Diagonal)
    ModelEmbedding(DM, Emb, invEmb; Jac!, kwargs...)
end


# FullLinearDecorrelation(DM::AbstractDataModel, XP::AbstractVector=TotalLeastSquaresV(DM), F::AbstractMatrix=FullFisherMetric(DM, XP); kwargs...) = (M =_GetDecorrelationTransform(F); AffineTransform(DM, M, XP; kwargs...))


# `Meta` of models based on differential equations is given by (func, SplitterFunction, ObservationFunction, callback, ...).
# Both the splitter and the observation function read the full parameter vector of the ModelMap, i.e. the embedding must also be applied to them.
_EmbedMeta(Meta, F::Function) = Meta
_EmbedMeta(Meta::Tuple{Any,Any,Any,Any,Vararg}, F::Function) = (Meta[1], _EmbedSplitter(Meta[2], F), _EmbedObservation(Meta[3], F), Meta[4:end]...)

_EmbedSplitter(Splitter::Function, F::Function) = EmbeddedSplitter(θ::AbstractVector{<:Number}) = Splitter(F(θ))
_EmbedSplitter(u0::Union{Number,AbstractArray{<:Number}}, F::Function) = EmbeddedSplitter(θ::AbstractVector{<:Number}) = (u0, F(θ))

_EmbedObservation(observables, F::Function) = observables # Indices of observed components
function _EmbedObservation(ObservationFunction::Function, F::Function)
    EmbeddedObservation(u::Union{Number,AbstractArray{<:Number}}, t::Real=0.) = ObservationFunction(u, t)
    EmbeddedObservation(u::Union{Number,AbstractArray{<:Number}}, t::Real, θ::AbstractVector{<:Number}) = ObservationFunction(u, t, F(θ))
end

# Transformation of the predictions only affects the observation function
_EmbedMetaY(Meta, Emb::Function) = Meta
_EmbedMetaY(Meta::Tuple{Any,Any,Any,Any,Vararg}, Emb::Function) = (Meta[1], Meta[2], _EmbedObservationY(Meta[3], Emb), Meta[4:end]...)

_EmbedObservationY(observables, Emb::Function) = _EmbedObservationY((u, t=0., θ=Float64[])->u[observables], Emb)
function _EmbedObservationY(ObservationFunction::Function, Emb::Function)
    YEmbeddedObservation(u::Union{Number,AbstractArray{<:Number}}, t::Real=0.) = Emb(ObservationFunction(u, t))
    YEmbeddedObservation(u::Union{Number,AbstractArray{<:Number}}, t::Real, θ::AbstractVector{<:Number}) = Emb(ObservationFunction(u, t, θ))
end

# By convention, `Meta` describes an integration which starts from the initial values at t=0. This is no longer possible after transforming the independent variable
# since t=0 generally corresponds to a different (possibly infinite or parameter-dependent) value of x. Therefore, `Meta` is dropped instead of keeping incorrect information.
_DropMetaDE(Meta) = Meta
_DropMetaDE(Meta::Tuple{Any,Any,Any,Any,Vararg}) = nothing


# Unlike "ComponentwiseModelTransform" EmbedModelVia should be mainly performant for use e.g. in ProfileLikelihood
# Also only vector-valued transformations
"""
    EmbedModelVia(model, F::Function; Domain::HyperCube=FullDomain(GetArgLength(F; max=200),Inf)) -> Union{Function,ModelMap}
Transforms a model function via `newmodel(x, θ) = oldmodel(x, F(θ))`.
A `Domain` for the new model can optionally be specified for `ModelMap`s.
"""
EmbedModelVia(model::Function, F::Function; Kwargs...) = EmbeddedModel(x, θ; kwargs...) = model(x, F(θ); kwargs...)
EmbedModelVia_inplace(model!::Function, F::Function; Kwargs...) = EmbeddedModel!(y, x, θ; kwargs...) = model!(y, x, F(θ); kwargs...)

function EmbedModelVia(M::ModelMap, F::Function; Domain::Union{Nothing,HyperCube}=nothing, pnames::Union{Nothing,AbstractVector{<:StringOrSymb}}=nothing,
                name::StringOrSymb=name(M), Meta=_EmbedMeta(M.Meta, F), inplace::Bool=ValToBool(M.inplace), IsCustom::Bool=ValToBool(M.CustomEmbedding), TrySymbolic::Bool=false, kwargs...)
    if isnothing(Domain)
        Domain = FullDomain(GetArgLength(F), Inf)
        @warn "Cannot infer new Domain HyperCube for general embeddings, using $Domain."
    end
    PNames = isnothing(pnames) ? CreateSymbolNames(length(Domain), "θ") : pnames
    ModelMap((isinplacemodel(M) ? EmbedModelVia_inplace : EmbedModelVia)(M.Map, F), (InDomain(M) isa Function ? (InDomain(M)∘F) : nothing),
            Domain, (M.xyp[1], M.xyp[2], length(Domain)); pnames=Symbol.(PNames), name=Symbol(name), inplace, IsCustom, Meta, TrySymbolic, kwargs...)
end

function EmbedDModelVia(dmodel::Function, F::Function, Size::Tuple{Int,Int}, testp::AbstractVector{T}=rand(Size[2]), testout::AbstractVector=F(testp); ADmode::Union{Symbol,Val}=Val(:ForwardDiff), 
                        Jac!::Function=GetJac!(ADmode, F), levels::Int=2, Kwargs...) where T<:Number
    Jcache = DiffCache(Matrix{T}(undef, length(testout), length(testp)); levels)
    EmbeddedJacobian(x, θ; kwargs...) = (J=UnrollCache(Jcache,θ);     Jac!(J,θ);     dmodel(x, F(θ); kwargs...) * J)
end
function EmbedDModelVia_inplace(dmodel!::Function, F::Function, Size::Tuple{Int,Int}, testp::AbstractVector{T}=rand(Size[2]), testout::AbstractVector=F(testp); ADmode::Union{Symbol,Val}=Val(:ForwardDiff), 
                        Jac!::Function=GetJac!(ADmode, F), levels::Int=2, Kwargs...) where T<:Number
    Jcache = DiffCache(Matrix{T}(undef, length(testout), length(testp)); levels)
    Ycache = DiffCache(Matrix{T}(undef, Size[1], length(testout)); levels)
    function EmbeddedJacobian!(y, x, θ::AbstractVector; kwargs...)
        J = UnrollCache(Jcache,θ);  Y = UnrollCache(Ycache, x, θ)
        Jac!(J,θ);      dmodel!(Y, x, F(θ); kwargs...)
        mul!(y, Y, J)
    end
end

function EmbedDModelVia(dM::ModelMap, F::Function, Size::Tuple{Int,Int}=(ydim(dM), GetArgLength(F; max=MaxArgLen)), testp::AbstractVector{<:Number}=rand(Size[2]), testout::AbstractVector=F(testp); ADmode::Union{Symbol,Val}=Val(:ForwardDiff), Domain::HyperCube=FullDomain(Size[2],Inf), pnames::Union{Nothing,AbstractVector{<:StringOrSymb}}=nothing, 
                name::StringOrSymb=name(dM), Meta=_EmbedMeta(dM.Meta, F), inplace::Bool=ValToBool(dM.inplace), IsCustom::Bool=ValToBool(dM.CustomEmbedding), TrySymbolic::Bool=false, Jac!::Function=GetJac!(ADmode,F), levels::Int=2, kwargs...)
    # Pass the OLD pdim to EmbedDModelVia_inplace for cache
    PNames = isnothing(pnames) ? CreateSymbolNames(length(Domain), "θ") : pnames
    ModelMap((isinplacemodel(dM) ? EmbedDModelVia_inplace : EmbedDModelVia)(dM.Map, F, Size, testp, testout; ADmode, Jac!, levels), (!isnothing(InDomain(dM)) ? InDomain(dM)∘F : nothing),
            Domain, (dM.xyp[1], dM.xyp[2], length(Domain)); pnames=Symbol.(PNames), name=Symbol(name), inplace, IsCustom, Meta, TrySymbolic, kwargs...)
end
EmbedDModelVia(dM::ModelMap, F::Function, testp::AbstractVector{<:Number}, args...; kwargs...) = EmbedDModelVia(dM, F, (ydim(dM), length(testp)), testp, args...; kwargs...) 


### Fallback method!
function EmbedDModelVia(dmodel::Function, F::Function, Size::Tuple=Tuple([]), startp::AbstractVector=Float64[], args...; ADmode::Union{Symbol,Val}=Val(:ForwardDiff), Kwargs...)
    Jac = GetJac(ADmode, F)
    EmbeddedJacobian(x, θ; kwargs...) = dmodel(x, F(θ); kwargs...) * Jac(θ)
end
EmbedDModelVia(dmodel::Function, F::Function, startp::AbstractVector, args...; kwargs...) = EmbedDModelVia(dmodel, F, Tuple([]), startp, args...; kwargs...)


### Usually faster to regenerate Score via ForwardDiff, recompile cost typically acceptable
function EmbedScore(ScoreFn::Function, Emb::Function, TestPars::AbstractVector{T}, testout::AbstractVector=Emb(TestPars); ADmode::Val=Val(:ForwardDiff), levels::Int=1, Jac!::Function=GetJac!(ADmode,Emb), kwargs...) where T<:Number
    # Jac = GetJac(ADmode, Emb)
    # EmbeddedScoreFn(θ::AbstractVector) = Jac(θ)' * ScoreFn(Emb(θ))
    # EmbeddedScoreFn!(J, θ::AbstractVector) = (ScoreFn(J,Emb(θ));    Z=copy(J);    mul!(J, Jac(θ)',Z))
    Scache = DiffCache(similar(testout); levels);    Jcache = DiffCache(Matrix{T}(undef, length(testout), length(TestPars)); levels)
    EmbeddedScoreFn(θ::AbstractVector) = (J=UnrollCache(Jcache,θ);     Jac!(J,θ);     J' * ScoreFn(Emb(θ)))
    EmbeddedScoreFn!(G, θ::AbstractVector) = (J=UnrollCache(Jcache,θ);     Jac!(J,θ);     S=UnrollCache(Scache,θ);     ScoreFn(S,Emb(θ));    mul!(G, J', S))
    MergedMethods(EmbeddedScoreFn, EmbeddedScoreFn!)
end
### Embedded Fisher metric only needs Jacobian of embedding in pullback, no second derivative terms necessary
### Moreover, generating ForwardDiff CostHessian of log-likelihood can take very long to compile -> neglecting second derivative term from embedding can even be worth it for Hessian, despite no longer exact
function EmbedFisher(FisherInfoFn::Function, Emb::Function, TestPars::AbstractVector{T}, testout::AbstractVector=Emb(TestPars); ADmode::Val=Val(:ForwardDiff), levels::Int=1, Jac!::Function=GetJac!(ADmode,Emb), kwargs...) where T<:Number
    # Jac = GetJac(ADmode, Emb)
    Fcache = DiffCache(Matrix{T}(undef, length(testout), length(testout)); levels);    Jcache = DiffCache(Matrix{T}(undef, length(testout), length(TestPars)); levels)
    # EmbeddedFisherInfoFn(θ::AbstractVector) = (F=FisherInfoFn(Emb(θ));   J=Jac(θ);    J' * F * J)
    # EmbeddedFisherInfoFn!(Fres, θ::AbstractVector) = (J=UnrollCache(Jcache,θ);     Jac!(J,θ);     F=UnrollCache(Fcache,θ);     FisherInfoFn(F, Emb(θ));   @tullio F[a,b] = J[s,a] * F[s,t] * J[t,b])
    EmbeddedFisherInfoFn(θ::AbstractVector) = (J=UnrollCache(Jcache,θ);     Jac!(J,θ);     F=FisherInfoFn(Emb(θ));   J' * F * J)
    EmbeddedFisherInfoFn!(Fres, θ::AbstractVector) = (J=UnrollCache(Jcache,θ);     Jac!(J,θ);     F=UnrollCache(Fcache,θ);     FisherInfoFn(F, Emb(θ));   Fres .= J' * F * J)
    MergedMethods(EmbeddedFisherInfoFn, EmbeddedFisherInfoFn!)
end


"""
    ModelEmbedding(DM::AbstractDataModel, Emb::Function, invEmb::Function; MLE::AbstractVector=MLE(DM), SkipOptim::Bool=true, SkipTests::Bool=true, 
                ADmode::Val=Val(:ForwardDiff), levels::Int=1, GenerateNewScore::Bool=true, ScoreFn::Union{Nothing,Function}=nothing, 
                GenerateNewFisher::Bool=false, FisherInfoFn::Union{Nothing,Function}=nothing, 
                GenerateNewCostHessian::Bool=false, CostHessianFn::Union{Nothing,Function}=nothing, kwargs...)
    ModelEmbedding(DM::AbstractDataModel, Emb::Function, start::AbstractVector; Domain::HyperCube=FullDomain(length(start),Inf), kwargs...)
Transforms a model function via `newmodel(x, θ) = oldmodel(x, Emb(θ))` and returns the associated `DataModel`.
Need to pass new MLE or starting configuration of correct length for `Emb` via `MLE` kwarg.

For `GenerateNewScore=true`, a new score function which includes the embedding is regenerated via ForwardDiff from the log-likelihood.
Otherwise, the new score is implemented via explicit multiplication of the old score with the embedding Jacobian, which is typically slower.
For the CostHessian, the added recompilation time when using ForwardDiff is often significant, wherefore neglecting second derivatives of the embedding and 
implementing the new CostHessian via multiplication with the embedding Jacobian is often preferable in practice, despite being approximate rather than exact.

For component-wise transformations see [`ComponentwiseModelTransform`](@ref).
"""
function ModelEmbedding(DM::AbstractDataModel, Emb::Function, start::AbstractVector{<:Number}=GetStartP(length(MLE(DM))); MLE::AbstractVector=start, Domain::HyperCube=FullDomain(length(start),Inf), kwargs...)
    ModelEmbedding(DM, Emb, identity; MLE, Domain, SkipOptim=false, kwargs...)
end

function ModelEmbedding(DM::AbstractDataModel, Emb::Function, invEmb::Function; OldDomain::Union{Nothing,HyperCube}=GetDomain(DM), Domain::Union{Nothing,HyperCube}=nothing, 
                MLE::AbstractVector=MLE(DM), SkipOptim::Bool=true, SkipTests::Bool=true, name::StringOrSymb=name(DM), ADmode::Val=Val(:ForwardDiff), levels::Int=1, Jac!::Function=GetJac!(ADmode, Emb),
                GenerateNewScore::Bool=true, ScoreFn::Union{Nothing,Function}=nothing, ## Score faster to regenerate with ForwardDiff, Fisher better to embed with embedding Jacbian multiplication
                GenerateNewFisher::Bool=false, FisherInfoFn::Union{Nothing,Function}=nothing, GenerateNewCostHessian::Bool=false, CostHessianFn::Union{Nothing,Function}=nothing, kwargs...)
    NewDomain = isnothing(Domain) ? (try HyperCube(invEmb(OldDomain.L), invEmb(OldDomain.U)) catch; FullDomain(length(MLE),Inf) end) : Domain
    ScoreTup = !isnothing(ScoreFn) ? (; ScoreFn=ScoreFn) : (!GenerateNewScore ? (; ScoreFn=EmbedScore(Score(DM), Emb, MLE; ADmode, levels, Jac!)) : (;))
    FisherTup = !isnothing(FisherInfoFn) ? (; FisherInfoFn=FisherInfoFn) : (!GenerateNewFisher ? (; FisherInfoFn = EmbedFisher(FisherMetric(DM), Emb, MLE; ADmode, levels, Jac!)) : (;))
    CostHessianTup = !isnothing(CostHessianFn) ? (; CostHessianFn=CostHessianFn) : (!GenerateNewCostHessian ? (; CostHessianFn = EmbedFisher(CostHessian(DM), Emb, MLE; ADmode, levels, Jac!)) : (;))
    DataModel(Data(DM), EmbedModelVia(Predictor(DM), Emb; Domain=NewDomain), EmbedDModelVia(dPredictor(DM), Emb, (ydim(DM), length(MLE)), MLE; Domain=NewDomain, Jac!), invEmb(MLE), EmbedLogPrior(DM, Emb); 
                LogLikelihoodFn=loglikelihood(DM)∘Emb, ScoreTup..., FisherTup..., CostHessianTup..., 
                SkipOptim, SkipTests, name, kwargs...)
end
function ModelEmbedding(DM::AbstractConditionGrid, Emb::Function, invEmb::Function; OldDomain::Union{Nothing,HyperCube}=GetDomain(DM), Domain::Union{Nothing,HyperCube}=nothing, 
                MLE::AbstractVector=MLE(DM), SkipOptim::Bool=true, SkipTests::Bool=true, name::StringOrSymb=name(DM), pnames::AbstractVector=pnames(DM), ADmode::Val=Val(:ForwardDiff), levels::Int=1, Jac!::Function=GetJac!(ADmode, Emb),
                GenerateNewScore::Bool=true, ScoreFn::Union{Nothing,Function}=nothing, ## Score faster to regenerate with ForwardDiff, Fisher better to embed with embedding Jacbian multiplication
                GenerateNewFisher::Bool=false, FisherInfoFn::Union{Nothing,Function}=nothing, GenerateNewCostHessian::Bool=false, CostHessianFn::Union{Nothing,Function}=nothing, kwargs...)
    NewDomain = isnothing(Domain) ? (try HyperCube(invEmb(OldDomain.L), invEmb(OldDomain.U)) catch; FullDomain(length(MLE),Inf) end) : Domain
    ScoreTup = !isnothing(ScoreFn) ? (; ScoreFn=ScoreFn) : (!GenerateNewScore ? (; ScoreFn=EmbedScore(Score(DM), Emb, MLE; ADmode, levels, Jac!)) : (;))
    FisherTup = !isnothing(FisherInfoFn) ? (; FisherInfoFn=FisherInfoFn) : (!GenerateNewFisher ? (; FisherInfoFn = EmbedFisher(FisherMetric(DM), Emb, MLE; ADmode, levels, Jac!)) : (;))
    CostHessianTup = !isnothing(CostHessianFn) ? (; CostHessianFn=CostHessianFn) : (!GenerateNewCostHessian ? (; CostHessianFn = EmbedFisher(CostHessian(DM), Emb, MLE; ADmode, levels, Jac!)) : (;))
    ConditionGrid(Conditions(DM), Trafos(DM)∘Emb, invEmb(MLE), EmbedLogPrior(DM, Emb); Domain=NewDomain, SkipOptim, SkipTests, 
            LogLikelihoodFn=loglikelihood(DM)∘Emb, ScoreTup..., FisherTup..., CostHessianTup...,
            pnames, name, kwargs...)
end

## Transform dependent and independent variables of model

# in-place
EmbedModelXin(model::Function, Emb::Function) = XEmbeddedModel(y, x, θ::AbstractVector; kwargs...) = model(y, Emb(x), θ; kwargs...)
# out-of-place
EmbedModelXout(model::Function, Emb::Function) = XEmbeddedModel(x, θ::AbstractVector; kwargs...) = model(Emb(x), θ; kwargs...)

"""
    EmbedModelX(model::Function, Emb::Function)
Embeds the independent variables of a model function via `newmodel(x,θ) = oldmodel(Emb(x),θ)`.
"""
EmbedModelX(M::ModelMap, Emb::Function, Inplace::Bool=isinplacemodel(M)) = ModelMap((Inplace ? EmbedModelXin : EmbedModelXout)(M.Map, Emb), M; Meta=_DropMetaDE(M.Meta))
EmbedModelX(model::Function, Emb::Function, Inplace::Bool=isinplacemodel(model)) = (Inplace ? EmbedModelXin : EmbedModelXout)(model, Emb)

"""
    TransformXdata(DM::AbstractDataModel, Emb::Function, iEmb::Function, TransformName::String="Trafo") -> AbstractDataModel
    TransformXdata(DS::AbstractDataSet, Emb::Function, TransformName::String="Trafo") -> AbstractDataSet
Returns a modified `DataModel` where the x-variables have been transformed by a multivariable transform `Emb` both in the data as well as for the model via `newmodel(x,θ) = oldmodel(Emb(x),θ)`.
`iEmb` denotes the inverse of `Emb`.
The uncertainties are computed via linearized error propagation through the given transformation.
"""
function TransformXdata(DM::AbstractDataModel, Emb::Function, iEmb::Function, TransformName::AbstractString=GetTrafoName(Emb); xnames::AbstractVector{<:StringOrSymb}=TransformName*"(".*xnames(DM).*")", ADmode::Union{Val,Symbol}=Val(:ForwardDiff), kwargs...)
    @assert all(WoundX(DM) .≈ map(iEmb∘Emb, WoundX(DM))) # Check iEmb is correct inverse
    DataModel(TransformXdata(Data(DM), Emb, TransformName; xnames, ADmode), EmbedModelX(Predictor(DM), iEmb), EmbedModelX(dPredictor(DM), iEmb), MLE(DM), LogPrior(DM); ADmode, kwargs...)
end
function TransformXdata(DS::AbstractFixedUncertaintyDataSet, Emb::Function, TransformName::AbstractString=GetTrafoName(Emb); xnames=TransformName*"(".*xnames(DS).*")", ADmode::Union{Val,Symbol}=Val(:ForwardDiff))
    NewX = Reduction(map(Emb, WoundX(DS)))
    if !HasXerror(DS)
        DataSetType(DS)(NewX, ydata(DS), ysigma(DS), dims(DS); xnames=xnames, ynames=Ynames(DS), name=name(DS))
    else
        EmbJac = xdim(DS) > 1 ? GetJac(ADmode, Emb, xdim(DS)) : GetDeriv(ADmode, Emb)
        NewXsigma = _PropagateUncertainty(EmbJac, WoundX(DS), xsigma(DS), xdim(DS))
        DataSetType(DS)(NewX, NewXsigma, ydata(DS), ysigma(DS), dims(DS); xnames=xnames, ynames=Ynames(DS), name=name(DS))
    end
end
# Drop iEmb
TransformXdata(DS::AbstractDataSet, Emb::Function, iEmb::Function, args...; kwargs...) = TransformXdata(DS, Emb, args...; kwargs...)


for (Name, F, Finv, TrafoName) in [(:LogXdata, :log, :exp, :log),
                                (:Log10Xdata, :log10, :exp10, :log10),
                                (:ExpXdata, :exp, :log, :exp),
                                (:Exp10Xdata, :exp10, :log10, :exp10),
                                (:SqrtXdata, :sqrt, :(x->x^2), :sqrt),
                                (:BiLogXdata, :BiLog, :BiExp, :BiLog),
                                (:BiExpXdata, :BiExp, :BiLog, :BiExp),
                                (:BiRootXdata, :BiRoot, :BiPower, :BiRoot),
                                (:BiPowerXdata, :BiPower, :BiRoot, :BiPower),]
    @eval begin
        """
            $($Name)(DM::AbstractDataModel) -> AbstractDataModel
            $($Name)(DS::AbstractDataSet) -> AbstractDataSet
        Returns a modified `DataModel` or dataset object where $($TrafoName) has been applied component-wise to the x-variables both in the data as well as for the model.
        The uncertainties are computed via linearized error propagation through the given transformation.
        """
        $Name(DM::Union{AbstractDataModel,AbstractDataSet}; kwargs...) = TransformXdata(DM, x->broadcast($F,x), x->broadcast($Finv,x), "$($TrafoName)"; kwargs...)
        """
            $($Name)(DM::AbstractDataModel, idxs::BoolVector) -> AbstractDataModel
            $($Name)(DS::AbstractDataSet, idxs::BoolVector) -> AbstractDataSet
        Returns a modified `DataModel` or dataset object where $($TrafoName) has been applied to the components `i` of the x-variables for which `idxs[i]==true` both in the data as well as for the model.
        The uncertainties are computed via linearized error propagation through the given transformation.
        """
        function $Name(DM::Union{AbstractDataModel,AbstractDataSet}, idxs::BoolVector; kwargs...)
            @assert length(idxs) == xdim(DM) && xdim(DM) > 1
            TransformXdata(DM, x->_Apply(x, $F, idxs), x->_Apply(x, $Finv, idxs); xnames=_Apply(xnames(DM), (x->"$($TrafoName)("*x*")"), idxs), kwargs...)
        end
        export $Name
    end
end


# Linearized error propagation for vector of standard deviations or covariance matrix
function _PropagateUncertainty(EmbJac::Function, W::AbstractVector, σ::AbstractVector, dim::Int)
    dim == 1 && return map((w,s)->abs(EmbJac(w))*s, W, σ)
    Σs = map((w,s)->(J=EmbJac(w);  J*Diagonal(s.^2)*transpose(J)), W, Windup(σ, dim))
    all(isdiag, Σs) ? map(Σ->sqrt.(diag(Σ)), Σs) : reduce(BlockMatrix, Σs)
end
function _PropagateUncertainty(EmbJac::Function, W::AbstractVector, Σ::AbstractMatrix, dim::Int)
    J = dim == 1 ? Diagonal(map(EmbJac, W)) : reduce(BlockMatrix, map(EmbJac, W))
    J * Σ * transpose(J)
end

# in-place
EmbedModelYin(model::Function, Emb::Function) = YEmbeddedModel(y, x, θ::AbstractVector; kwargs...) = (model(y, x, θ; kwargs...);   y .= Emb(y);   nothing)
# out-of-place
function EmbedModelYout(model::Function, Emb::Function)
    # FullSol returns the states of a DE-based model, which are not affected by the transformation of the predictions
    YEmbeddedModel(x, θ::AbstractVector; FullSol::Bool=false, kwargs...) = FullSol ? model(x, θ; FullSol, kwargs...) : Emb(model(x, θ; kwargs...))
end

"""
    EmbedModelY(model::Function, Emb::Function)
Embeds the independent variables of a model function via `newmodel(x,θ) = Emb(oldmodel(x,θ))`.
"""
EmbedModelY(M::ModelMap, Emb::Function, Inplace::Bool=isinplacemodel(M)) = ModelMap((Inplace ? EmbedModelYin : EmbedModelYout)(M.Map, Emb), M; Meta=_EmbedMetaY(M.Meta, Emb))
EmbedModelY(model::Function, Emb::Function, Inplace::Bool=isinplacemodel(model)) = (Inplace ? EmbedModelYin : EmbedModelYout)(model, Emb)


# Unlike X-transform, model uses same embedding function for Y instead of inverse to compensate
"""
    TransformYdata(DM::AbstractDataModel, Emb::Function, TransformName::String="Trafo") -> AbstractDataModel
    TransformYdata(DS::AbstractDataSet, Emb::Function, TransformName::String="Trafo") -> AbstractDataSet
Returns a modified `DataModel` where the y-variables have been transformed by a multivariable transform `Emb` both in the data as well as for the model via `newmodel(x,θ) = Emb(oldmodel(x,θ))`.
The uncertainties are computed via linearized error propagation through the given transformation.
"""
function TransformYdata(DM::AbstractDataModel, Emb::Function, TransformName::AbstractString=GetTrafoName(Emb); ynames::AbstractVector{<:StringOrSymb}=TransformName*"(".*ynames(DM).*")", ADmode::Union{Val,Symbol}=Val(:ForwardDiff), kwargs...)
    DataModel(TransformYdata(Data(DM), Emb, TransformName; ynames, ADmode), EmbedModelY(Predictor(DM), Emb), MLE(DM), LogPrior(DM); ADmode, kwargs...)
end
function TransformYdata(DS::AbstractFixedUncertaintyDataSet, Emb::Function, TransformName::AbstractString=GetTrafoName(Emb); ynames::AbstractVector{<:StringOrSymb}=TransformName*"(".*ynames(DS).*")", ADmode::Union{Val,Symbol}=Val(:ForwardDiff))
    NewY = Reduction(map(Emb, WoundY(DS)));    EmbJac = ydim(DS) > 1 ? GetJac(ADmode, Emb, ydim(DS)) : GetDeriv(ADmode, Emb)
    NewYsigma = _PropagateUncertainty(EmbJac, WoundY(DS), ysigma(DS), ydim(DS))
    if !HasXerror(DS)
        DataSetType(DS)(xdata(DS), NewY, NewYsigma, dims(DS); xnames=Xnames(DS), ynames=ynames, name=name(DS))
    else
        DataSetType(DS)(xdata(DS), xsigma(DS), NewY, NewYsigma, dims(DS); xnames=Xnames(DS), ynames=ynames, name=name(DS))
    end
end


for (Name, F, TrafoName) in [(:LogYdata, :log, :log),
                            (:Log10Ydata, :log10, :log10),
                            (:ExpYdata, :exp, :exp),
                            (:Exp10Ydata, :exp10, :exp10),
                            (:SqrtYdata, :sqrt, :sqrt),
                            (:BiLogYdata, :BiLog, :BiLog),
                            (:BiExpYdata, :BiExp, :BiExp),
                            (:BiRootYdata, :BiRoot, :BiRoot),
                            (:BiPowerYdata, :BiPower, :BiPower),]
    @eval begin
        """
            $($Name)(DM::AbstractDataModel) -> AbstractDataModel
            $($Name)(DS::AbstractDataSet) -> AbstractDataSet
        Returns a modified `DataModel` or dataset object where $($TrafoName) has been applied component-wise to the y-variables both in the data as well as for the model.
        The uncertainties are computed via linearized error propagation through the given transformation.
        """
        $Name(DM::Union{AbstractDataModel,AbstractDataSet}; kwargs...) = TransformYdata(DM, y->broadcast($F,y), "$($TrafoName)"; kwargs...)
        """
            $($Name)(DM::AbstractDataModel, idxs::BoolVector) -> AbstractDataModel
            $($Name)(DS::AbstractDataSet, idxs::BoolVector) -> AbstractDataSet
        Returns a modified `DataModel` or dataset object where $($TrafoName) has been applied to the components `i` of the y-variables for which `idxs[i]==true` both in the data as well as for the model.
        The uncertainties are computed via linearized error propagation through the given transformation.
        """
        function $Name(DM::Union{AbstractDataModel,AbstractDataSet}, idxs::BoolVector; kwargs...)
            @assert length(idxs) == ydim(DM) && ydim(DM) > 1
            TransformYdata(DM, y->_Apply(y, $F, idxs); ynames=_Apply(ynames(DM), (y->"$($TrafoName)("*y*")"), idxs), kwargs...)
        end
        export $Name
    end
end


# in-place
EmbedModelXPin(model::Function, Emb::Function) = XPEmbeddedModel(y, x, θ::AbstractVector; kwargs...) = ((X,P)=Emb(x,θ);    model(y, X, P; kwargs...))
# out-of-place
EmbedModelXPout(model::Function, Emb::Function) = XPEmbeddedModel(x, θ::AbstractVector; kwargs...) = ((X,P)=Emb(x,θ);    model(X, P; kwargs...))

"""
    EmbedModelXP(model::Function, Emb::Function)
Embeds the independent variables of a model function via `newmodel(x,θ) = oldmodel(Emb(x,θ)...)`.
"""
EmbedModelXP(M::ModelMap, Emb::Function, Inplace::Bool=isinplacemodel(M)) = ModelMap((Inplace ? EmbedModelXPin : EmbedModelXPout)(M.Map, Emb), M; Meta=_DropMetaDE(M.Meta))
EmbedModelXP(model::Function, Emb::Function, Inplace::Bool=isinplacemodel(model)) = (Inplace ? EmbedModelXPin : EmbedModelXPout)(model, Emb)


# Provided by ModelingToolkitExt
SystemTransform() = throw("Need to load ModelingToolkitBase.jl first to use SystemTransform!")


IsDEbased(F::Function) = occursin("DEmodel", string(nameof(typeof(F))))
IsDEbased(F::ModelMap) = IsDEbased(F.Map)
IsDEbased(DM::AbstractDataModel) = IsDEbased(Predictor(DM))

# Convert Vector to ComponentVector if required to retain type-stability
function GetComponentVectorEmbedding(P::ComponentVector)
    Ax = typeof(getaxes(P))
    ConvertToComponentVector(X::ComponentVector{T}) where T<:Number = X
    ConvertToComponentVector(X::AbstractVector{T}) where T<:Number  = convert(ComponentVector{T, Vector{T}, Ax}, X)
end
