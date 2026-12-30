


GetH(x) = (suff(x) == BigFloat) ? convert(BigFloat,exp10(-precision(BigFloat)/10)) : 1e-6

# import DerivableFunctions: suff
suff(x::DataFrame) = suff(x[1,1])
suff(x::T) where T<:Measurement = T

floatify(x::AbstractArray{<:AbstractFloat}) = x;   floatify(x::AbstractArray) = float.(x)
floatify(x::AbstractFloat) = x;                     floatify(x::Number) = float(x)
floatify(x) = float.(x)

"""
    isloaded(Module::Symbol) -> Bool
Checks if module with name `Module` was already loaded at runtime.
"""
isloaded(Module::Symbol) = any(S->isequal(Module, Symbol(S)), values(Base.loaded_modules))

"""
    Unpack(Z::AbstractVector{S}) where S <: Union{AbstractVector,Tuple} -> Matrix
Converts vector of vectors to a matrix whose n-th column corresponds to the n-th component of the inner vectors.
"""
@inline function Unpack(Z::AbstractVector{S}) where S <: Union{AbstractVector{<:Number},Tuple}
    N = length(Z);      M = length(Z[1])
    A = Matrix{suff(Z)}(undef, N, M)
    @inbounds for i in Base.OneTo(N)
        for j in Base.OneTo(M)
            A[i,j] = Z[i][j]
        end
    end;    A
end
Unpack(Z::AbstractVector{<:Number}) = Z

Unwind(M::AbstractMatrix{<:Number}) = Unwind(collect(eachrow(M)))
Unwind(X::AbstractVector{<:AbstractVector{<:Number}}) = reduce(vcat, X)
Unwind(X::AbstractVector{<:Number}) = X


function Windup(X::AbstractVector{<:Union{Number,Missing}}, n::Int)
    @boundscheck @assert length(X) % n == 0 "Got length(X)=$(length(X)) and n=$n"
    n < 2 ? X : collect(Iterators.partition(X, n))
end

UnpackWindup(X::AbstractVector{<:Union{Number,Missing}}, dim::Int) = (@assert length(X)%dim==0;  permutedims(reshape(X, (dim,:))))


ToCols(M::AbstractMatrix) = Tuple(view(M,:,i) for i in axes(M,2))


ValToBool(x::Val{true}) = true
ValToBool(x::Val{false}) = false

negate!(x::Union{T, AbstractArray{T}}) where T<:Number = (x .*= -one(T))
negate(x::Union{T, AbstractArray{T}}) where T<:Number = -x
Negate(F::Function) = negate∘F
Negate!!(F!::Function) = (x, args...; kwargs...) -> (F!(x, args...; kwargs...);     negate!(x))
NegateBoth(F::Function) = MergedMethods(Negate(F), Negate!!(F))


for (operator, Func, NameString) in [
        (:⊕, :(Base.:+), "plus"),
        (:⊖, :(Base.:-), "minus"),
        (:⊗, :(Base.:*), "multiplication"),
        (:⨸, :(Base.:/), "division"),
    ]
    @eval begin
        """
            $($operator)(F::Function, G::Function) = (args...; kwargs...) -> F(args...; kwargs...) .$($Func) G(args...; kwargs...)
            $($operator)(F::Function, N::Nothing) = F
        Pointwise $($NameString) for functions.
        """
        $operator(F::Function, G::Function) = (args...; kwargs...) -> broadcast($Func, F(args...; kwargs...), G(args...; kwargs...))
        $operator(F::Function, ::Nothing) = F
        $operator(::Nothing, F::Function) = F
    end
end


function GetMethod(tol::Real, useimplicit::Bool=true; autodiff=ADTypes.AutoFiniteDiff(), kwargs...)
    @assert tol > 0
    if useimplicit
        tol < 1e-11 ? AutoVern9(Rodas5(; autodiff, kwargs...)) : tol < 1e-8 ? AutoVern7(Rodas5(; autodiff, kwargs...)) : AutoTsit5(Rosenbrock23(; autodiff, kwargs...))
    else
        tol < 1e-11 ? Vern9(; kwargs...) : tol < 1e-8 ? Vern7(; kwargs...) : Tsit5(; kwargs...)
    end
end

# For ODE-based models, lower order methods in integral curve generation perform better.
function GetBoundaryMethod(tol::Real, DM::Union{AbstractDataModel,Nothing}=nothing)
    # if IsDEbased(DM)
        tol > 1e-9 ? BS3() : Tsit5()
    # else
    #     GetMethod(tol)
    # end
end


# Check for length
# PromoteStatic(X::SArray, inplace::Bool=true) = inplace ? _PromoteMutable(X) : X
PromoteStatic(X::AbstractArray{<:BigFloat}, inplace::Bool=true) = X
PromoteStatic(X::Number, inplace::Bool=true) = X
PromoteStatic(X::AbstractArray, inplace::Bool=true) = length(X) > 90 ? X : PromoteStatic(X, Val(inplace))

# No checking for length
PromoteStatic(X::AbstractArray, mutable::Val{true}) = _PromoteMutable(X)
PromoteStatic(X::AbstractArray, mutable::Val{false}) = _PromoteStatic(X)

_PromoteMutable(X::AbstractVector, Length=length(X)) = MVector{Length}(X)
_PromoteMutable(X::AbstractArray, Size=size(X)) = MArray{Tuple{Size...}}(X)
_PromoteStatic(X::AbstractVector, Length=length(X)) = SVector{Length}(X)
_PromoteStatic(X::AbstractArray, Size=size(X)) = SArray{Tuple{Size...}}(X)

"""
    IndVec(X::AbstractVector{<:Bool})
Turn `Bool` vector into vector of integer indices.
"""
IndVec(X::AbstractVector{<:Bool}) = [i for i in eachindex(X) if X[i]]
IndVec(X::AbstractVector{<:Int}) = X


DeStatic(X::AbstractArray{T,N}) where T <: Number where N = convert(Array{T, N}, X)
DeStatic(X::Array{T,N}) where T <: Number where N = X


# Return type of DataSet without specialized parametrization
DataSetType(DS::AbstractDataSet) = typeof(DS)
DataSetType(DS::DataSet) = DataSet
DataSetType(DS::DataSetExact) = DataSetExact
DataSetType(DS::CompositeDataSet) = CompositeDataSet
DataSetType(DS::GeneralizedDataSet) = GeneralizedDataSet


## Originally used det(F) > 0 but det numerically less accurate and gives false positives
NotPosDef(F::AbstractMatrix; Fast::Bool=false, kwargs...) = Fast ? (!isposdef(F) || !(det(F) > 0)) : NotPosDefSlow(F; kwargs...)
## > 10x slower but more accurate and can choose flexible threshold:
NotPosDefSlow(F::AbstractMatrix; threshold::Real=1e-10) = length(eigen(Symmetric(F), -Inf, threshold).values) > 0

# Surely, this can be made more efficient?
SplitAfter(n::Int) = X->(view(X,1:n), view(X,n+1:length(X)))


const DiffArray{N,D} = Union{AbstractArray{<:N, D}, DiffCache{<:AbstractArray{<:N, D}}}
const DiffVector{N<:Number} = DiffArray{N, 1}
const DiffMatrix{N<:Number} = DiffArray{N, 2}

## Extend get_tmp to three arguments and determine wether to get tmp based on second or third argument
UnrollCache(dc, u, v::Union{T,AbstractArray{T},AbstractArray{<:AbstractArray{T}}}) where T<:ForwardDiff.Dual = UnrollCache(dc, v)
UnrollCache(dc, u, v) = UnrollCache(dc, u)
UnrollCache(dc, u) = PreallocationTools.get_tmp(dc, u)
# Overload to do nothing if first arg not DiffCache
UnrollCache(dc::AbstractArray, u) = dc

# UnrollCache(N::Nothing, u, v) = N
UnrollCache(N::Nothing, u) = N


"""
    invert(F::Function, x::Number; tol::Real=GetH(x)) -> Real
Finds ``z`` such that ``F(z) = x`` to a tolerance of `tol` for continuous ``F`` using Roots.jl. Ideally, `F` should be monotone and there should only be one correct result.
"""
function invert(F::Function, x::T, Domain::Tuple{<:Number,<:Number}=(zero(T), 1e4*one(T));
                    tol::Real=GetH(x), meth::Roots.AbstractUnivariateZeroMethod=Roots.Order1(), kwargs...) where T<:Number
    @assert Domain[1] < Domain[2] && isfinite(Domain[2])
    try
        if meth isa Roots.AbstractNonBracketing
            Roots.find_zero(z-> F(z) - x, 0.5one(T), meth; xatol=tol, kwargs...)
        else
            Roots.find_zero(z-> F(z) - x, Domain, meth; xatol=tol, kwargs...)
        end
    catch err
        @warn "invert() errored: $(nameof(typeof(err))). Assuming result is bracketed by $Domain and falling back to Bisection-like method."
        Roots.find_zero(z-> F(z) - x, Domain, Roots.AlefeldPotraShi(); xatol=tol, kwargs...)
    end
end
# function invert(F::Function, x::T; tol::Real=GetH(x)*100, meth::Roots.AbstractUnivariateZeroMethod=Order1()) where T<:Number
#     find_zero(z-> F(z) - x, 0.8one(T), meth; xatol=tol)
# end


"""
    ConfAlpha(n::Real)
Probability volume outside of a confidence interval of level n⋅σ where σ is the standard deviation of a normal distribution.
"""
ConfAlpha(n::Number; kwargs...) = 1 - ConfVol(n; kwargs...)

"""
    ConfVol(n::Real)
Probability volume contained in a confidence interval of level n⋅σ where σ is the standard deviation of a normal distribution.
"""
function ConfVol(n::Number; verbose::Bool=true, kwargs...)
    if abs(n) ≤ 8
        erf(n / sqrt(2))
    else
        verbose && @info "ConfVol: Float64 precision insufficient for n=$n. Returning BigFloat instead."
        ConfVol(BigFloat(n))
    end
end
ConfVol(n::BigFloat; kwargs...) = erf(n / sqrt(BigFloat(2)))
ConfVol(n::Int; kwargs...) = ConfVol(float(n); kwargs...)

InvConfVol(q::Number; kwargs...) = sqrt(2) * erfinv(q)
InvConfVol(x::BigFloat; tol::Real=GetH(x)) = invert(ConfVol, x; tol=tol)

ChisqCDF(k::Number, x::Int) = ChisqCDF(k, float(x))
ChisqCDF(k::Number, x::T) where T<:Number = gamma_inc(T(k)/2, x/2, 0)[1]
# ChisqCDF(k::Int, x::Real) = cdf(Chisq(k), x)
# ChisqCDF(k::Int, x::BigFloat) = gamma_inc(BigFloat(k)/2., x/2., 0)[1]

InvChisqCDF(k::Number, p::Int; kwargs...) = InvChisqCDF(k, floatify(p))
InvChisqCDF(k::Number, p::T; kwargs...) where T<:Number = 2gamma_inc_inv(T(k)/2, p, 1-p)
InvChisqCDF(k::Number, p::T; maxval::Real=1e4, Domain::Tuple{Real,Real}=(zero(T), maxval*one(T)), kwargs...) where T<:BigFloat = invert(x->ChisqCDF(k, x), p, Domain; kwargs...)



FDistCDF(x::Int, d1::Number, d2::Number) = FDistCDF(floatify(x), d1, d2)
# Careful, often needs an additional factor of d1 (i.e. dof) multiplied additionally for comparability against chi^2
FDistCDF(x::T, d1::Number, d2::Number) where T<:Number = beta_inc(T(d1)/2, T(d2)/2, d1*x/(d1*x + d2))[1]

InvFDistCDF(x::Int, d1::Number, d2::Number; kwargs...) = InvFDistCDF(floatify(x), d1, d2; kwargs...)
function InvFDistCDF(x::T, d1::Number, d2::Number; kwargs...) where T<:Number
    y = beta_inc_inv(T(d1)/2, T(d2)/2, x)[1]
    (T(d2) / T(d1)) * y / (one(T) - y)
end
InvFDistCDF(x::T, d1::Number, d2::Number; maxval::Real=1e4, Domain::Tuple{Real,Real}=(zero(T), maxval*one(T)), kwargs...) where T<:BigFloat = invert(w->FDistCDF(w, d1, d2), x, Domain; kwargs...)



# erf(n/sqrt(2)) for large x via the upper tail asymptotic series
function log_erf_TailApprox(x::Real)
    invx2 = 1 / abs2(x)
    # 1 - 1/x^2 + 3/x^4 - 15/x^6 + 105/x^8 - 945/x^10 + 10395/x^12
    poly = 1 - invx2 + 3*invx2^2 - 15*invx2^3 + 105*invx2^4 - 945*invx2^5 + 10395*invx2^6
    abs2(x)/2 + log(x) + log(pi/2)/2 - log(poly)
end


# InvChisqCDF for large confidence levels q, where given L already assumed to be log_erf result
# Uses fixed point interation to improve accuracy
function InvChisqCDF_logtail(k::Real, L::Real; fixedpoint_iters::Int=3)
    @assert fixedpoint_iters ≥ 1
    a = k / 2;        n = a - 1;        lg = SpecialFunctions.loggamma(a)
    # coefficients from the log of the incomplete-gamma tail expansion
    c1 = n
    c2 = n*(n - 2) / 2
    c3 = n*(n^2 - 6*n + 6) / 3
    c4 = n*(n^3 - 12*n^2 + 34*n - 24) / 4
    c5 = n*(n^4 - 20*n^3 + 110*n^2 - 210*n + 120) / 5
    # initial guess
    t = L + n*log(L) - lg
    # fixed-point refinement
    for _ in 1:fixedpoint_iters
        invt = 1 / t
        t = L + n*log(t) - lg + c1*invt + c2*invt^2 + c3*invt^3 + c4*invt^4 + c5*invt^5
    end;    2t
end

# InvChisqCDF for large confidence levels q, without intermediate calculation of erf, but log_erf instead
# Uses Newton step to improve approximation: for desired g(q) = 0, uses q = q - g(q)/g'(q)
function InvChisqCDFConfVol_Newton(k::Real, x::Real; fixedpoint_iters::Int=3, newton_iters::Int=2)
    L = log_erf_TailApprox(x)
    q = InvChisqCDF_logtail(k, L; fixedpoint_iters=fixedpoint_iters)
    newton_iters < 1 && return q

    d = Distributions.Chisq(k);    u = exp(-L)
    for _ in 1:newton_iters
        # Newton step for ccdf(d, q) = u
        q += (Distributions.ccdf(d, q) - u) / Distributions.pdf(d, q)
    end;    q
end

"""
    icdfThreshold(dof::Real, Confnum::Real; fixedpoint_iters::Int=3, newton_iters::Int=2, kwargs...)
Computes inverse cdf of χ² distribution with `dof` degrees of freedom given confidence level in units of σ, i.e. `icdf((χ_k)^2, erf(n/sqrt(2)))`.
For example, the `2σ` confidence threshold for `k` degrees of freedom is calculated by `icdfThreshold(k, 2)`.
"""
function icdfThreshold(dof::Real, Confnum::Real; fixedpoint_iters::Int=3, newton_iters::Int=2, kwargs...)
    if Confnum < 7
        InvChisqCDF(dof, ConfVol(Confnum); kwargs...)
    else
        # Do not compute intermediate ConfVol result to avoid loss of precision for resulting values close to 1
        InvChisqCDFConfVol_Newton(dof, Confnum; fixedpoint_iters, newton_iters)
    end
end
# absorb kwargs
icdfThreshold(dof::Real, Confnum::BigFloat; fixedpoint_iters::Int=3, newton_iters::Int=2, kwargs...) = InvChisqCDF(dof, ConfVol(Confnum); kwargs...)




for F in [:Sgn, :BiLog, :BiExp,  :BiLog10, :BiExp10,
            :BiRoot, :BiPower, :SoftAbs, :SoftLog]
    @eval $F(m::Missing, args...; kwargs...) = m
end
"""
    Sgn(x::Number) -> Number
Sign function with the right-continuous convention that `Sgn(0) = 1` which means that the derivative is formally defined as zero everywhere.
Most importantly, this helps avoid automatic differentiation issues for functions involving `Sgn` of the argument, where 
derivatives of functions involving `sgn` are discontinuously forced to zero at the origin.
"""
Sgn(x::T) where T<:Number = ifelse(x < 0, -one(T), one(T))
"""
    BiLog(x::Union{T, AbstractVector{T}}; C::Real=one(T)) where T<:Number
Computes bi-symmetric logarithm, which can also be applied to negative numbers
```math
BiLog(x) = \\sgn(x) \\sgn(C) \\cdot \\log(1 + |C| \\cdot |x|)
```
similar to the definition in https://doi.org/10.1088/0957-0233/24/2/027001
The constant `C` controls the slope of the bi-logarithm at zero.
The inverse transformation is given by [`BiExp`](@ref).
"""
BiLog(x::Union{T, AbstractArray{T}}; C::Real=one(T)) where T<:Number = @. Sgn(x) * Sgn(C) * log1p(abs(C)*abs(x))
"""
    BiExp(y::Union{T, AbstractVector{T}}; C::Real=one(T)) where T<:Number
Computes bi-symmetric exponential, which is the inverse transformation to [`BiLog`](@ref)
```math
BiExp(y) = \\sgn(y) \\cdot 1/C \\cdot (\\exp(|y|) - 1)
```
similar to the definition in https://doi.org/10.1088/0957-0233/24/2/027001
The constant `C` controls the slope of the bi-logarithm at zero, i.e. the bi-exponential has slope `1/C`.
"""
BiExp(y::Union{T, AbstractArray{T}}; C::Real=one(T)) where T<:Number = @. Sgn(y) * inv(C) * (exp(abs(y)) - one(T))
"""
    BiLog10(x::Union{T, AbstractVector{T}}; C::Real=one(T)) where T<:Number
Computes bi-symmetric logarithm of base 10, which can also be applied to negative numbers
```math
BiLog10(x) = \\sgn(x) \\sgn(C) \\cdot \\log_{10}(1 + |C| \\cdot |x|)
```
similar to the definition in https://doi.org/10.1088/0957-0233/24/2/027001
The constant `C` controls the slope of the bi-logarithm at zero.
The inverse transformation is given by [`BiExp10`](@ref).
"""
BiLog10(x::Union{T, AbstractArray{T}}; C::Real=one(T)) where T<:Number = @. Sgn(x) * Sgn(C) * log10(1 + abs(C)*abs(x))
"""
    BiExp10(y::Union{T, AbstractVector{T}}; C::Real=one(T)) where T<:Number
Computes bi-symmetric exponential of base 10, which is the inverse transformation to [`BiLog10`](@ref)
```math
BiExp10(y) = \\sgn(y) \\cdot 1/C \\cdot (\\exp10(|y|) - 1)
```
similar to the definition in https://doi.org/10.1088/0957-0233/24/2/027001
The constant `C` controls the slope of the bi-logarithm at zero, i.e. the bi-exponential has slope `1/C`.
"""
BiExp10(y::Union{T, AbstractArray{T}}; C::Real=one(T)) where T<:Number = @. Sgn(y) * inv(C) * (exp10(abs(y)) - one(T))

"""
    BiRoot(x::Union{T, AbstractVector{T}}, m::Real=2.0; C::Real=one(T)) where T<:Number
Computes bi-symmetric `m`-th root, which is the inverse transformation to [`BiPower`](@ref) in such a way that the slope is `C` at the origin:
```math
BiRoot_m(x) = \\sgn(x) \\sgn(C) \\cdot ((1 + m \\cdot |C| \\cdot |x|)^{1/m} -1)
```
The bi-symmetric root and power are inspired by the bi-symmetric logarithm in https://doi.org/10.1088/0957-0233/24/2/027001
"""
BiRoot(x::Union{T, AbstractArray{T}}, m::Real=2.0; C::Real=one(T)) where T<:Number = @. Sgn(x) * Sgn(C) * (exp(log1p(m * abs(C) * abs(x))/m) - one(T))
"""
    BiPower(y::Union{T, AbstractVector{T}}, m::Real=2.0; C::Real=one(T)) where T<:Number
Computes bi-symmetric `m`-th power, which is the inverse transformation to [`BiRoot`](@ref) in such a way that the slope of [`BiPower`](@ref) is `1/C` at the origin (i.e. the slope of the original [`BiRoot`](@ref) is `C`):
```math
BiPower_m(y) = \\sgn(x) \\cdot (m C)^{-1} \\cdot ((1 + |y|)^m - 1)
```
The bi-symmetric root and power are inspired by the bi-symmetric logarithm in https://doi.org/10.1088/0957-0233/24/2/027001
"""
BiPower(y::Union{T, AbstractArray{T}}, m::Real=2.0; C::Real=one(T)) where T<:Number = @. Sgn(y) * inv(m * C) * (exp(m * log1p(abs(y))) - one(T))


"""
    SoftAbs(x::Union{T, AbstractVector{T}}; eps::Real=1e-100) where T<:Number
Computes differentiable approximation of absolute value function `abs` as `sqrt(abs2(x) + eps)`.
"""
SoftAbs(x::Union{T, AbstractArray{T}}; eps::Real=1e-100) where T<:Number = @. sqrt(abs2(x) + eps)
"""
    SoftLog(x::Union{T, AbstractVector{T}}; eps::Real=1e-20) where T<:Number
Computes `log(x + eps)` to avoid `NaN` errors in automatic differentiation.
"""
SoftLog(x::Union{T, AbstractArray{T}}; eps::Real=1e-20) where T<:Number = @. log(x + eps)
"""
    SoftNorm(x::Union{T, AbstractVector{T}}; eps::Real=1e-100) where T<:Number
Computes differentiable approximation of 1-norm `sum∘abs` as `sqrt(sum(abs2,x) + eps)`.
"""
SoftNorm(x::AbstractArray{<:Number}; eps::Real=1e-100) = sqrt(sum(abs2, x) + eps)


"""
    muladd!(C, M, X, Y)
C = M*X + Y
"""
muladd!(C, M, X, Y) = (mul!(C, M, X);   C .+= Y;    C)



import Base.==
==(DS1::DataSet, DS2::DataSet) = xdata(DS1) ≈ xdata(DS2) && ydata(DS1) ≈ ydata(DS2) && yInvCov(DS1) ≈ yInvCov(DS2)
==(DS1::DataSetExact, DS2::DataSet) = DS2 == DS1
function ==(DS1::DataSet, DS2::DataSetExact)
    if !(xdist(DS2) isa InformationGeometry.Dirac && ydist(DS2) isa MvNormal)
        return false
    elseif xdata(DS1) ≈ xdata(DS2) && ydata(DS1) ≈ ydata(DS2) && yInvCov(DS1) ≈ yInvCov(DS2)
        return true
    else
        false
    end
end
==(DS1::AbstractDataSet, DS2::AbstractDataSet) = xdist(DS1) ≈ xdist(DS2) && ydist(DS1) ≈ ydist(DS2)


function ==(DM1::AbstractDataModel, DM2::AbstractDataModel)
    pdim(DM1) != pdim(DM2) && return false
    @inline DataDisagreement(DM1::DataModel, DM2::DataModel) = Data(DM1) != Data(DM2)
    @inline DataDisagreement(DM1::AbstractDataModel, DM2::AbstractDataModel) = false
    DataDisagreement(DM1, DM2) && return false
    z1, z2 = MLE(DM1) .+ rand(length(MLE(DM1))), MLE(DM1) .+ rand(length(MLE(DM1)))
    !(EmbeddingMap(DM1, z1) ≈ EmbeddingMap(DM2, z1) && EmbeddingMap(DM1, z2) ≈ EmbeddingMap(DM2, z2)) && return false
    !(EmbeddingMatrix(DM1, z1) ≈ EmbeddingMatrix(DM2, z1) && EmbeddingMatrix(DM1, z2) ≈ EmbeddingMatrix(DM2, z2)) && return false
    !(loglikelihood(DM1, z1) ≈ loglikelihood(DM2, z1) && Score(DM1, z1) ≈ Score(DM2, z1)) && return false
    return true
end


"""
    GetArgSize(model::ModelOrFunction; max::Int=200)
Returns tuple `(xdim,pdim)` associated with the method `model(x,p)`.
"""
GetArgSize(model::Function; inplace::Bool=isinplacemodel(model), max::Int=MaxArgLen) = GetArgSize(model, Val(inplace); max=max)
function GetArgSize(model::Function, inplace::Val{false}; max::Int=MaxArgLen)
    try return (1, GetArgLength(p->model(rand(),p); max=max)) catch; end
    for i in 2:max-1
        try return (i,GetArgLength(p->model(rand(i),p); max=max)) catch; end
    end
    try return (max,GetArgLength(p->model(rand(max),p); max=max)) catch E; 
        throw("Wasn't able to find config for max=$max. Last error thrown was: $E")
    end
end
function GetArgSize(model!::Function, inplace::Val{true}; max::Int=MaxArgLen)
    try return (1, GetArgLength((Res,p)->model!(Res,rand(),p); max=max)) catch; end
    for i in 2:max-1
        try return (i,GetArgLength((Res,p)->model!(Res,rand(i),p); max=max)) catch; end
    end
    try return (max,GetArgLength((Res,p)->model!(Res,rand(max),p); max=max)) catch E;
        throw("Wasn't able to find config for max=$max. Last error thrown was: $E")
    end
end
GetArgSize(model::ModelMap; inplace::Bool=false, max::Int=MaxArgLen) = (model.xyp[1], model.xyp[3])


# overload non-static out-of-place method
normalize(x::AbstractVector{<:Number}) = x ./ norm(x)
function normalizeVF(u::AbstractVector{<:Number}, v::AbstractVector{<:Number}, scaling::Real=1.0)
    newu = u;    newv = v
    for i in eachindex(u)
        factor = sqrt(u[i]^2 + v[i]^2)
        newu[i] = (scaling/factor)*u[i]
        newv[i] = (scaling/factor)*v[i]
    end
    newu, newv
end
function normalizeVF(u::AbstractVector{<:Number},v::AbstractVector{<:Number},PlanarCube::HyperCube,scaling::Real=1.0)
    length(PlanarCube) != 2 && throw("normalizeVF: Cube not planar.")
    newu = u;    newv = v
    Widths = CubeWidths(PlanarCube) |> normalize
    for i in eachindex(u)
        factor = sqrt(u[i]^2 + v[i]^2)
        newu[i] = (scaling/factor)*u[i] * Widths[1]
        newv[i] = (scaling/factor)*v[i] * Widths[2]
    end
    newu, newv
end


"""
    SafeCholesky(M::AbstractMatrix) -> Cholesky
Cholesky decomposition `M = U' * U` which also works if the symmetric matrix `M` is only positive semi-definite, e.g. for covariances where some components have no uncertainty.
The regular `cholesky` is used whenever it succeeds. Otherwise, the factor is computed from the eigendecomposition, where negative eigenvalues are attributed to rounding errors and set to zero.
If `M` contains non-finite values and cannot be decomposed, the diagonal of `U` is `Inf`.
"""
function SafeCholesky(M::AbstractMatrix)
    C = cholesky(Symmetric(M); check=false)
    issuccess(C) && return C
    all(isfinite, M) || return Cholesky(UpperTriangular(Matrix(Diagonal(fill(oftype(float(M[1]), Inf), size(M,1))))))
    D, V = eigen(Symmetric(M))
    R = qr(Diagonal(sqrt.(max.(D, 0))) * V').R
    # Signs of rows are arbitrary in QR, choose non-negative diagonal as in regular cholesky
    Cholesky(UpperTriangular(Diagonal(ifelse.(signbit.(diag(R)), -1, 1)) * R))
end


"""
    ConservativeInverse(F::AbstractMatrix; threshold::Real=1e-10, Safe::Bool=false, PreserveSubmatrix::Bool=true, Impute::Real=Inf, kwargs...)
Computes inverse of symmetric matrix `F` based on Eigendecomposition by eliminating degenerate eigendirections with eigenvalue smaller than `threshold`.
In order to retain conservative estimates on the diagonal of the resulting inverse, the value `Inf` is imputed for the diagonal entry corresponding to the degenerate direction.

If `Safe=false`, infinite values are only imputed for parameters which are structurally non-identifiable themselves, i.e. about which no information contained in the data.
However, as a secondary effect, many more parameters than these can also exhibit flat profile likelihoods, if their effects are related to (and can be compensated for by) the degenerate parameters.
Nevertheless, upon fixing or removing the purely degenerate parameters, the additional parameters whose profiles were only flat as a secondary effect become structurally identifiable.
For `Safe=true`, infinite values are also imputed for any parameters related to the degenerate parameters, whose profiles may be secondarily affected.
"""
function ConservativeInverse(F::AbstractMatrix, Threshold::Real=1e-10; threshold::Real=Threshold, PreserveSubmatrix::Bool=true, kwargs...)
    (PreserveSubmatrix ? ConservativeInversePreserving : ConservativeInverseNonPreserving)(F; threshold, kwargs...)
end

function ConservativeInversePreserving(Fraw::AbstractMatrix; Impute::Real=Inf, threshold::Real=1e-10, AffectedThreshold::Real=threshold, 
                        Safe::Bool=false, F::AbstractMatrix=Symmetric(Fraw), Inv::Function=(M; kwargs...)->inv(M))
    @assert threshold > 0 && AffectedThreshold > 0
    ## Compute only partial eigen decomposition for spectrum between (-Inf,1e-10]
    D, Vt = eigen(F, -Inf, threshold)
    length(D) == 0 && return inv(F)
    # For Safe == true consider all component coupled to degenerate direction affected and impute Inf
    # For Safe == false only consider most strongly coupled component per degenerate eigenvalue as affected
    AllAffected(v::AbstractVector) = abs.(v) .> AffectedThreshold
    MaxAffected(v::AbstractVector) = (f = findmax(abs, v)[1];   map(isequal(f)∘abs, v))
    AffectedInds = Safe ? AllAffected : MaxAffected
    IndAffected = AffectedInds(view(Vt,:,1))
    for j in 2:length(D)
        IndAffected .= IndAffected .|| AffectedInds(view(Vt,:,j))
    end
    all(IndAffected) && return Diagonal(Fill(Impute, size(F,1)))
    R = zeros(size(F))
    # Compute inverse of positive definite submatrix
    R[.!IndAffected,.!IndAffected] = Inv(Symmetric(@view F[.!IndAffected, .!IndAffected]); Impute, threshold, Safe, Inv)
    # Impute Infs into result
    for k in IndVec(IndAffected)    R[k,k] = Impute    end;    R
end

# Values on diagonal not equivalent to values of inverted submatrix but more stable
# Cannot reuse Eigendecomposition of original F to help compute inverted submatrix since masking eigenvectors destroys their orthogonality
function ConservativeInverseNonPreserving(Fraw::AbstractMatrix; Impute::Real=Inf, threshold::Real=1e-10, AffectedThreshold::Real=threshold, 
                        Safe::Bool=false, F::AbstractMatrix=Symmetric(Fraw), kwargs...)
    @assert threshold > 0 && AffectedThreshold > 0;    D, Vt = eigen(F; sortby=-);   i = findfirst(x-> threshold>x, D);    isnothing(i) && return inv(F)
    # Throw away degenerate eigendirections in inverse
    D[i:end] .= 0.0;    for j in 1:i-1    D[j] = inv(D[j])    end
    # Compute inverse
    R = Vt * Diagonal(D) * Vt'
    AllAffected(v::AbstractVector) = IndVec(abs.(v) .> AffectedThreshold)
    MaxAffected(v::AbstractVector) = IndVec((f = findmax(abs, v)[1];   map(isequal(f)∘abs, v)))
    AffectedInds = Safe ? AllAffected : MaxAffected
    MutateDiagonal!(R::AbstractMatrix, inds::AbstractVector{<:Int}) = for k in inds     R[k,k] = Impute     end
    for j in i:length(D)
        # Which diagonal entry of inverse corresponds most strongly to degenerate eigendirection?
        MutateDiagonal!(R, AffectedInds(view(Vt, :, j)))
    end;    R
end


"""
    ClipArray(X::AbstractArray{T}, value::T=maximum(X); ClipperBool::Function=isequal(value), Impute::T=zero(T))
Clips elements of array `X` for which `ClipperBool` evaluates to `true` to value specified by `Impute`.
"""
ClipArray(X, args...; kwargs...) = (Res = copy(X);    ClipArray!(Res, args...; kwargs...);    Res)
function ClipArray!(X::AbstractArray{T}, value::T=maximum(X); ClipperBool::Function=isequal(value), Impute::T=zero(T)) where T<:Number
    @inbounds for i in eachindex(X)
        ClipperBool(X[i]) && (X[i] = Impute)
    end
end

"""
    ClipArrayCross(X::AbstractMatrix{T}, value::T=maximum(X); ClipperBool::Function=isequal(value), Impute::T=zero(T))
Clips columns and rows of matrix `X` for which application of `ClipperBool` to diagonal evaluates to `true` to value specified by `Impute`.
"""
ClipArrayCross(X, args...; kwargs...) = (Res = copy(X);    ClipArrayCross!(Res, args...; kwargs...);    Res)
function ClipArrayCross!(X::AbstractMatrix{T}, value::T=maximum(X); ClipperBool::Function=isequal(value), Impute::T=zero(T)) where T<:Number
    @assert size(X,1) == size(X,2)
    @inbounds for i in axes(X,1)
        ClipperBool(X[i,i]) && (X[i,:] .= Impute;   X[:,i] .= Impute)
    end
end


"""
    WeightedAverage(x::AbstractVector{<:Union{Number,AbstractVector{<:Number}}}, weights::AbstractVector{<:Number})
Computes weighted average of `x`.
"""
function WeightedAverage(x::AbstractVector{<:Union{Number,AbstractVector{<:Number}}}, weights::AbstractVector{<:Number})
    @boundscheck @assert length(x) == length(weights)
    sum(abs.(weights) .* x) / sum(abs, weights)
end

"""
    WeightedCovariance(x::AbstractVector{XT}, weights::AbstractVector{<:Number}, x̄::XT=WeightedAverage(x,weights); BiasCorrection::Bool=true)
Computes weighted covariance associated with weighted average `x̄` of `x`.
"""
function WeightedCovariance(x::AbstractVector{XT}, weights::AbstractVector{<:Number}, x̄::XT=WeightedAverage(x,weights); BiasCorrection::Bool=true) where XT <: Union{Number, AbstractVector{<:Number}}
    @boundscheck @assert length(x) == length(weights)
    W = sum(abs, weights);    R = zeros(eltype(x̄), length(x̄), length(x̄));    Rcache = similar(R);     xcache = zeros(eltype(x̄), length(x̄))
    @inbounds for i in eachindex(x)
        xcache .= x[i] .- x̄
        mul!(Rcache, xcache, xcache')
        R .+= abs(weights[i]) .* Rcache
    end
    if BiasCorrection
        R .*= W / (W^2 - dot(weights,weights))
    else
        R ./= W
    end;    R
end


"""
    WeightedStandardError(x::AbstractVector{XT}, weights::AbstractVector{<:Number}, x̄::XT=WeightedAverage(x,weights))
Computes the covariance matrix of the weighted average `x̄` of `x` (not its square root).
"""
function WeightedStandardError(x::AbstractVector{<:Union{Number,AbstractVector{<:Number}}}, weights::AbstractVector{<:Number}, args...; BiasCorrection::Bool=true, kwargs...)
    @assert BiasCorrection
    @boundscheck @assert length(x) == length(weights)
    dot(weights, weights) / sum(abs, weights)^2 .* WeightedCovariance(x, weights, args...; kwargs...)
end


"""
    WeightedThirdCentralMoment(x::AbstractVector{XT}, weights::AbstractVector{<:Number}, x̄::XT=WeightedAverage(x,weights); BiasCorrection::Bool=true)
Computes the weighted third central moment.
"""
function WeightedThirdCentralMoment(x::AbstractVector{XT}, weights::AbstractVector{<:Number}, x̄::XT=WeightedAverage(x,weights); BiasCorrection::Bool=true) where XT <: Union{Number, AbstractVector{<:Number}}
    @boundscheck @assert length(x) == length(weights)
    W = sum(abs, weights);    R = zeros(eltype(x̄), length(x̄), length(x̄), length(x̄));    xcache = zeros(eltype(x̄), length(x̄))
    @inbounds for n in eachindex(x)
        xcache .= x[n] .- x̄;    wn = abs(weights[n])
        @inbounds for i in eachindex(x̄), j in eachindex(x̄), k in eachindex(x̄)
            R[i, j, k] += wn * xcache[i] * xcache[j] * xcache[k]
        end
    end
    if BiasCorrection
        W2 = dot(weights, weights)
        W3 = sum(w->abs(w)^3, weights)
        R .*= W^2 / (W^3 - 3W*W2 + 2W3)
    else
        R ./= W
    end;    R
end




"""
    BlockMatrix(M::AbstractMatrix, N::Int)
Returns matrix which contains `N` many blocks of the matrix `M` along its diagonal.
"""
function BlockMatrix(M::AbstractMatrix, N::Int)
    Res = zeros(eltype(M), size(M,1)*N, size(M,2)*N)
    @inbounds for i in 1:N
        Res[((i-1)*size(M,1) + 1):(i*size(M,1)),((i-1)*size(M,2) + 1):(i*size(M,2))] .= M
    end;    Res
end
BlockMatrix(M::DiagonalType, N::Int) = Diagonal(repeat(M.diag, N))

"""
    BlockMatrix(A::AbstractMatrix, B::AbstractMatrix)
Constructs blockdiagonal matrix from `A` and `B`.
"""
function BlockMatrix(A::AbstractMatrix{T}, B::AbstractMatrix{S}) where {T<:Number, S<:Number}
    # Promote to common eltype instead of union
    Res = zeros(promote_type(T,S), size(A,1)+size(B,1), size(A,2)+size(B,2))
    Res[1:size(A,1), 1:size(A,2)] .= A
    Res[size(A,1)+1:end, size(A,2)+1:end] .= B
    Res
end
BlockMatrix(A::DiagonalType, B::DiagonalType) = Diagonal(vcat(A.diag, B.diag))
BlockMatrix(A::AbstractMatrix, B::AbstractMatrix, args...) = BlockMatrix(BlockMatrix(A,B), args...)

BlockMatrix(X::AbstractVector{<:AbstractVector}) = Diagonal(Reduction(X))
BlockMatrix(X::AbstractVector{<:DiagonalType}) = Diagonal(mapreduce(x->x.diag, vcat, X))
BlockMatrix(X::AbstractVector{<:Number}) = Diagonal(X)


function BlockMatrix(As::AbstractVector{<:AbstractMatrix})
    length(As) == 1 && return As[1]
    all(A->A isa DiagonalType, As) && return Diagonal(mapreduce(A->A.diag, vcat, As))
    # Allocate result only once instead of reducing pairwise
    Res = zeros(mapreduce(eltype, promote_type, As), sum(A->size(A,1), As), sum(A->size(A,2), As));    i = j = 0
    for A in As
        Res[i+1:i+size(A,1), j+1:j+size(A,2)] .= A
        i += size(A,1);    j += size(A,2)
    end;    Res
end
# BlockMatrix(As::AbstractVector{<:AbstractMatrix}) = BlockDiagonals(As)

### Overload view for BlockDiagonals to propagate view() to blocks so that specialized methods for BlockDiagonals such as multiplication still apply
function Base.view(B::BlockDiagonal, I, J)
    if size(B, 1) > 30
        CustomView(B, I, J)
    else # Fallback to generic view method
        invoke(view, Tuple{AbstractMatrix,Any,Any}, B, I, J)
    end
end

## Has allocations in view construction, so only results in overall faster multiplication of masked arrays beyond a certain size
function CustomView(B::BlockDiagonal, I::Union{AbstractUnitRange,AbstractVector{<:Integer},AbstractVector{Bool}}, J::Union{AbstractUnitRange,AbstractVector{<:Integer},AbstractVector{Bool}})
    @inline function _block_offsets(B::BlockDiagonal)
        nb = length(B.blocks);    offs = Vector{Int}(undef, nb + 1);    offs[1] = 0
        @inbounds for i in 1:nb
            offs[i+1] = offs[i] + size(B.blocks[i],1)
        end;    offs
    end
    @inline function _normalize_indices(I::AbstractVector{Bool}, n)
        length(I) == n || throw(DimensionMismatch("Boolean mask wrong length"))
        findall(I)
    end
    @inline _normalize_indices(I::Union{AbstractUnitRange,AbstractVector{<:Integer}}, n) = I

    n = size(B,1);    I = _normalize_indices(I, n);    J = _normalize_indices(J, n)
    ## If not sorted, structure is broken
    # !(I isa AbstractUnitRange) && !issorted(I) && return invoke(view, Tuple{AbstractMatrix,Any,Any}, B, I, J)
    # !(J isa AbstractUnitRange) && !issorted(J) && return invoke(view, Tuple{AbstractMatrix,Any,Any}, B, I, J)

    offsets = _block_offsets(B);    nb = length(B.blocks)
    # Determine resulting block type from first surviving block
    new_blocks = nothing;    Vnew = nothing
    i_ptr = firstindex(I);    j_ptr = firstindex(J)

    @inbounds for k in 1:nb
        r0 = offsets[k] + 1
        r1 = offsets[k+1]
        # advance I pointer
        i_start = i_ptr
        while i_ptr ≤ lastindex(I) && I[i_ptr] < r0
            i_ptr += 1
        end
        i_start = i_ptr
        while i_ptr ≤ lastindex(I) && I[i_ptr] ≤ r1
            i_ptr += 1
        end
        i_end = i_ptr - 1
        # advance J pointer
        j_start = j_ptr
        while j_ptr ≤ lastindex(J) && J[j_ptr] < r0
            j_ptr += 1
        end
        j_start = j_ptr
        while j_ptr ≤ lastindex(J) && J[j_ptr] ≤ r1
            j_ptr += 1
        end
        j_end = j_ptr - 1

        hasI = i_start ≤ i_end;    hasJ = j_start ≤ j_end

        if hasI ⊻ hasJ
            # asymmetrical → not block diagonal anymore
            return invoke(view, Tuple{AbstractMatrix,Any,Any}, B, I, J)
        end
        if hasI && hasJ
            local_I = (@view I[i_start:i_end]) .- r0 .+ 1
            local_J = (@view J[j_start:j_end]) .- r0 .+ 1
            blk = view(B.blocks[k], local_I, local_J)

            if new_blocks === nothing
                Vnew = typeof(blk);    new_blocks = Vector{Vnew}()
            end
            push!(new_blocks, blk)
        end
    end;    BlockDiagonal{eltype(B), Vnew}(new_blocks)
end

"""
    FindExtremalNeighboring(X::AbstractVector; Diff::Function=(x,y)->(y-x), Comparison=Base.:>)
Finds extremal changes between neighboring elements of array.
`Diff` is used to measure the change between two neighboring elements `x` and `y`.
`Comparison(NewDiff, OldDiff)` is used to establish an ordering and should return `true` if `NewDiff` is preferential to `OldDiff`.

# Examples
findmax(diff(X))[2] == FindExtremalNeighboring(X::AbstractVector; Comparison=Base.:>)[2]
findmin(diff(X))[2] == FindExtremalNeighboring(X::AbstractVector; Comparison=Base.:<)[2]
"""
function FindExtremalNeighboring(X::AbstractArray{T}; Diff::Function=(x::T,y::T)->(y-x), Comparison=Base.:>) where T<:Number
    maxchange = Diff(X[1],X[2])
    testchange = zero(T)
    ind = 1
    @inbounds for i in 2:length(X)-1
        testchange = Diff(X[i], X[i+1])
        if Comparison(testchange, maxchange)
            ind = i
            maxchange = testchange
        end
    end;    (maxchange, ind)
end

FindMinDiff(X::AbstractArray{<:Number}) = FindExtremalNeighboring(X; Comparison=Base.:<)
FindMaxDiff(X::AbstractArray{<:Number}) = FindExtremalNeighboring(X; Comparison=Base.:>)


SafeView(X::AbstractArray, Inds, args...) = view(X, Inds, args...)
SafeView(X::ComponentVector, Inds) = X[KeepIndex(Inds)]
SafeView(X::ComponentMatrix, Inds1, Inds2) = X[KeepIndex(Inds1),KeepIndex(Inds2)]


"""
    ViewElements(Inds::Union{AbstractArray, Tuple, Colon, Int}) -> Function
Produces a function `X::AbstractArray{<:Number}->view(X, Inds)`` for viewing indices of an array wrapped inside struct for more informative stack traces.
"""
struct ViewElements{Inds} <: Function
    F::Function
    Inds::Union{AbstractArray, Tuple, Colon, Int}
    ViewElements(Inds::AbstractRange) = new{Inds}(X::AbstractArray{<:Number}->SafeView(X, Inds), Inds)
    ViewElements(Inds::Int) = new{Inds}(X::AbstractArray{<:Number}->only(SafeView(X, Inds)), Inds)
    ViewElements(Inds::AbstractArray{<:Int}) = new{Tuple(Inds)}(X::AbstractArray{<:Number}->SafeView(X, Inds), Inds)
    ViewElements(Inds::AbstractArray{<:Bool}) = ViewElements((1:length(Inds))[Inds])
    ViewElements(Inds::NTuple{N,<:Int}) where N = ViewElements(collect(Inds))
    ViewElements(Inds::Colon) = new{Inds}(identity, Inds)
    # could extend this to 2D views later by simply defining further constructors

    # Do not wrap any other and simply use anonymous view
    ViewElements(Inds) = X::AbstractArray{<:Number}->SafeView(X, Inds)
end
(V::ViewElements)(args...; kwargs...) = V.F(args...; kwargs...)



"""
    MergedMethods(OutOfPlace::Union{Nothing,Function}, Inplace!::Union{Nothing,Function}; J=nothing)
Merges the `OutOfPlace` and `Inplace!` methods under a single `Function` so that `OutOfPlace(x)` is called whenever only a single arg is given and `Inplace!(J,x)`
is used whenever the function is called with two arguments.
If `nothing` is given for either function, an appropriate method is generated.
"""
struct MergedMethods{F1<:Function, F2<:Function} <: Function
    OutOfPlace::F1
    Inplace!::F2
    function MergedMethods(::Nothing, Inplace!::Function, args...; OutIn::Tuple=DerivableFunctionsBase._GetArgLengthInPlace(Inplace!), J=nothing, kwargs...)
        FakeOutOfPlace(x::AbstractVector{T}) where T<:Number = (X = !isnothing(J) ? J : (rand(T, OutIn[1]...));   Inplace!(X,x);   X)
        MergedMethods(FakeOutOfPlace, Inplace!, args...; kwargs...)
    end
    function MergedMethods(OutOfPlace::Function, ::Nothing, args...; kwargs...)
        FakeInplace!(J::AbstractArray, x::AbstractVector) = copyto!(J, OutOfPlace(x))
        MergedMethods(OutOfPlace, FakeInplace!, args...; kwargs...)
    end
    MergedMethods(OutOfPlace::F1, Inplace!::F2) where {F1<:Function, F2<:Function} = new{F1,F2}(OutOfPlace, Inplace!)
end
(M::MergedMethods)(x::AbstractVector; kwargs...) = M.OutOfPlace(x; kwargs...)
(M::MergedMethods)(J::AbstractArray, x::AbstractVector; kwargs...) = M.Inplace!(J, x; kwargs...)
# Allow for splitting tuples generated in composition with ∘
(M::MergedMethods)(Tup::Tuple{<:AbstractArray, <:AbstractArray}; kwargs...) = M(Tup[1], Tup[2]; kwargs...)

Base.ComposedFunction(M::MergedMethods, inner::Function) = MergedMethods(M.OutOfPlace∘inner, (J::AbstractArray, x::AbstractVector; kwargs...) -> M.Inplace!(J, inner(x); kwargs...))
Base.ComposedFunction(outer::Function, M::MergedMethods) = MergedMethods(outer∘M.OutOfPlace, (J::AbstractArray, x::AbstractVector; kwargs...) -> (M.Inplace!(J, x; kwargs...);  outer(J)))

Negate(M::MergedMethods) = NegateBoth(M)
NegateBoth(M::MergedMethods) = MergedMethods(Negate(M.OutOfPlace), Negate!!(M.Inplace!))

@deprecate MergeOneArgMethods MergedMethods


## Convert from ADmode keyword syntax using Vals to corresponding ADtype
ADtypeConverter(V::Val{true}; kwargs...) = ADTypes.AutoForwardDiff(; kwargs...)
ADtypeConverter(V::Val{false}; kwargs...) = ADTypes.AutoFiniteDiff(; kwargs...)
ADtypeConverter(V::Val{:Symbolic}; kwargs...) = ADTypes.AutoSymbolics(; kwargs...)
ADtypeConverter(S::Symbol; kwargs...) = ADtypeConverter(Val(S); kwargs...)

ADtypeConverter(V::Val{:ChainRules}; kwargs...) = ADTypes.AutoChainRules(; kwargs...)
ADtypeConverter(V::Val{:Diffractor}; kwargs...) = ADTypes.AutoDiffractor(; kwargs...)
ADtypeConverter(V::Val{:Enzyme}; kwargs...) = ADTypes.AutoEnzyme(; kwargs...)
ADtypeConverter(V::Val{:FastDifferentiation}; kwargs...) = ADTypes.AutoFastDifferentiation(; kwargs...)
ADtypeConverter(V::Val{:FiniteDiff}; kwargs...) = ADTypes.AutoFiniteDiff(; kwargs...)
ADtypeConverter(V::Val{:FiniteDifferences}; kwargs...) = ADTypes.AutoFiniteDifferences(; kwargs...)
ADtypeConverter(V::Val{:ForwardDiff}; kwargs...) = ADTypes.AutoForwardDiff(; kwargs...)
ADtypeConverter(V::Val{:GTPSA}; kwargs...) = ADTypes.AutoGTPSA(; kwargs...)
ADtypeConverter(V::Val{:Mooncake}; kwargs...) = ADTypes.AutoMooncake(; kwargs...)
ADtypeConverter(V::Val{:MooncakeForward}; kwargs...) = ADTypes.AutoMooncakeForward(; kwargs...)
ADtypeConverter(V::Val{:PolyesterForwardDiff}; kwargs...) = ADTypes.AutoPolyesterForwardDiff(; kwargs...)
ADtypeConverter(V::Val{:Reactant}; kwargs...) = ADTypes.AutoReactant(; kwargs...)
ADtypeConverter(V::Val{:ReverseDiff}; kwargs...) = ADTypes.AutoReverseDiff(; kwargs...)
ADtypeConverter(V::Val{:Sparse}; kwargs...) = ADTypes.AutoSparse(; kwargs...)
ADtypeConverter(V::Val{:Symbolics}; kwargs...) = ADTypes.AutoSymbolics(; kwargs...)
ADtypeConverter(V::Val{:Tapir}; kwargs...) = ADTypes.AutoTapir(; kwargs...)
ADtypeConverter(V::Val{:TaylorDiff}; kwargs...) = ADTypes.AutoTaylorDiff(; kwargs...)
ADtypeConverter(V::Val{:Tracker}; kwargs...) = ADTypes.AutoTracker(; kwargs...)
ADtypeConverter(V::Val{:Zygote}; kwargs...) = ADTypes.AutoZygote(; kwargs...)

ADtypeConverter(T::ADTypes.AbstractADType; kwargs...) = T
ADtypeConverter(V::Val{T}; kwargs...) where T = T isa AbstractADType ? T : throw("ADtypeConverter not defined for $T")