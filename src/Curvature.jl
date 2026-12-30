

# Forwarding to Metric methods ## Does not seem to work for some reason?
# for Func in [:MetricPartials, :AutoMetricPartials, :ChristoffelSymbol, :ChristoffelPartials, :Riemann, :Ricci, :RicciScalar, :Weyl]
#     @eval ($Func(DM::AbstractDataModel, θ::AbstractVector{<:Number}; BigCalc::Bool=false, kwargs...) = $Func(FisherMetric(DM; kwargs...), θ; BicCalc=BigCalc))
# end

MetricPartials(DM::AbstractDataModel, θ::AbstractVector{<:Number}; ADmode::Val=Val(:ForwardDiff), BigCalc::Bool=false, kwargs...) = MetricPartials(FisherMetric(DM; kwargs...), θ; ADmode=ADmode, BigCalc=BigCalc)
AutoMetricPartials(DM::AbstractDataModel, θ::AbstractVector{<:Number}; ADmode::Val=Val(:ForwardDiff), BigCalc::Bool=false, kwargs...) = AutoMetricPartials(FisherMetric(DM; kwargs...), θ; ADmode=ADmode, BigCalc=BigCalc)
ChristoffelSymbol(DM::AbstractDataModel, θ::AbstractVector{<:Number}; ADmode::Val=Val(:ForwardDiff), BigCalc::Bool=false, kwargs...) = ChristoffelSymbol(FisherMetric(DM; kwargs...), θ; ADmode=ADmode, BigCalc=BigCalc)
ChristoffelPartials(DM::AbstractDataModel, θ::AbstractVector{<:Number}; ADmode::Val=Val(:ForwardDiff), BigCalc::Bool=false, kwargs...) = ChristoffelPartials(FisherMetric(DM; kwargs...), θ; ADmode=ADmode, BigCalc=BigCalc)
Riemann(DM::AbstractDataModel, θ::AbstractVector{<:Number}; ADmode::Val=Val(:ForwardDiff), BigCalc::Bool=false, kwargs...) = Riemann(FisherMetric(DM; kwargs...), θ; ADmode=ADmode, BigCalc=BigCalc)
Ricci(DM::AbstractDataModel, θ::AbstractVector{<:Number}; ADmode::Val=Val(:ForwardDiff), BigCalc::Bool=false, kwargs...) = Ricci(FisherMetric(DM; kwargs...), θ; ADmode=ADmode, BigCalc=BigCalc)
RicciScalar(DM::AbstractDataModel, θ::AbstractVector{<:Number}; ADmode::Val=Val(:ForwardDiff), BigCalc::Bool=false, kwargs...) = RicciScalar(FisherMetric(DM; kwargs...), θ; ADmode=ADmode, BigCalc=BigCalc)
Weyl(DM::AbstractDataModel, θ::AbstractVector{<:Number}; ADmode::Val=Val(:ForwardDiff), BigCalc::Bool=false, kwargs...) = Weyl(FisherMetric(DM; kwargs...), θ; ADmode=ADmode, BigCalc=BigCalc)

"""
Computes
```math
PDV[i,j,m] = (\\partial g)_{ij,m}
```
where the last index is the direction of the derivative.
"""
function MetricPartials(Metric::Function, θ::AbstractVector{<:Number}; ADmode::Val=Val(:ForwardDiff), kwargs...)
    PDV = Array{suff(θ), 3}(undef, length(θ), length(θ), length(θ))
    MetricPartials!(PDV, Metric, θ, ADmode; kwargs...);   PDV
end
function MetricPartials!(PDV::AbstractArray{<:Number,3}, Metric::Function, θ::AbstractVector{<:Number}, ADmode::Val{false}; BigCalc::Bool=false)
    BigCalc && (θ = BigFloat.(θ))
    h = GetH(θ)
    for i in Base.OneTo(length(θ))
        PDV[:,:,i] = (1/(2*h))*(Metric(θ + h*BasisVector(i,length(θ))) - Metric(θ - h*BasisVector(i,length(θ))))
    end
    nothing
end

# For Float64, use AD to compute partial derivatives of metric, else use finite difference with BigFloat.
function AutoMetricPartials(Metric::Function, θ::AbstractVector{<:Number}; ADmode::Val=Val(:ForwardDiff), kwargs...)
    PDV = Array{suff(θ), 3}(undef, length(θ), length(θ), length(θ))
    MetricPartials!(PDV, Metric, θ, ADmode; kwargs...); PDV
end
function MetricPartials!(PDV::AbstractArray{<:Number,3}, Metric::Function, θ::AbstractVector{<:Number}, ADmode::Val; BigCalc::Bool=false)
    BigCalc && (θ = BigFloat.(θ))
    # PDV[:] = vec(GetJac(ADmode,Metric)(θ))
    # GetJac!(ADmode)(PDV, Metric, θ) ## no passthrough
    GetMatrixJac!(ADmode,Metric)(PDV, θ)
    nothing
end


# function ChristoffelSymbol(Metric::Function, θ::AbstractVector{<:Number}; BigCalc::Bool=false)
#     Finv = inv(Metric(θ));    FPDV = MetricPartials(Metric, θ; BigCalc=BigCalc)
#     if (suff(θ) == Float64) && BigCalc     FPDV = convert(Array{Float64,3}, FPDV)    end
#     @tullio Christoffels[a,i,j] := ((1/2) * Finv)[a,m] * (FPDV[j,m,i] + FPDV[m,i,j] - FPDV[i,j,m])
# end

# Accuracy ≈ 3e-11
# BigCalc for using BigFloat Calculation in finite differencing step but outputting Float64 again.
"""
    ChristoffelSymbol(DM::DataModel, θ::AbstractVector; BigCalc::Bool=false)
    ChristoffelSymbol(Metric::Function, θ::AbstractVector; BigCalc::Bool=false)
Calculates the components of the ``(1,2)`` Christoffel symbol ``\\Gamma`` at a point ``\\theta`` (i.e. the Christoffel symbol "of the second kind") through finite differencing of the `Metric`. Accurate to ≈ 3e-11.
`BigCalc=true` increases accuracy through `BigFloat` calculation.
"""
function ChristoffelSymbol(Metric::Function, θ::AbstractVector{<:Number}; ADmode::Val=Val(:ForwardDiff), kwargs...)
    # Need to initialize with zeros() instead of Array{}() due to tensor macro
    Γ = zeros(suff(θ), length(θ), length(θ), length(θ))
    ChristoffelSymbol!(Γ, Metric, θ, ADmode; kwargs...);  Γ
end
function ChristoffelSymbol!(Γ::AbstractArray{<:Number,3}, Metric::Function, θ::AbstractVector{<:Number}, ADmode::Val; kwargs...)
    PDV = zeros(suff(θ), length(θ), length(θ), length(θ))
    ChristoffelSymbol!!(PDV, Γ, Metric, θ, ADmode; kwargs...)
end
function ChristoffelSymbol!!(PDV::AbstractArray{<:Number,3}, Γ::AbstractArray{<:Number,3}, Metric::Function, θ::AbstractVector{<:Number}, ADmode::Val; kwargs...)
    MetricPartials!(PDV, Metric, θ, ADmode; kwargs...)
    # ((suff(θ) == Float64) && BigCalc) && (FPDV = convert(Array{Float64,3}, FPDV))
    PDV2Christoffel!(Γ, inv(Metric(θ)), PDV)
    nothing
end


function PDV2Christoffel!(Γ::AbstractArray{<:Number,3}, InvMetric::AbstractMatrix{<:Number}, PDV::AbstractArray{<:Number,3})
    @tullio Γ[a,i,j] = ((1/2) * InvMetric)[a,m] * (PDV[j,m,i] + PDV[m,i,j] - PDV[i,j,m])
    nothing
end
function PDV2Christoffel(InvMetric::AbstractMatrix{<:Number}, PDV::AbstractArray{<:Number,3})
    n = size(InvMetric)[1];    Γ = Array{suff(PDV), 3}(undef, n, n, n)
    PDV2Christoffel!(Γ, InvMetric, PDV);    Γ
end

function PDV2Christoffel2!(Γ::AbstractArray{<:Number,3}, InvMetric::AbstractMatrix{<:Number}, PDV::AbstractArray{<:Number,3})
    # Use symmetry in lower indices of Christoffel symbols due to Levi--Civita connection to eliminate one term in contraction
    @tullio Γ[a,i,j] = InvMetric[a,m] * (PDV[m,j,i] - (0.5*PDV)[i,j,m])
    nothing
end

ChristoffelTerm(Γ::AbstractArray{<:Number,3}, v::AbstractVector{<:Number}) = @tullio Res[a] := (-1*Γ)[a,b,c] * v[b] * v[c]
ChristoffelTerm!(Res::AbstractVector{T}, Γ::AbstractArray{<:Number,3}, v::AbstractVector{<:Number}) where T<:Number = (@tullio Res[a] = Γ[a,b,c] * v[b] * v[c];   Res .*= -one(T))


# function ChristoffelPartials(Metric::Function, θ::AbstractVector{<:Number}; BigCalc::Bool=false)
#     BigCalc && (θ = BigFloat.(θ))
#     DownUpDownDown = Array{suff(θ)}(undef,length(θ),length(θ),length(θ),length(θ))
#     h = GetH(θ)
#     for i in eachindex(θ)
#         DownUpDownDown[i,:,:,:] .= (ChristoffelSymbol(Metric,θ + h*BasisVector(i,length(θ))) .- ChristoffelSymbol(Metric,θ - h*BasisVector(i,length(θ))))
#     end;        (1/(2*h))*DownUpDownDown
# end

function ChristoffelPartials(Metric::Function, θ::AbstractVector{<:Number}; ADmode::Val=Val(:ForwardDiff), kwargs...)
    ∂Γ = Array{suff(θ), 4}(undef, length(θ), length(θ), length(θ), length(θ))
    ChristoffelPartials!(∂Γ, Metric, θ, ADmode; kwargs...);   ∂Γ
end

"""
Returns partial derivatives of Christoffel Symbols Γ with index structure up-down-down-down, i.e. (∂Γ)ᵇₑⱼₐ = Γᵇₑⱼ,ₐ where the last index denotes the direction of the derivative.
"""
function ChristoffelPartials!(∂Γ::AbstractArray{<:Number,4}, Metric::Function, θ::AbstractVector{<:Number}, ADmode::Val{false}; BigCalc::Bool=false)
    BigCalc && (θ = BigFloat.(θ))
    h = GetH(θ)
    FPDV = Array{suff(θ),3}(undef, length(θ), length(θ), length(θ))
    Γ₁ = Array{suff(θ),3}(undef, length(θ), length(θ), length(θ));  Γ₂ = Array{suff(θ),3}(undef, length(θ), length(θ), length(θ))
    for i in Base.OneTo(length(θ))
        # ∂Γ[i,:,:,:] .= (1/(2*h))*(ChristoffelSymbol(Metric,θ + h*BasisVector(i,length(θ))) .- ChristoffelSymbol(Metric,θ - h*BasisVector(i,length(θ))))
        ChristoffelSymbol!!(FPDV, Γ₂, Metric, θ + h*BasisVector(i,length(θ)), ADmode; BigCalc=BigCalc)
        ChristoffelSymbol!!(FPDV, Γ₁, Metric, θ - h*BasisVector(i,length(θ)), ADmode; BigCalc=BigCalc)
        ∂Γ[:,:,:,i] = (1/(2*h))*(Γ₂ - Γ₁)
    end;    nothing
end
function ChristoffelPartials!(∂Γ::AbstractArray{<:Number,4}, Metric::Function, θ::AbstractVector{<:Number}, ADmode::Val; BigCalc::Bool=false)
    BigCalc && (θ = BigFloat.(θ))
    GetMatrixJac!(ADmode, x->ChristoffelSymbol(Metric, x; ADmode=ADmode))(∂Γ, θ)
    nothing
end

"""
    Riemann(DM::DataModel, θ::AbstractVector; BigCalc::Bool=false)
    Riemann(Metric::Function, θ::AbstractVector; BigCalc::Bool=false)
Calculates the components of the ``(1,3)`` Riemann tensor by finite differencing of the `Metric`. `BigCalc=true` increases accuracy through BigFloat calculation.
"""
function Riemann(Metric::Function, θ::AbstractVector{<:Number}; ADmode::Val=Val(:ForwardDiff), BigCalc::Bool=false)
    ∂Γ = ChristoffelPartials(Metric, θ; ADmode=ADmode, BigCalc=BigCalc)
    if (suff(θ) == Float64) && BigCalc
        ∂Γ = convert(Array{Float64,4}, ∂Γ)
    end
    Γ = ChristoffelSymbol(Metric, θ; ADmode=ADmode, BigCalc=BigCalc)
    # @tullio Riem[m,i,k,p] := DownUpDownDown[k,m,i,p] - DownUpDownDown[p,m,i,k] + Gamma[a,i,p]*Gamma[m,a,k] - Gamma[a,i,k]*Gamma[m,a,p]
    Riem = Array{suff(θ), 4}(undef, length(θ), length(θ), length(θ), length(θ))
    RiemannLastInd!(Riem, ∂Γ, Γ);  Riem
end

# """
# Assumes index structure (∂Γ)ₐᵇₑⱼ where the FIRST index denotes direction of derivative.
# ```math
# \\tensor{\\mathrm{Riem}}{^i _j _k _l} = \\pdv{x^k}\\, \\tensor{\\Gamma}{^i _j _l} - \\pdv{x^l}\\, \\tensor{\\Gamma}{^i _j _k} + \\tensor{\\Gamma}{^i _a _k} \\, \\tensor{\\Gamma}{^a _j _l} - \\tensor{\\Gamma}{^i _a _l} \\, \\tensor{\\Gamma}{^a _j _k}
# ```
# """
# function RiemannFirstInd!(Riem::AbstractArray{<:Number,4}, ∂Γ::AbstractArray{<:Number,4}, Γ::AbstractArray{<:Number,3})
#     # @tensor Riem[i,j,k,l] = ∂Γ[k,i,j,l] - ∂Γ[l,i,j,k] + Γ[i,a,k]*Γ[a,j,l] - Γ[i,a,l]*Γ[a,j,k]
#     # With Tullio, this needs to be split over two lines!!! (Why?!)
#     @tullio Riem[i,j,k,l] = ∂Γ[k,i,j,l] - ∂Γ[l,i,j,k]
#     @tullio Riem[i,j,k,l] += Γ[i,a,k]*Γ[a,j,l] - Γ[i,a,l]*Γ[a,j,k]
#     nothing
# end
"""
Assumes index structure (∂Γ)ᵇₑⱼₐ = Γᵇₑⱼ,ₐ where the LAST index denotes direction of derivative.
```math
\\tensor{\\mathrm{Riem}}{^i _j _k _l} = \\pdv{x^k}\\, \\tensor{\\Gamma}{^i _j _l} - \\pdv{x^l}\\, \\tensor{\\Gamma}{^i _j _k} + \\tensor{\\Gamma}{^i _a _k} \\, \\tensor{\\Gamma}{^a _j _l} - \\tensor{\\Gamma}{^i _a _l} \\, \\tensor{\\Gamma}{^a _j _k}
```
"""
function RiemannLastInd!(Riem::AbstractArray{<:Number,4}, ∂Γ::AbstractArray{<:Number,4}, Γ::AbstractArray{<:Number,3})
    # @tensor Riem[i,j,k,l] = ∂Γ[i,j,l,k] - ∂Γ[i,j,k,l] + Γ[i,a,k]*Γ[a,j,l] - Γ[i,a,l]*Γ[a,j,k]
    # With Tullio, this needs to be split over two lines!!! (Why?!)
    @tullio Riem[i,j,k,l] = ∂Γ[i,j,l,k] - ∂Γ[i,j,k,l]
    @tullio Riem[i,j,k,l] += Γ[i,a,k]*Γ[a,j,l] - Γ[i,a,l]*Γ[a,j,k]
    nothing
end

"""
    Ricci(DM::DataModel, θ::AbstractVector; BigCalc::Bool=false)
    Ricci(Metric::Function, θ::AbstractVector; BigCalc::Bool=false)
Calculates the components of the ``(0,2)`` Ricci tensor by finite differencing of the `Metric`. `BigCalc=true` increases accuracy through `BigFloat` calculation.
"""
function Ricci(Metric::Function, θ::AbstractVector{<:Number}; kwargs...)
    Riem = Riemann(Metric, θ; kwargs...)
    # For some reason, it is necessary to prefill here.
    RIC = Array{suff(θ),2}(undef, length(θ), length(θ))
    @tullio RIC[a,b] = Riem[c,a,c,b]
end

"""
    RicciScalar(DM::DataModel, θ::AbstractVector; BigCalc::Bool=false) -> Real
    RicciScalar(Metric::Function, θ::AbstractVector; BigCalc::Bool=false) -> Real
Calculates the Ricci scalar by finite differencing of the `Metric`. `BigCalc=true` increases accuracy through `BigFloat` calculation.
"""
RicciScalar(Metric::Function, θ::AbstractVector{<:Number}; kwargs...) = tr(transpose(Ricci(Metric, θ; kwargs...)) * inv(Metric(θ)))



## For computing extrinsic curvature
"""
    SecondFundamentalForm(DM::AbstractDataModel, mle::AbstractVector; AmbientConnection::Symbol=:Exponential, ADmode::Val=Val(:ForwardDiff), g::AbstractMatrix=FisherMetric(DM, mle))
Second fundamental form of the embedding of the parameter manifold into the ambient data space for data with fixed known Gaussian uncertainties and for data with simultaneously estimated data covariance, where the embedding map is extended to H(θ) = (h(θ), Λ(θ)) with the parameter-dependent inverse data covariance Λ = Σ⁻¹(θ).
Measures how strongly tangent vectors to the embedded model manifold fail to stay tangent under parallel transport with respect to the ambient connection, i.e. extrinsic curvature.
For estimated uncertainties, the returned tuple contains the mean and covariance contributions `(IIμ, IIΛ)`, whereas for fixed uncertainties the mean contribution with `II[i,j]::AbstractVector` is returned.
For `AbstractConditionGrid`s, fixed known uncertainties and `DataSetUncertain` conditions may be combined: ambient vectors concatenate the conditions in `Conditions(DM)` order, and the tangent projection uses the joint metric and derivatives with respect to the outer parameters, including nonlinear parameter transformations.
The ambient connection is the product of the conditions' connections: fixed-uncertainty blocks have no precision contribution, and estimated-uncertainty blocks do not introduce cross-condition precision components.
The squared norm splits over these jointly projected condition blocks, not generally over the standalone second fundamental forms of the individual conditions. In all cases, the metric must be induced by the data embedding (without prior contributions) for this projection to be normal.

Currently, the case of simultaneously estimated uncertainties is only supported for `DataSetUncertain`; other data types with parameter-dependent variance (e.g. `UnknownVarianceDataSet`, whose ambient space also contains an x-block since the x-values are fitted parameters) are not supported yet.
`AmbientConnection` selects `:Exponential` (default), `:Mixture` or `:LeviCivita`. For each estimated-uncertainty condition, the ambient space is the full Gaussian family in mean–precision coordinates: the ambient connection terms are added to both coordinate Hessians before Fisher-orthogonal projection. Precision components within each condition can be dense even for diagonal data covariance.
For fixed uncertainties, the ambient space is the fixed-covariance mean family, where all three connections coincide. The connection keyword is also accepted by the SFF-based curvature computations.
The default changes estimated-uncertainty results relative to the former projection of raw coordinate Hessians, which omitted the ambient connection terms.
"""
function SecondFundamentalForm(DM::AbstractDataModel, mle::AbstractVector=MLE(DM); AmbientConnection::Symbol=:Exponential, ADmode::Val=Val(:ForwardDiff), EmbeddingFn::Function=p -> EmbeddingMap(DM,p), Inverter::Function=inv,
                        g::AbstractMatrix=FisherMetric(DM, mle), g⁻¹::AbstractMatrix=Inverter(g), yInvCovGenerator::Function=p->yInvCovProper(DM, p), Σ⁻¹::AbstractMatrix{<:Number}=yInvCovGenerator(mle), kwargs...)
    _SecondFundamentalForm(Data(DM), EmbeddingFn, mle, g⁻¹, Σ⁻¹; AmbientConnection, yInvCovGenerator, ADmode, Inverter, kwargs...)
end

function SecondFundamentalForm(CG::AbstractConditionGrid, mle::AbstractVector=MLE(CG); AmbientConnection::Symbol=:Exponential, ADmode::Val=Val(:ForwardDiff), EmbeddingFn::Function=p -> EmbeddingMap(CG,p), Inverter::Function=inv,
                        g::AbstractMatrix=FisherMetric(CG, mle), g⁻¹::AbstractMatrix=Inverter(g), yInvCovGenerator::Function=p->yInvCovProper(CG, p), Σ⁻¹::AbstractMatrix{<:Number}=yInvCovGenerator(mle), kwargs...)
    # AmbientConnection ∈ (:LeviCivita, :Exponential, :Mixture) || throw(ArgumentError("Unknown AmbientConnection=$AmbientConnection; expected :LeviCivita, :Exponential, or :Mixture."))
    !HasEstimatedUncertainties(CG) && return _SecondFundamentalFormFixedUncert(EmbeddingFn, mle, g⁻¹, Σ⁻¹; ADmode, kwargs...)
    all(DM -> !HasEstimatedUncertainties(DM) || Data(DM) isa DataSetUncertain, Conditions(CG)) ||
        throw(ArgumentError("SecondFundamentalForm: estimated uncertainties are only supported for DataSetUncertain conditions."))
    ConnectionTerm = (Λ,V,W,Σ; kwargs...) -> _SecondFundamentalFormConnectionTerm(CG, Λ, V, W, Σ; kwargs...)
    _SecondFundamentalFormEstimatedUncert(EmbeddingFn, mle, g⁻¹, Σ⁻¹; AmbientConnection, yInvCovGenerator, ADmode, Inverter, ConnectionTerm, kwargs...)
end

function _SecondFundamentalForm(::AbstractFixedUncertaintyDataSet, EmbeddingFn::Function, mle::AbstractVector, g⁻¹::AbstractMatrix, Σ⁻¹::AbstractMatrix; kwargs...)
    _SecondFundamentalFormFixedUncert(EmbeddingFn, mle, g⁻¹, Σ⁻¹; kwargs...)
end
function _SecondFundamentalFormFixedUncert(EmbeddingFn::Function, mle::AbstractVector{T}, g⁻¹::AbstractMatrix, Σ⁻¹::AbstractMatrix; ADmode::Val=Val(:ForwardDiff), kwargs...) where T <: Number
    @boundscheck @assert length(mle) == size(g⁻¹,1) == size(g⁻¹,2)
    J = GetJac(ADmode, EmbeddingFn)(mle);    H = GetDoubleJac(ADmode, EmbeddingFn, length(mle), size(Σ⁻¹,1))(mle)
    N, k = size(J);    @boundscheck @assert N == size(H,1) == size(Σ⁻¹,1) == size(Σ⁻¹,2);    @boundscheck @assert k == size(H,2) == size(H,3)
    # Apply the P_N in factored form without allocating N × N matrix
    Jg⁻¹ = J * g⁻¹;    JᵀΣ⁻¹ = J' * Σ⁻¹
    II = Matrix{Vector{T}}(undef, k, k)
    @inbounds for i in 1:k, j in 1:k
        Hᵢⱼ = view(H, :, i, j)
        II[i,j] = Hᵢⱼ - Jg⁻¹ * (JᵀΣ⁻¹ * Hᵢⱼ)
    end;    II
end

## Catch UnknownVarianceDataSet for now
function _SecondFundamentalForm(DS::AbstractUnknownUncertaintyDataSet, ::Function, ::AbstractVector, ::AbstractMatrix, ::AbstractMatrix; kwargs...)
    throw("SecondFundamentalForm: Not programmed for dataset type $(typeof(DS)) yet.")
end


"""
    EmbeddingMapExtended(DM::AbstractDataModel, mle::AbstractVector=MLE(DM); kwargs...)
Returns the tuple `(μ::AbstractVector, Λ::AbstractMatrix)` embedding into the extended statistical manifold, i.e. the model prediction together with the inverse data covariance (precision) evaluated at the model prediction.
"""
EmbeddingMapExtended(DM::AbstractDataModel, mle::AbstractVector=MLE(DM); kwargs...) = (EmbeddingMap(DM, mle; kwargs...), yInvCovProper(DM, mle))

## Λ is the precision matrix corresponding to the point in the ambient space where the metric is evaluated
## Tuples are tangent vectors to the ambient space
"""
    AmbientMetric(Λ::AbstractMatrix, Tup1::Tuple, Tup2::Tuple=Tup1, Λ⁻¹::AbstractMatrix=inv(Λ))
Inner product of two ambient tangent vectors `(μ1, λ1)` and `(μ2, λ2)` in the ambient full Gaussian family,
i.e. `transpose(μ1) * Λ * μ2 + tr(Λ⁻¹ * λ1 * Λ⁻¹ * λ2) / 2`.
"""
function AmbientMetric(Λ::AbstractMatrix, Tup1::Tuple{<:AbstractVector,<:AbstractMatrix}, Tup2::Tuple{<:AbstractVector,<:AbstractMatrix}=Tup1, Λ⁻¹::AbstractMatrix=inv(Λ))
    _AmbientMetric(Λ, Λ⁻¹, Tup1..., Tup2...)
end
function _AmbientMetric(Λ::AbstractMatrix, Λ⁻¹::AbstractMatrix, μ1::AbstractVector, λ1::AbstractMatrix, μ2::AbstractVector=μ1, λ2::AbstractMatrix=λ1)
    transpose(μ1) * Λ * μ2 .+ tr(Λ⁻¹ * λ1 * Λ⁻¹ * λ2) ./ 2
end


"""
    AmbientConnectionTerm(Λ::AbstractMatrix, V::Tuple, W::Tuple=V, Λ⁻¹::AbstractMatrix=inv(Λ); AmbientConnection::Symbol=:Exponential)
Returns the contracted ambient Christoffel term `Γ(V,W)` of the full Gaussian family in mean–precision coordinates, where `V = (u,U)` and `W = (v,VΛ)` are ambient tangent vectors.
The available connections are `:LeviCivita`, `:Exponential` (affine in `(Λ*μ, -Λ/2)`), and `:Mixture` (affine in `(μ, Λ⁻¹ + μ*μ')`).
Writing `Σ = Λ⁻¹`, `L = Σ*(U*v + VΛ*u)`, and `K = U*Σ*VΛ + VΛ*Σ*U + Λ*(u*v' + v*u')*Λ`, their corrections are `(L/2, -K/2)`, `(L, 0)`, and `(0, -K)`, respectively (for real tangent vectors).
This is a coordinate-dependent connection term rather than a coordinate-independent tensor. Its precision component may be dense even when all precision inputs are diagonal.
"""
function AmbientConnectionTerm(Λ::AbstractMatrix, V::Tuple{<:AbstractVector,<:AbstractMatrix}, W::Tuple{<:AbstractVector,<:AbstractMatrix}=V, Λ⁻¹::AbstractMatrix=inv(Λ); AmbientConnection::Symbol=:Exponential)
    AmbientConnection ∈ (:LeviCivita, :Exponential, :Mixture) || throw(ArgumentError("Unknown AmbientConnection=$AmbientConnection; expected :LeviCivita, :Exponential, or :Mixture."))
    if AmbientConnection === :Exponential
        _AmbientConnectionTermExponential(Λ, Λ⁻¹, V..., W...)
    elseif AmbientConnection === :Mixture
        _AmbientConnectionTermMixture(Λ, Λ⁻¹, V..., W...)
    else
        _AmbientConnectionTermLeviCivita(Λ, Λ⁻¹, V..., W...)
    end
end

function _AmbientConnectionTermExponential(Λ::AbstractMatrix, Σ::AbstractMatrix, u::AbstractVector, U::AbstractMatrix, v::AbstractVector, V::AbstractMatrix)
    (Σ * (U * v + V * u), zero(Λ))
end
function _AmbientConnectionTermMixture(Λ::AbstractMatrix, Σ::AbstractMatrix, u::AbstractVector, U::AbstractMatrix, v::AbstractVector, V::AbstractMatrix)
    (zero(u), -(U * Σ * V + V * Σ * U + Λ * (u * transpose(v) + v * transpose(u)) * Λ))
end
function _AmbientConnectionTermLeviCivita(Λ::AbstractMatrix, Σ::AbstractMatrix, u::AbstractVector, U::AbstractMatrix, v::AbstractVector, V::AbstractMatrix)
    Γeμ, ΓeΛ = _AmbientConnectionTermExponential(Λ, Σ, u, U, v, V)
    Γmμ, ΓmΛ = _AmbientConnectionTermMixture(Λ, Σ, u, U, v, V)
    ((Γeμ .+ Γmμ) ./ 2, (ΓeΛ .+ ΓmΛ) ./ 2)
end

## Extrinsic curvature for data with simultaneously estimated uncertainties, where the embedding map is
## extended to H(θ) = (h(θ), Λ(θ)) with the parameter-dependent inverse data covariance Λ = Σ⁻¹(θ).
## Tuples (μ, λ) of an ambient vector and matrix are tangent vectors to this extended ambient space.
## NB: Dispatch restricted to DataSetUncertain since for UnknownVarianceDataSet the x-values are
## fitted parameters as well, i.e. the ambient space also contains an x-block with parameter-dependent
## metric, which the formulas below (single y-block with metric Σ⁻¹(θ)) do not account for.
function _SecondFundamentalForm(::DataSetUncertain, EmbeddingFn::Function, mle::AbstractVector, g⁻¹::AbstractMatrix, Σ⁻¹::AbstractMatrix; AmbientConnection::Symbol=:Exponential, ADmode::Val=Val(:ForwardDiff), yInvCovGenerator::Function=identity, Inverter::Function=inv, kwargs...)
    _SecondFundamentalFormEstimatedUncert(EmbeddingFn, mle, g⁻¹, Σ⁻¹; AmbientConnection, ADmode, yInvCovGenerator, Inverter, kwargs...)
end

# Use the product connection, rather than the full joint Gaussian connection,
# to keep fixed-covariance blocks fixed and distinct conditions independent.
function _SecondFundamentalFormConnectionTerm(CG::AbstractConditionGrid, Λ::AbstractMatrix, V::Tuple, W::Tuple, Σ::AbstractMatrix; kwargs...)
    T = promote_type(eltype(Λ), eltype(Σ), eltype(V[1]), eltype(V[2]), eltype(W[1]), eltype(W[2]))
    Γμ = zeros(T, length(V[1]));    ΓΛ = zeros(T, size(Λ));    offset = 0
    for DM in Conditions(CG)
        inds = offset+1:offset+DataspaceDim(DM)
        if HasEstimatedUncertainties(DM)
            v = (view(V[1], inds), view(V[2], inds, inds))
            w = (view(W[1], inds), view(W[2], inds, inds))
            μ, λ = AmbientConnectionTerm(view(Λ, inds, inds), v, w, view(Σ, inds, inds); kwargs...)
            Γμ[inds] .= μ;    ΓΛ[inds,inds] .= λ
        end
        offset += length(inds)
    end;    (Γμ, ΓΛ)
end

function _SecondFundamentalFormEstimatedUncert(EmbeddingFn::Function, mle::AbstractVector, g⁻¹::AbstractMatrix, Σ⁻¹::AbstractMatrix; AmbientConnection::Symbol=:Exponential, ADmode::Val=Val(:ForwardDiff), yInvCovGenerator::Function=identity, Inverter::Function=inv, ConnectionTerm::Function=AmbientConnectionTerm, kwargs...)
    @boundscheck @assert length(mle) == size(g⁻¹,1) == size(g⁻¹,2)
    @inline GetFirstDerivative(yInvCovGenerator::Function, mle::AbstractVector, ::Diagonal) = GetJac(ADmode, p->yInvCovGenerator(p).diag)(mle)
    @inline GetFirstDerivative(yInvCovGenerator::Function, mle::AbstractVector, ::AbstractVector) = GetJac(ADmode, yInvCovGenerator)(mle)
    @inline GetFirstDerivative(yInvCovGenerator::Function, mle::AbstractVector, Σ⁻¹::AbstractMatrix) = GetMatrixJac(ADmode, yInvCovGenerator, length(mle), size(Σ⁻¹))(mle)
    @inline GetSecondDerivative(yInvCovGenerator::Function, mle::AbstractVector, ::Diagonal) = GetDoubleJac(ADmode, p->yInvCovGenerator(p).diag, length(mle), size(Σ⁻¹,1))(mle)
    @inline GetSecondDerivative(yInvCovGenerator::Function, mle::AbstractVector, Σ⁻¹::AbstractVector) = GetDoubleJac(ADmode, yInvCovGenerator, length(mle), length(Σ⁻¹))(mle)
    @inline GetSecondDerivative(yInvCovGenerator::Function, mle::AbstractVector, Σ⁻¹::AbstractMatrix) = reshape(GetDoubleJac(ADmode, vec∘yInvCovGenerator, length(mle), length(Σ⁻¹))(mle), size(Σ⁻¹)..., length(mle), length(mle))

    J = GetJac(ADmode, EmbeddingFn)(mle);    H = GetDoubleJac(ADmode, EmbeddingFn, length(mle), size(Σ⁻¹,1))(mle);    Σ = Inverter(Σ⁻¹)
    ∂Σ⁻¹ = GetFirstDerivative(yInvCovGenerator, mle, Σ⁻¹);    ∂∂Σ⁻¹ = GetSecondDerivative(yInvCovGenerator, mle, Σ⁻¹)

    k = length(mle)
    Tangents = [(view(J, :, n), ∂Σ⁻¹ isa AbstractMatrix ? Diagonal(view(∂Σ⁻¹, :, n)) : view(∂Σ⁻¹, :, :, n)) for n in 1:k]
    T = promote_type(eltype(J), eltype(H), eltype(Σ⁻¹), eltype(Σ), eltype(∂Σ⁻¹), eltype(∂∂Σ⁻¹), eltype(g⁻¹))
    II_μ = Matrix{Vector{T}}(undef, k, k);    II_Λ = Matrix{Matrix{T}}(undef, k, k)
    for i in 1:k, j in 1:k
        Γμ, ΓΛ = ConnectionTerm(Σ⁻¹, Tangents[i], Tangents[j], Σ; AmbientConnection)
        # Construct both blocks of the ambient covariant Hessian explicitly.
        Aμ = view(H, :, i, j) .+ Γμ
        HΛ = ∂∂Σ⁻¹ isa AbstractArray{<:Number,3} ? Diagonal(view(∂∂Σ⁻¹, :, i, j)) : view(∂∂Σ⁻¹, :, :, i, j)
        AΛ = HΛ + ΓΛ
        # Project the corrected acceleration, not the raw coordinate Hessian.
        Q = [AmbientMetric(Σ⁻¹, Tangents[n], (Aμ, AΛ), Σ) for n in 1:k]
        γ = g⁻¹ * Q
        II_μ[i,j] = Aμ .- J * γ
        II_Λ[i,j] = AΛ .- sum(γ[n] * Tangents[n][2] for n in 1:k)
    end;    (II_μ, II_Λ)
end


for F in [:EfronScalarCurvature, :EfronMeanCurvature,
            :EfronRicciCurvature, :EfronRiemannCurvature,
            :EfronSectionalCurvature, :EfronCurvatureIsotropy,
            :SFFNormSquared,
            ## Not implemented for parameter-dependent data variance yet
            :EfronRicciCurvature2, :EfronRiemannCurvature2, :EfronSectionalCurvatureMap,
            :EfronShapeOperator, :BartlettCorrectionFactor]
    @eval function $F(DM::AbstractDataModel, mle::AbstractVector; g::AbstractMatrix=FisherMetric(DM, mle), MakePosDef::Bool=false, verbose::Bool=true, Inverter::Function=inv,
            g⁻¹::AbstractMatrix=try Inverter(g) catch E; E isa SingularException && MakePosDef ? (verbose && @warn "$($F): Adding 1e-14 to diagonal before since FisherMetric singular.";   Inverter(Symmetric(g + 1e-10Eye(length(mle))))) : rethrow(E) end, 
            Σ⁻¹::AbstractMatrix{<:Number}=yInvCovProper(DM, mle), SkipTests::Bool=false, kwargs...)
        verbose && (SkipTests || (NotPosDef(g) && @warn "Given metric g does not appear to be positive definite, det(g)=$(det(g))"))
        $F(SecondFundamentalForm(DM, mle; g, g⁻¹, Σ⁻¹, kwargs...), g, g⁻¹, Σ⁻¹)
    end
    @eval $F(DM::AbstractDataModel; kwargs...) = X::AbstractVector->$F(DM, X; kwargs...)
end

## Gives proportionality to 2nd order MLE risk - is squared norm
function SFFNormSquared(II::AbstractMatrix{<:AbstractVector{<:Number}}, g::AbstractMatrix{<:Number}, g⁻¹::AbstractMatrix{<:Number}, Σ⁻¹::AbstractMatrix{<:Number}, ::Nothing=nothing, args...)
    @tullio IInorm² = g⁻¹[i,a] * g⁻¹[j,b] * dot(II[i,j], Σ⁻¹, II[a,b])
end
function SFFNormSquared(IItuple::Tuple{<:AbstractMatrix{<:AbstractVector{<:Number}},<:AbstractMatrix{<:AbstractMatrix}}, g::AbstractMatrix{<:Number}, g⁻¹::AbstractMatrix{<:Number}, Λ::AbstractMatrix{<:Number}, Λ⁻¹::AbstractMatrix{<:Number}=inv(Λ))
    IIμ, IIΛ = IItuple
    # return @tullio γ² := g⁻¹[i,k] * g⁻¹[j,l] * _AmbientMetric(Λ, Λ⁻¹, IIμ[i,j], IIΛ[i,j], IIμ[k,l], IIΛ[k,l])
    ### Same as contraction of _AmbientMetric(Λ, Λ⁻¹, IIμ[i,j], IIΛ[i,j], IIμ[k,l], IIΛ[k,l]) but computes each matrix product only once
    n = axes(g⁻¹,1);    ΛIIμ = map(v->Λ*v, IIμ);    WΛ = map(M->Λ⁻¹*M, IIΛ);    WΛt = map(permutedims, WΛ)
    sum(g⁻¹[i,k] * g⁻¹[j,l] * (dot(IIμ[i,j], ΛIIμ[k,l]) + dot(WΛt[i,j], WΛ[k,l])/2) for i in n, j in n, k in n, l in n)
end

function EfronScalarCurvature(II::Union{<:Tuple,<:AbstractMatrix{<:AbstractVector{<:Number}}}, g::AbstractMatrix{<:Number}, g⁻¹::AbstractMatrix{<:Number}, Σ⁻¹::AbstractMatrix{<:Number}, args...)
    SFFNormSquared(II, g, g⁻¹, Σ⁻¹, args...) / 2
end

## Gives direction of mean curvature, i.e. externally induced acceleration H = tr_g(II), no 1/k in definition!
function EfronMeanCurvature(II::AbstractMatrix{<:AbstractVector{T}}, g::AbstractMatrix{<:Number}, g⁻¹::AbstractMatrix{<:Number}, Σ⁻¹::AbstractMatrix{<:Number}=Eye(1), ::Nothing=nothing, args...) where T<:Number
    # 1/size(g⁻¹,1) .* sum(g⁻¹[i,j]*II[i,j] for i in axes(g⁻¹,1), j in axes(g⁻¹,2))
    Res = zeros(T,length(II[1]))
    for i in axes(g⁻¹,1), j in axes(g⁻¹,2)
        Res .+= g⁻¹[i,j] .* II[i,j]
    end;    Res
end
## Gives direction of mean curvature of the extended embedding, i.e. externally induced acceleration (Hμ, HΛ) = (tr_g(IIμ), tr_g(IIΛ)), no 1/k in definition!
function EfronMeanCurvature(IItuple::Tuple{<:AbstractMatrix{<:AbstractVector{T}},<:AbstractMatrix{<:AbstractMatrix}}, g::AbstractMatrix{<:Number}, g⁻¹::AbstractMatrix{<:Number}, Λ::AbstractMatrix{<:Number}, Λ⁻¹::AbstractMatrix=inv(Λ)) where T<:Number
    IIμ, IIΛ = IItuple
    Hμ = zeros(T, length(IIμ[1]));    HΛ = zeros(T, size(IIΛ[1]))
    for i in axes(g⁻¹,1), j in axes(g⁻¹,2)
        Hμ .+= g⁻¹[i,j] .* IIμ[i,j]
        HΛ .+= g⁻¹[i,j] .* IIΛ[i,j]
    end;    (Hμ, HΛ)
end

function EfronRicciCurvature(II::AbstractMatrix{<:AbstractVector{<:Number}}, g::AbstractMatrix{<:Number}, g⁻¹::AbstractMatrix{<:Number}, Σ⁻¹::AbstractMatrix{<:Number}, ::Nothing=nothing, args...)
    H = EfronMeanCurvature(II, g, g⁻¹, Σ⁻¹)
    @tullio Ric[i,j] := g⁻¹[a,b] * dot(II[i,a], Σ⁻¹, II[j,b])
    map(IIij->dot(IIij, Σ⁻¹, H), II) .- Ric
end
function EfronRicciCurvature(IItuple::Tuple{<:AbstractMatrix{<:AbstractVector{<:Number}},<:AbstractMatrix{<:AbstractMatrix}}, g::AbstractMatrix{<:Number}, g⁻¹::AbstractMatrix{<:Number}, Λ::AbstractMatrix{<:Number}, Λ⁻¹::AbstractMatrix{<:Number}=inv(Λ))
    IIμ, IIΛ = IItuple
    Hμ, HΛ = EfronMeanCurvature(IItuple, g, g⁻¹, Λ, Λ⁻¹)
    @tullio Ric[i,j] := g⁻¹[a,b] * _AmbientMetric(Λ, Λ⁻¹, IIμ[i,a], IIΛ[i,a], IIμ[j,b], IIΛ[j,b])
    map((μ,λ)->_AmbientMetric(Λ, Λ⁻¹, μ, λ, Hμ, HΛ), IIμ, IIΛ) .- Ric
end

function EfronRiemannCurvature(II::AbstractMatrix{<:AbstractVector{<:Number}}, g::AbstractMatrix{<:Number}, g⁻¹::AbstractMatrix{<:Number}, Σ⁻¹::AbstractMatrix{<:Number}, ::Nothing=nothing, args...)
    @tullio Riem[i,j,k,l] := dot(II[i,k], Σ⁻¹, II[j,l]) - dot(II[i,l], Σ⁻¹, II[j,k])
end
function EfronRiemannCurvature(IItuple::Tuple{<:AbstractMatrix{<:AbstractVector{<:Number}},<:AbstractMatrix{<:AbstractMatrix}}, g::AbstractMatrix{<:Number}, g⁻¹::AbstractMatrix{<:Number}, Λ::AbstractMatrix{<:Number}, Λ⁻¹::AbstractMatrix{<:Number}=inv(Λ))
    IIμ, IIΛ = IItuple
    @tullio Riem[i,j,k,l] := _AmbientMetric(Λ, Λ⁻¹, IIμ[i,k], IIΛ[i,k], IIμ[j,l], IIΛ[j,l]) - _AmbientMetric(Λ, Λ⁻¹, IIμ[i,l], IIΛ[i,l], IIμ[j,k], IIΛ[j,k])
end

## Sectional curvature with respect to coordinate basis
function EfronSectionalCurvature(II::AbstractMatrix{<:AbstractVector{T}}, g::AbstractMatrix{<:Number}, g⁻¹::AbstractMatrix{<:Number}, Σ⁻¹::AbstractMatrix{<:Number}, ::Nothing=nothing, args...) where T<:Number
    K = fill(T(NaN), size(II,1), size(II,1))
    for a in axes(II,1), b in a+1:size(II,1)
        num = dot(II[a,a], Σ⁻¹, II[b,b]) - dot(II[a,b], Σ⁻¹, II[a,b])
        denom = g[a,a] * g[b,b] - g[a,b]^2
        K[a,b] = K[b,a] = num / denom
    end;    K
end
## Sectional curvature with respect to coordinate basis
function EfronSectionalCurvature(IItuple::Tuple{<:AbstractMatrix{<:AbstractVector{T}},<:AbstractMatrix{<:AbstractMatrix}}, g::AbstractMatrix{<:Number}, g⁻¹::AbstractMatrix{<:Number}, Λ::AbstractMatrix{<:Number}, Λ⁻¹::AbstractMatrix{<:Number}=inv(Λ)) where T<:Number
    IIμ, IIΛ = IItuple
    K = fill(T(NaN), size(IIμ,1), size(IIμ,1))
    for a in axes(IIμ,1), b in a+1:size(IIμ,1)
        num = _AmbientMetric(Λ, Λ⁻¹, IIμ[a,a], IIΛ[a,a], IIμ[b,b], IIΛ[b,b]) - _AmbientMetric(Λ, Λ⁻¹, IIμ[a,b], IIΛ[a,b], IIμ[a,b], IIΛ[a,b])
        denom = g[a,a] * g[b,b] - g[a,b]^2
        K[a,b] = K[b,a] = num / denom
    end;    K
end

## norm(H)^2 / norm(II)^2
## If -> 1, then curvature mostly mean, if -> 0 then curvature anisotropic, i.e. due to few distinct parameter directions. 
function EfronCurvatureIsotropy(II::AbstractMatrix{<:AbstractVector{<:Number}}, g::AbstractMatrix{<:Number}, g⁻¹::AbstractMatrix{<:Number}, Σ⁻¹::AbstractMatrix{<:Number}, ::Nothing=nothing, args...)
    H = EfronMeanCurvature(II, g, g⁻¹, Σ⁻¹)
    Hnorm² = InnerProduct(Σ⁻¹, H)
    IInorm² = SFFNormSquared(II, g, g⁻¹, Σ⁻¹)
    Hnorm² / IInorm²
end
function EfronCurvatureIsotropy(IItuple::Tuple{<:AbstractMatrix{<:AbstractVector{<:Number}},<:AbstractMatrix{<:AbstractMatrix}}, g::AbstractMatrix{<:Number}, g⁻¹::AbstractMatrix{<:Number}, Λ::AbstractMatrix{<:Number}, Λ⁻¹::AbstractMatrix{<:Number}=inv(Λ))
    Hμ, HΛ = EfronMeanCurvature(IItuple, g, g⁻¹, Λ, Λ⁻¹)
    Hnorm² = _AmbientMetric(Λ, Λ⁻¹, Hμ, HΛ)
    IInorm² = SFFNormSquared(IItuple, g, g⁻¹, Λ, Λ⁻¹)
    Hnorm² / IInorm²
end


## Sectional curvature with respect to arbitrary given intrinsic tangent vectors
function EfronSectionalCurvatureMap(II::AbstractMatrix{<:AbstractVector{T}}, g::AbstractMatrix{<:Number}, g⁻¹::AbstractMatrix{<:Number}, Σ⁻¹::AbstractMatrix{<:Number}, ::Nothing=nothing, args...) where T<:Number
    ## Precompute Q
    k = size(II,1);    Q = zeros(T, k, k, k, k)
    for i in 1:k, j in i:k, a in 1:k, b in a:k
        val = dot(II[i,j], Σ⁻¹, II[a,b])
        Q[i,j,a,b] = Q[j,i,a,b] = Q[i,j,b,a] = Q[j,i,b,a] = Q[a,b,i,j] = Q[b,a,i,j] = Q[a,b,j,i] = Q[b,a,j,i] = val
    end
    function ExtrinsicSectionalCurvatureTensor(u::AbstractVector{S}, v::AbstractVector{S}) where S<:Number
        @boundscheck @assert length(u) == length(v) == k
        num1 = zero(S);    num2 = zero(S)
        @inbounds for i in 1:k, j in 1:k, a in 1:k, b in 1:k
            num1 += u[i]*u[j]*v[a]*v[b] * Q[i,j,a,b]
            num2 += u[i]*v[j]*u[a]*v[b] * Q[i,j,a,b]
        end
        uu = dot(u, g, u);    vv = dot(v, g, v);    uv = dot(u, g, v)
        (num1 - num2) / (uu*vv - uv^2)
    end
end

# Gives B term which is order N⁻¹. For correction, still needs to be divided by degrees of freedom k to yield W/(1 + B/k).
# Holds only for case of Gaussian noise with fixed known variance
function BartlettCorrectionFactor(II::AbstractMatrix{<:AbstractVector{<:Number}}, g::AbstractMatrix{<:Number}, g⁻¹::AbstractMatrix{<:Number}, Σ⁻¹::AbstractMatrix{<:Number}, ::Nothing=nothing, args...)
    H = EfronMeanCurvature(II, g, g⁻¹, Σ⁻¹)
    Hnorm² = InnerProduct(Σ⁻¹, H)
    IInorm² = SFFNormSquared(II, g, g⁻¹, Σ⁻¹)
    (2*IInorm² - Hnorm²) / 4
end

## Pre-whitening of II, more performant for large Σ⁻¹ with non-zero off-diagonal
function EfronRicciCurvature2(II::AbstractMatrix{<:AbstractVector{<:Number}}, g::AbstractMatrix{<:Number}, g⁻¹::AbstractMatrix{<:Number}, Σ⁻¹::AbstractMatrix{<:Number}, ::Nothing=nothing, args...)
    U = cholesky(Σ⁻¹).U;    IIw = [U * II[i,j] for i in axes(II,1), j in axes(II,2)]
    H = EfronMeanCurvature(IIw, g, g⁻¹)
    @tullio Ric[i,j] := g⁻¹[a,b] * dot(IIw[i,a], IIw[j,b])
    map(IIij->dot(IIij, H), IIw) .- Ric
end
## Pre-whitening of II, more performant for large Σ⁻¹ with non-zero off-diagonal
function EfronRiemannCurvature2(II::AbstractMatrix{<:AbstractVector{<:Number}}, g::AbstractMatrix{<:Number}, g⁻¹::AbstractMatrix{<:Number}, Σ⁻¹::AbstractMatrix{<:Number}, ::Nothing=nothing, args...)
    U = cholesky(Σ⁻¹).U;    IIw = [U * II[i,j] for i in axes(II,1), j in axes(II,2)]
    @tullio Riem[i,j,k,l] := dot(IIw[i,k], IIw[j,l]) - dot(IIw[i,l], IIw[j,k])
end

# Returns shape operator matrix (S_n)^i_j for a given normal vector n
function EfronShapeOperator(II::AbstractMatrix{<:AbstractVector{<:Number}}, g::AbstractMatrix{<:Number}, g⁻¹::AbstractMatrix{<:Number}, Σ⁻¹::AbstractMatrix{<:Number}, ::Nothing=nothing, args...)
    k = size(II,1)
    function ShapeOperator(n::AbstractVector{T}) where T<:Number
        @boundscheck @assert length(n) == length(II[1])
        S = zeros(T, k, k)
        @inbounds for i in 1:k, j in 1:k
            for a in 1:k
                S[i,j] += g⁻¹[i,a] * dot(II[a,j], Σ⁻¹, n)
            end
        end;    S
    end
end




CencovTensor(DM::AbstractDataModel; kwargs...) = X::AbstractVector -> CencovTensor(DM, X; kwargs...)
"""
    CencovTensor(DM::AbstractDataModel, mle::AbstractVector; ADmode::Val=Val(:ForwardDiff), kwargs...)
Computes the (0,3) Amari-Čencov tensor ``C_{ijk}(\\theta) = \\mathrm{E}(\\pdv{\\ell}{\\theta^i} \\pdv{\\ell}{\\theta^j} \\pdv{\\ell}{\\theta^k})`` for data with Gaussian noise of known or unknown variance.
Writing ``J_i = \\partial_i\\mu``, ``\\Lambda = \\Sigma^{-1}``, and ``A_i = \\partial_i\\Lambda``, its components are
```math
C_{ijk} = -J_i^\\top A_k J_j - J_i^\\top A_j J_k - J_j^\\top A_i J_k - \\operatorname{tr}(\\Sigma A_i \\Sigma A_j \\Sigma A_k).
```
Only first derivatives enter and the tensor vanishes identically for fixed covariance, including for nonlinear models.
Estimated uncertainties are supported for `DataSetUncertain`; models with simultaneously estimated x-uncertainties are not (currently) supported.
"""
function CencovTensor(DM::AbstractDataModel, mle::AbstractVector{T}; ADmode::Val=Val(:ForwardDiff), EmbeddingFn::Function=p -> EmbeddingMap(DM,p),
                        yInvCovGenerator::Function=p->yInvCovProper(DM,p), Σ⁻¹::AbstractMatrix{<:Number}=yInvCovGenerator(mle), Inverter::Function=inv,
                        ∂Σ⁻¹::Union{Nothing,AbstractArray{<:Number,3}}=HasEstimatedUncertainties(DM) ? GetMatrixJac(ADmode, yInvCovGenerator, length(mle), size(Σ⁻¹))(mle) : nothing, kwargs...) where T <: Number
    HasEstimatedUncertainties(DM) && HasXerror(DM) && throw(ArgumentError("CencovTensor: models with estimated x-uncertainties are not supported yet."))
    isnothing(∂Σ⁻¹) && return Zeros(T, length(mle), length(mle), length(mle))
    J = GetJac(ADmode, EmbeddingFn)(mle)
    _CencovTensor(J, Σ⁻¹, ∂Σ⁻¹; Inverter)
end
function _CencovTensor(J::AbstractMatrix{T1}, Σ⁻¹::AbstractMatrix{T2}, ∂Σ⁻¹::AbstractArray{T3,3}; Inverter::Function=inv) where {T1<:Number,T2<:Number,T3<:Number}
    @boundscheck @assert size(J,1) == size(Σ⁻¹,1) == size(Σ⁻¹,2) == size(∂Σ⁻¹,1) == size(∂Σ⁻¹,2)
    @boundscheck @assert size(J,2) == size(∂Σ⁻¹,3)
    Σ = Inverter(Σ⁻¹);    k = size(J,2)
    # Precompute the mean-covariance contractions and covariance-scaled precision derivatives
    M = [transpose(J) * view(∂Σ⁻¹, :, :, i) * J for i in 1:k]
    B = [Σ * view(∂Σ⁻¹, :, :, i) for i in 1:k]
    C = zeros(promote_type(T1,T2,T3), k, k, k)
    for i in 1:k, j in i:k
        Bij = B[i] * B[j]
        for l in j:k
            # tr(B_i B_j B_l), without forming another matrix product
            covariance = sum(Bij[a,b] * B[l][b,a] for a in axes(Bij,1), b in axes(Bij,2))
            value = -(M[l][i,j] + M[j][i,l] + M[i][j,l] + covariance)
            # Symmetric precision derivatives make the trace symmetric in all three indices
            C[i,j,l] = C[i,l,j] = C[j,i,l] = C[j,l,i] = C[l,i,j] = C[l,j,i] = value
        end
    end;    C
end


"""
    EChristoffelSymbol(DM::AbstractDataModel, MLE::AbstractVector=MLE(DM); kwargs...)
Computes the (1,2) Christoffel symbol of the e-connection on the parameter manifold, i.e. the α-connection with α=+1.
"""
function EChristoffelSymbol(DM::AbstractDataModel, MLE::AbstractVector=MLE(DM); g::AbstractMatrix=FisherMetric(DM, MLE), Inverter::Function=inv, g⁻¹::AbstractMatrix{<:Number}=Inverter(g), kwargs...)
    Γ = ChristoffelSymbol(DM, MLE; kwargs...)
    C = CencovTensor(DM, MLE; kwargs...)
    @tullio Γ[i,j,k] += -0.5 * g⁻¹[i,a] * C[a,j,k]
    Γ
end
"""
    MChristoffelSymbol(DM::AbstractDataModel, MLE::AbstractVector=MLE(DM); kwargs...)
Computes the (1,2) Christoffel symbol of the m-connection on the parameter manifold, i.e. the α-connection with α=-1.
"""
function MChristoffelSymbol(DM::AbstractDataModel, MLE::AbstractVector=MLE(DM); g::AbstractMatrix=FisherMetric(DM, MLE), Inverter::Function=inv, g⁻¹::AbstractMatrix{<:Number}=Inverter(g), kwargs...)
    Γ = ChristoffelSymbol(DM, MLE; kwargs...)
    C = CencovTensor(DM, MLE; kwargs...)
    @tullio Γ[i,j,k] += +0.5 * g⁻¹[i,a] * C[a,j,k]
    Γ
end