


"""
    ProjectToLevel!(θ::AbstractVector{<:Number}, loglike::Function, C::Number; ADmode::Val=Val(:ForwardDiff), maxiters::Int=50, tol::Real=1e-10)
Projects `θ` onto the level set `loglike(θ) = C` using damped gradient steps and returns `(θ, residual)`.
"""
function ProjectToLevel!(θ::AbstractVector{<:Number}, loglike::Function, C::Number; ADmode::Val=Val(:ForwardDiff), Gradient!::Function=GetGrad!(ADmode, loglike), maxiters::Int=50, tol::Real=1e-10, reg::Real=1e-13)
    g = similar(θ)
    for i in 1:maxiters
        r = loglike(θ) - C
        abs(r) <= tol && return θ, abs(r)
        Gradient!(g, θ)
        # Scalar Newton step along the gradient direction
        α = r / (dot(g, g) + reg)
        θ .-= α .* g
    end;    θ, abs(loglike(θ) - C)
end


## Computes extremal parameter configuration on confidence boundary, which produces the most extreme prediction at a fixed confidence level
function RefineInitialCondition(DM::AbstractDataModel, t0::Real, ConfNum::Real=2; Confnum::Real=ConfNum, kwargs...)
    RefineInitialCondition(DM, MLE(DM), t0, ConfNum; Confnum, kwargs...)
end

"""
    RefineInitialCondition(DM::AbstractDataModel, θguess::AbstractVector{<:Number}, t0::Real, ConfNum::Real=2; TransformGuess::Bool=true, meth=Optim.IPNewton(), sense::Int=1, dof::Real=DOF(DM), 
    constraint::Function=loglikelihood(DM), objective::Function=only∘SafePredictor(DM), C::Real=LogLikeMLE(DM)-0.5*icdfThreshold(dof, Confnum), kwargs...)
Solves constrained optimization problem which tries to maximize or minimize `objective(t0,p)` for fixed `t0` depending on `sense` under the constraint that `constraint(θ) == C`.
For default settings, `objective(t,θ)` is a scalar prediction and the constraint is that the log-likelihood is on a given level set.
`θguess` serves as a warm start (use the `MLE` if nothing better is known). Set `TransformGuess = false` to skip the seed construction and trust `θguess` as-is.
"""
function RefineInitialCondition(DM::AbstractDataModel, θguess::AbstractVector{<:Number}, t0::Real, ConfNum::Real=2; Confnum::Real=ConfNum, 
            constraint::Function=loglikelihood(DM), dof::Real=DOF(DM), loglikeMLE::Real=LogLikeMLE(DM), objective::Function=only∘SafePredictor(DM), 
            TransformGuess::Bool=true, C::Real=loglikeMLE-0.5*icdfThreshold(dof, Confnum), meth=nothing, sense::Int=1, 
            objective_fixedt0::Function=θ -> objective(t0, θ), ZerodConstraint::Function=θ -> constraint(θ) - C,
            SeedPoint::Union{Nothing,AbstractVector{<:Number}}=nothing, ConstraintTol::Real=1e-5, ContinuationLevels::Int=8, ADmode::Val=Val(:ForwardDiff), kwargs...)
    @assert abs(sense) == 1
    isfinite(C) || throw(ArgumentError("RefineInitialCondition: target constraint level C=$C is not finite; the requested confidence level (Confnum=$Confnum) is too extreme for dof=$dof."))
    θ = SolveConstrainedOptimisationProblem(objective_fixedt0, ZerodConstraint, θguess, meth; TransformGuess, sense, ADmode, kwargs...)
    Acceptable = θ -> _IsAcceptableConstrainedSolution(objective_fixedt0, ZerodConstraint, θ; sense, ConstraintTol, ADmode)
    Acceptable(θ) && return θ
    ## Warm start did not yield the requested extremum: retry from `SeedPoint`, whose signed quadratic seed
    ## selects the branch of the constrained solution deterministically.
    θanchor = isnothing(SeedPoint) ? MLE(DM) : SeedPoint
    θ2 = SolveConstrainedOptimisationProblem(objective_fixedt0, ZerodConstraint, θanchor, meth; TransformGuess=true, sense, ADmode, kwargs...)
    Acceptable(θ2) && return θ2
    ## Last resort: trace the solution branch from the MLE to the target confidence level
    θ3 = _RefineInitialConditionContinuation(objective_fixedt0, constraint, θanchor, loglikeMLE, C, meth; sense, ContinuationLevels, ConstraintTol, ADmode, kwargs...)
    Acceptable(θ3) || @warn "RefineInitialCondition: could not certify the extremum selected by sense=$sense on the confidence boundary."
    θ3
end

## Verifies that `θ` solves the constrained problem "maximize sense*objective_fixedt0 subject to ZerodConstraint(θ) == 0":
## the constraint must be satisfied and the Lagrangian curvature projected onto the tangent space of the
## constraint level set must be negative semidefinite (i.e. `sense*objective` attains a local maximum there).
function _IsAcceptableConstrainedSolution(objective_fixedt0::Function, ZerodConstraint::Function, θ::AbstractVector{<:Number};
        sense::Int=1, ADmode::Val=Val(:ForwardDiff), ConstraintTol::Real=1e-5, StationarityTol::Real=1e-4, CurvatureRelTol::Real=1e-4)
    all(isfinite, θ) || return false
    abs(ZerodConstraint(θ)) <= ConstraintTol || return false
    n = length(θ)
    ObjectiveGradient! = GetGrad!(ADmode, objective_fixedt0);    ConstraintGradient! = GetGrad!(ADmode, ZerodConstraint)
    gobj = similar(θ);    gcon = similar(θ)
    ObjectiveGradient!(gobj, θ);    ConstraintGradient!(gcon, θ)
    ngc = dot(gcon, gcon)
    ngc <= sqrt(eps(eltype(θ))) && return false # θ sits at a stationary point of the constraint itself: branch is ambiguous
    N = nullspace(gcon') # orthonormal basis of the tangent space of the constraint level set
    size(N, 2) == 0 && return true # univariate parameter space: no tangential curvature to check
    ## At a KKT point the tangential component of sense·gobj vanishes; a large one means θ is not a stationary point at all
    norm(N' * (sense .* gobj)) <= StationarityTol * max(one(eltype(θ)), norm(gobj)) || return false
    ## Multiplier estimated from the stationarity condition sense·gobj + λ·gcon = 0
    λ = -sense * dot(gcon, gobj) / ngc
    ## λ < 0 means `sense*objective` increases towards the interior of the confidence region, i.e. θ lies on the opposite side
    λ < 0 && return false
    ObjectiveHessian! = GetHess!(ADmode, objective_fixedt0);    ConstraintHessian! = GetHess!(ADmode, ZerodConstraint)
    Hobj = similar(θ, n, n);    Hcon = similar(θ, n, n)
    ObjectiveHessian!(Hobj, θ);    ConstraintHessian!(Hcon, θ)
    Q = sense .* Hobj .+ λ .* Hcon
    E = eigvals(Symmetric(N' * Q * N))
    ## A strictly positive tangential curvature means `sense*objective` attains a local minimum there,
    ## i.e. the solver converged to the opposite extremum.
    maximum(E) <= CurvatureRelTol * max(1e-12, maximum(abs, E))
end

## Traces the solution branch of the constrained problem from `θanchor` (a stationary point of `constraint`, e.g. the MLE)
## to the target constraint value `C` by gradually increasing the log-likelihood gap. Since the signed quadratic seed at the
## first (tiny) level selects the branch deterministically and subsequent levels are solved from the previous solution,
## the KKT solver stays on the branch selected by `sense`. The step size grows by `StepGrowth` after successful levels and
## shrinks towards the previous level on failures.
function _RefineInitialConditionContinuation(objective_fixedt0::Function, constraint::Function, θanchor::AbstractVector{T}, loglikeMLE::Real, C::Real, meth;
        sense::Int=1, ContinuationLevels::Int=8, MaxStepRetries::Int=4, StepGrowth::Real=1.5, ConstraintTol::Real=1e-5, ADmode::Val=Val(:ForwardDiff), kwargs...) where T<:Number
    Δtarget = loglikeMLE - C
    Δtarget <= 0 && return copy(θanchor)
    θprev = copy(θanchor);    Δprev = zero(Δtarget);    Δ = Δtarget / 2.0^(ContinuationLevels - 1)
    nsteps = max(1, ceil(Int, log(Δtarget / Δ) / log(StepGrowth)))
    attempts = 0;    MaxAttempts = nsteps * (MaxStepRetries + 1)
    while attempts < MaxAttempts
        LevelConstraint = θ -> constraint(θ) - (loglikeMLE - Δ)
        θtry = SolveConstrainedOptimisationProblem(objective_fixedt0, LevelConstraint, θprev, meth; TransformGuess=true, sense, ADmode, kwargs...)
        if _IsAcceptableConstrainedSolution(objective_fixedt0, LevelConstraint, θtry; sense, ConstraintTol, ADmode)
            θprev = θtry;    Δprev = Δ
            Δ == Δtarget && break
            Δ = min(Δtarget, StepGrowth * Δ) # grow step after a successful level
        else
            Δ = (Δ + Δprev) / 2 # retry with a smaller step towards the previous level
        end
        attempts += 1
    end
    Δ == Δtarget || @warn "RefineInitialCondition: continuation only reached a log-likelihood gap of $Δ instead of $Δtarget, returning intermediate result."
    θprev
end



## Consolidate function with version that does not take C anymore but already absorbed into constraint
function SolveConstrainedOptimisationProblem(objective_fixedt0::Function, constraint::Function, θguess::AbstractVector{<:Number}, C::Real, meth; kwargs...)
    ZerodConstraint(θ) = constraint(θ) - C
    SolveConstrainedOptimisationProblem(objective_fixedt0, ZerodConstraint, θguess, meth; kwargs...)
end


### Overload in extension
function SolveConstrainedOptimisationProblem(objective_fixedt0::Function, constraint::Function, θguess::AbstractVector{<:Number}, meth; kwargs...)
    throw("Need to load NonlinearSolve.jl first or pass explicit solve method as final positional argument or kwarg `meth`.")
end

function _ConstrainedOptimisationInitialGuess(ZerodConstraint::Function, θguess::AbstractVector{T}, gobjcache::Union{AbstractArray,DiffCache}, gconcache::Union{AbstractVector,DiffCache}, Hconcache::Union{AbstractMatrix,DiffCache};
                        sense::Int=1, reg::Real=1e-14, ADmode::Val=Val(:ForwardDiff), ObjectiveGradient!::Function, ConstraintGradient!::Function, ConstraintHessian!::Function,
                        ProjectFirst::Bool=true, ProjectIters::Int=1, ProjectTol::Real=1e-4, InteriorTol::Real=1e-2) where T<:Number
    n = length(θguess)
    gobj = UnrollCache(gobjcache, θguess);    gcon = UnrollCache(gconcache, θguess)
    ObjectiveGradient!(gobj, θguess);    ConstraintGradient!(gcon, θguess)
    Δ = ZerodConstraint(θguess)

    if norm(gcon) <= InteriorTol
        # θguess is near a stationary point of the constraint (e.g. the MLE):
        # quadratic branch-selecting seed, signed by `sense`.
        Hcon = UnrollCache(Hconcache, θguess);    ConstraintHessian!(Hcon, θguess)
        Hcon .*= -1
        @inbounds for i in 1:n    Hcon[i, i] += reg    end
        d = Hcon \ gobj
        q = dot(gobj, d)

        if isfinite(Δ) && isfinite(q) && Δ > 0 && q > 0
            α0 = sqrt(2 * Δ / q)
            θseed = θguess .+ sense .* α0 .* d
            # λ follows from the KKT condition sense·gobj + λ·gcon = 0 evaluated on the quadratic model,
            # where gcon(seed) ≈ -sense·α0·gobj, i.e. λ = 1/α0, independent of `sense`.
            λseed = sqrt(q / (2 * Δ))
        else
            # Conservative fallback: a small step along ±∇(objective)
            gnorm = norm(gobj)
            if gnorm > reg
                θseed = θguess .+ sense .* 0.1 .* (gobj ./ gnorm)
            else
                θseed = copy(θguess)
            end
            λseed = T(sense)
        end
    else
        # θguess already near the constraint contour: refine in place.
        # Estimate λ from the stationarity condition sense·gobj + λ·gcon = 0
        θseed = copy(θguess)
        λseed = -sense * dot(gcon, gobj) / (dot(gcon, gcon) + reg)
    end
    ProjectFirst && (θseed = ProjectToLevel!(θseed, ZerodConstraint, 0; ADmode, Gradient! =ConstraintGradient!, maxiters=ProjectIters, tol=ProjectTol, reg)[1])
    θseed, λseed
end

"""
    SolveConstrainedOptimisationProblem(objective_fixedt0::Function, ZerodConstraint::Function, θguess::AbstractVector{<:Real}, meth::SciMLBase.AbstractNonlinearAlgorithm;
                            sense::Int=1, reg::Real=1e-14, maxiters::Int=100, tol::Real=1e-10, ADmode::Val=Val(:ForwardDiff), 
                            TransformGuess::Bool=true, ProjectFirst::Bool=true, ProjectIters::Int=1, ProjectTol::Real=1e-4, InteriorTol::Real=1e-2, kwargs...)
Solves constrained optimisation problem for objective `objective_fixedt0(θ)` under the constraint that `ZerodConstraint(θ) == 0`.
For `sense == +1`, the given objective is maximized, for `sense == -1`, the objective is minimized.
If the initial guess is already known to be reasonably accurate, this projection step can be avoided by setting `TransformGuess = false`.
"""
function SolveConstrainedOptimisationProblem(objective_fixedt0::Function, ZerodConstraint::Function, θguess::AbstractVector{T}, meth::SciMLBase.AbstractNonlinearAlgorithm;
                NuisanceDirMatrix=nothing, NullSpace=nothing, verbose::Bool=false, 
                sense::Int=1, reg::Real=1e-14, maxiters::Int=100, tol::Real=1e-10, Full::Bool=false, ADmode::Val=Val(:ForwardDiff), levels::Int=1, 
                ObjectiveGradient!::Function=GetGrad!(ADmode, objective_fixedt0), ObjectiveHessian!::Function=GetHess!(ADmode, objective_fixedt0),
                ConstraintGradient!::Function=GetGrad!(ADmode, ZerodConstraint), ConstraintHessian!::Function=GetHess!(ADmode, ZerodConstraint), 
                TransformGuess::Bool=false, ProjectFirst::Bool=true, ProjectIters::Int=1, ProjectTol::Real=1e-4, InteriorTol::Real=1e-2,
                lower::AbstractVector=Fill(-Inf, length(θguess)), upper::AbstractVector=Fill(Inf, length(θguess)), 
                Domain::HyperCube=HyperCube(lower, upper), kwargs...) where T<:Number
    @assert abs(sense) == 1;    n = length(θguess)
    @assert length(lower) == n == length(upper) == length(Domain)
    ## Use DiffCache and make derivative getters inplace? Use Score and CostHessian
    gobj = DiffCache(similar(θguess); levels);    gcon = DiffCache(similar(θguess); levels)
    Hobj = DiffCache(similar(θguess, length(θguess), length(θguess)); levels);    Hcon = DiffCache(similar(θguess, length(θguess), length(θguess)); levels)
    θseed, λseed = if TransformGuess
        _ConstrainedOptimisationInitialGuess(ZerodConstraint, θguess, gobj, gcon, Hcon; sense, reg, ADmode, ObjectiveGradient!, ConstraintGradient!, ConstraintHessian!, ProjectFirst, ProjectIters, ProjectTol, InteriorTol)
    else
        copy(θguess), T(sense)
    end
    x0 = vcat(θseed, λseed)

    function residual!(F, x, p)
        θ = @view x[1:n];      λ = x[end]
        gobj = UnrollCache(gobj, x)
        gcon = UnrollCache(gcon, x)
        ObjectiveGradient!(gobj, θ)
        ConstraintGradient!(gcon, θ)

        F[1:n] .= sense .* gobj .+ λ .* gcon
        F[n + 1] = ZerodConstraint(θ)
        nothing
    end
    function jacobian!(J, x, p)
        θ = @view x[1:n];      λ = x[end]
        gcon = UnrollCache(gcon, x)
        Hobj = UnrollCache(Hobj, x)
        Hcon = UnrollCache(Hcon, x)
        ConstraintGradient!(gcon, θ)
        ObjectiveHessian!(Hobj, θ)
        ConstraintHessian!(Hcon, θ)

        J .= 0
        J[1:n, 1:n] .= sense .* Hobj .+ λ .* Hcon
        @inbounds for i in 1:n    J[i, i] += reg     end
        J[1:n, n + 1] .= gcon
        J[n + 1, 1:n] .= gcon
        nothing
    end
    nlf = NonlinearFunction(residual!; jac = jacobian!)
    prob = NonlinearProblem(nlf, x0, nothing)
    sol = solve(prob, meth; abstol=tol, reltol=tol, maxiters, kwargs...)
    Full ? sol : sol.u[1:n]
end

function SolveConstrainedOptimisationProblem(objective_fixedt0::Function, ZerodConstraint::Function, θguess::AbstractVector{T}, meth::Optim.AbstractConstrainedOptimizer;
                NuisanceDirMatrix=nothing, NullSpace=nothing, verbose::Bool=false, 
                sense::Int=1, reg::Real=1e-14, maxiters::Int=100, tol::Real=1e-10, Full::Bool=false, ADmode::Val=Val(:ForwardDiff), levels::Int=1, 
                ObjectiveGradient!::Function=GetGrad!(ADmode, objective_fixedt0), ObjectiveHessian!::Function=GetHess!(ADmode, objective_fixedt0),
                ConstraintGradient!::Function=GetGrad!(ADmode, ZerodConstraint), ConstraintHessian!::Function=GetHess!(ADmode, ZerodConstraint), 
                TransformGuess::Bool=false, ProjectFirst::Bool=true, ProjectIters::Int=1, ProjectTol::Real=1e-4, InteriorTol::Real=1e-2, 
                lower::AbstractVector=Fill(-Inf, length(θguess)), upper::AbstractVector=Fill(Inf, length(θguess)), 
                Domain::HyperCube=HyperCube(lower, upper), kwargs...) where T<:Number
    @assert abs(sense) == 1
    @assert length(lower) == length(θguess) == length(upper) == length(Domain)
    gcon = similar(θguess)
    startz = if TransformGuess
        gobj = similar(θguess);      Hcon = similar(θguess, length(θguess), length(θguess))
        _ConstrainedOptimisationInitialGuess(ZerodConstraint, θguess, gobj, gcon, Hcon; sense, reg, ADmode, ObjectiveGradient!, ConstraintGradient!, ConstraintHessian!, ProjectFirst, ProjectIters, ProjectTol, InteriorTol)[1]
    else
        copy(θguess)
    end
    ## Optim always minimizes: rescale the objective by -sense so that `sense = +1` maximizes and `sense = -1` minimizes,
    ## matching the KKT convention of the NonlinearSolve method.
    ScaledObjective = x -> -sense * objective_fixedt0(x)
    ScaledObjectiveGradient!(g, x) = (ObjectiveGradient!(g, x);     g .*= -sense)
    ScaledObjectiveHessian!(H, x) = (ObjectiveHessian!(H, x);     H .*= -sense)
    df = Optim.TwiceDifferentiable(ScaledObjective, ScaledObjectiveGradient!, ScaledObjectiveHessian!, startz)
    
    con_c!(c, z) = (c[1] = ZerodConstraint(z))
    con_jacobian!(J, z) = (ConstraintGradient!(gcon, z);   J[1, :] .= gcon;     nothing)
    con_hessian!(H, z, λ) = (ConstraintHessian!(H, z);     H .*= λ[1];     nothing)

    dfc = Optim.TwiceDifferentiableConstraints(con_c!, con_jacobian!, con_hessian!, Domain.L, Domain.U, [zero(T)], [zero(T)])
    result = Optim.optimize(df, dfc, startz, meth, Optim.Options(; iterations=maxiters, g_tol=tol, g_abstol=tol, kwargs...))
    Full ? result : GetMinimizer(result)
end

### Use radial line search
function SolveConstrainedOptimisationProblem(objective_fixedt0::Function, ZerodConstraint::Function, θguess::AbstractVector{T}, linesearchmeth::Roots.AbstractUnivariateZeroMethod; OptimMeth=DefaultFirstOrderOptimizer,
                NuisanceDirMatrix::AbstractMatrix{<:Number}=(@view Eye(length(θguess))[:, 1:end-1]), NullSpace::AbstractMatrix{<:Number}=reshape(BasisVector(length(θguess), length(θguess)), :, 1), 
                sense::Int=1, reg::Real=1e-14, tol::Real=1e-10, Full::Bool=false, ADmode::Val=Val(:ForwardDiff), levels::Int=1, 
                ObjectiveGradient!::Function=GetGrad!(ADmode, objective_fixedt0), ObjectiveHessian!::Function=GetHess!(ADmode, objective_fixedt0),
                ConstraintGradient!::Function=GetGrad!(ADmode, ZerodConstraint), ConstraintHessian!::Function=GetHess!(ADmode, ZerodConstraint), 
                TransformGuess::Bool=false, ProjectFirst::Bool=true, ProjectIters::Int=1, ProjectTol::Real=1e-4, InteriorTol::Real=1e-2, 
                lower::AbstractVector=Fill(-Inf, length(θguess)), upper::AbstractVector=Fill(Inf, length(θguess)), 
                Domain::HyperCube=HyperCube(lower, upper), kwargs...) where T<:Number
    @assert abs(sense) == 1
    @assert length(lower) == length(θguess) == length(upper) == length(Domain)
    gcon = similar(θguess)
    startz = if TransformGuess
        gobj = similar(θguess);      Hcon = similar(θguess, length(θguess), length(θguess))
        _ConstrainedOptimisationInitialGuess(ZerodConstraint, θguess, gobj, gcon, Hcon; sense, reg, ADmode, ObjectiveGradient!, ConstraintGradient!, ConstraintHessian!, ProjectFirst, ProjectIters, ProjectTol, InteriorTol)[1]
    else
        copy(θguess)
    end

    result = try
        ThresholdLinesearch(ZerodConstraint, NuisanceDirMatrix, Zeros(length(θguess)), startz[end], startz[1:end-1]; 
                # ConstraintGradient!=EmbedScore(CostGradient, ReconstructModelParams, startz, FullInitial; ADmode, Jac!, levels), # CostHessian!=ConstraintHessian!,
                NullSpace, meth=linesearchmeth, tol, Domain, OptimMeth, kwargs...)
    catch E;
        E isa Roots.ConvergenceFailed ? (@warn "$E";   fill(Inf, length(startz))) : rethrow(E)
    end
    Full ? result : GetMinimizer(result)
end


### Projects FullInitial onto given confidence boundary strictly radially in the subspace defined by `FixedInds`.
function SolvePointSphereOptimisationProblem(DM::AbstractDataModel, FixedInds::AbstractVector{<:Int}, FullInitial::AbstractVector{<:Number}, meth=nothing; factor::Real=1, XP::AbstractVector=zeros(length(FullInitial)), 
                    CostFunction::Function=Negloglikelihood(DM), Confnum::Real=2, dof::Real=DOF(DM), IC::Real=icdfThreshold(dof, Confnum), loglikeMLE::Real=LogLikeMLE(DM), C::Real=-(loglikeMLE-0.5*IC), ADmode::Val=Val(:ForwardDiff), levels::Int=1, 
                    ## Old (unmodified) CostHessian and NegScore pre embedding:
                    CostGradient::Function=NegScore(DM), CostHessian::Function=CostHessian(DM), ConstraintTrafo::Function=identity,
                    GenerateNewScore::Bool=true, GenerateNewCostHessian::Bool=false, 
                    Multistart::Int=0, MultistartDomain::Union{Nothing,HyperCube}=nothing, TryCatchOptimizer::Bool=false, Full::Bool=false, maxval::Real=1, ValInserter::Function=InformationGeometry.ValInserter,
                    TransformGuess::Bool=false, ProjectFirst::Bool=true, ProjectIters::Int=1, ProjectTol::Real=1e-4, InteriorTol::Real=1e-2,
                    radiuslower::Real=1e-7, radiusupper::Real=1e3, Domain::Union{Nothing,HyperCube}=nothing, kwargs...)
    @assert all(1 .≤ FixedInds .≤ length(FullInitial)) && allunique(FixedInds)
    @assert 0 ≤ radiuslower < radiusupper
    XPsub = view(XP, FixedInds)
    ParameterDirection = view(FullInitial, FixedInds) .- XPsub
    @assert !iszero(norm(ParameterDirection)) "FullInitial - XP must have a nonzero component in span(Directions)."
    NuisanceInds = setdiff(1:length(FullInitial), FixedInds)
    startz = vcat(view(FullInitial, NuisanceInds) .- view(XP, NuisanceInds), 1.0)
    V = ValInserter(FixedInds, ParameterDirection, FullInitial) # Inserted values will be completely replaced anyway
    function ReconstructModelParams(z::AbstractVector)
        Res = V((@view z[1:end-1]) .+ view(XP, NuisanceInds))
        Res[FixedInds] .= XPsub .+ abs(z[end]) .* ParameterDirection
        Res
    end
    Jac! = GetJac!(ADmode, ReconstructModelParams)
    ZerodConstraintUntransformed(z::AbstractVector) = CostFunction(ReconstructModelParams(z))-C
    ZerodConstraint = ConstraintTrafo === identity ? ZerodConstraintUntransformed : ConstraintTrafo∘ZerodConstraintUntransformed
    ConstraintGradient! = GenerateNewScore ? GetGrad!(ADmode, ZerodConstraint) : EmbedScore(CostGradient, ReconstructModelParams, startz, FullInitial; ADmode, Jac!, levels)
    ConstraintHessian! = GenerateNewCostHessian ? GetHess!(ADmode, ZerodConstraint) : EmbedFisher(CostHessian, ReconstructModelParams, startz, FullInitial; ADmode, Jac!, levels)
    ## SolveConstrainedOptimisationProblem rescales the objective by -sense internally, so the objective is passed unscaled here
    MaximizationObjective(z::AbstractVector) = factor * abs(z[end])
    MaximizationGradient!(g, z::AbstractVector) = (g .= 0; g[end] = factor * Sgn(z[end]))
    MaximizationHessian!(H, z::AbstractVector) = (H .= 0)
    if isnothing(Domain)
        lower = fill(-Inf, length(startz)-1);     upper = fill(Inf, length(startz)-1)
    else
        @assert length(Domain) == length(FullInitial)
        lower = collect(Domain.L[NuisanceInds]) .- XP[NuisanceInds]
        upper = collect(Domain.U[NuisanceInds]) .- XP[NuisanceInds]
    end
    push!(lower, radiuslower);      push!(upper, radiusupper)
    SolveOne = z -> SolveConstrainedOptimisationProblem(MaximizationObjective, ZerodConstraint, z, meth;
        ADmode, levels, sense=1, Full=false, TransformGuess, ProjectFirst, ProjectIters, ProjectTol, InteriorTol,
        lower, upper, ConstraintGradient!, ConstraintHessian!, ObjectiveGradient! = MaximizationGradient!, ObjectiveHessian! = MaximizationHessian!, kwargs...)
    if Multistart > 0
        Dom = isnothing(MultistartDomain) ? FullDomain(length(FullInitial), maxval) : MultistartDomain
        @assert length(Dom) == length(FullInitial)
        Points = GenerateSobolPoints(Dom; maxval, N=Multistart)
        for i in eachindex(Points)
            Points[i] = vcat(view(Points[i], NuisanceInds) .- view(XP, NuisanceInds), 1.0)
        end
        MinimizeFunc = (x, z; meth=nothing, timeout=nothing, Kwargs...) -> SolveOne(z)
        SortingObjective(z) = MaximizationObjective(z) -1e2*abs(ZerodConstraint(z))
        # Expects cost function
        Res = MultistartFit(MaximizationObjective, Points; MinimizeFunc, DM=nothing, showprogress=false, LogLikelihoodFn=SortingObjective, TryCatchOptimizer, kwargs...)
        Full ? Res : ReconstructModelParams(MLE(Res))
    else
        Res = SolveOne(startz)
        # Normalize for different lengths between NonlinearSolve and Optim
        Full ? Res : ReconstructModelParams(GetMinimizer(Res))
    end
end


### Projects `FullInitial` onto a confidence boundary strictly radially in the subspace spanned by the columns of `Directions`.
function SolvePointSphereOptimisationProblem(DM::AbstractDataModel, Directions::AbstractMatrix{<:Number}, FullInitial::AbstractVector{<:Number}, meth=nothing; factor::Real=1, XP::AbstractVector=zeros(length(FullInitial)),
                    CostFunction::Function=Negloglikelihood(DM), Confnum::Real=2, dof::Real=DOF(DM), IC::Real=icdfThreshold(dof, Confnum), loglikeMLE::Real=LogLikeMLE(DM), C::Real=-(loglikeMLE-0.5*IC), ADmode::Val=Val(:ForwardDiff), levels::Int=1,
                    ## Old (unmodified) CostHessian and NegScore pre embedding:
                    CostGradient::Function=NegScore(DM), CostHessian::Function=CostHessian(DM), ConstraintTrafo::Function=identity,
                    GenerateNewScore::Bool=true, GenerateNewCostHessian::Bool=false,
                    Multistart::Int=0, MultistartDomain::Union{Nothing,HyperCube}=nothing, TryCatchOptimizer::Bool=false, Full::Bool=false, maxval::Real=1,
                    NuisanceBasis::Union{Nothing,AbstractMatrix}=nothing, TransformGuess::Bool=false, ProjectFirst::Bool=true, ProjectIters::Int=1, ProjectTol::Real=1e-4,
                    InteriorTol::Real=1e-2, radiuslower::Real=1e-7, radiusupper::Real=1e3, kwargs...)
    n = length(FullInitial);    subdim = size(Directions, 2)
    @assert size(Directions, 1) == n && 0 < subdim ≤ n
    @assert rank(Directions) == subdim "Columns of Directions must be linearly independent."
    @assert length(XP) == n
    @assert 0 ≤ radiuslower < radiusupper
    if isnothing(NuisanceBasis)
        Q = Matrix(qr(Directions).Q[:, 1:n])
        NuisanceBasis = Q[:, subdim+1:end]
    end
    Basis = hcat(Directions, NuisanceBasis)
    @assert size(Basis) == (n, n) && rank(Basis) == n "Directions and NuisanceBasis must form a basis of parameter space."
    InitialCoordinates = Basis \ (FullInitial - XP)
    ParameterCoordinates = view(InitialCoordinates, 1:subdim)
    ParameterDirection = Directions * ParameterCoordinates
    @assert !iszero(norm(ParameterDirection)) "FullInitial - XP must have a nonzero component in span(Directions)."
    NuisanceCoordinates = view(InitialCoordinates, subdim+1:n)
    startz = vcat(NuisanceCoordinates, 1.0)
    function ReconstructModelParams(z::AbstractVector)
        XP .+ ParameterDirection .* abs(z[end]) .+ NuisanceBasis * (@view z[1:end-1])
    end
    Jac! = GetJac!(ADmode, ReconstructModelParams)
    ZerodConstraintUntransformed(z::AbstractVector) = CostFunction(ReconstructModelParams(z))-C
    ZerodConstraint = ConstraintTrafo === identity ? ZerodConstraintUntransformed : ConstraintTrafo∘ZerodConstraintUntransformed
    ConstraintGradient! = GenerateNewScore ? GetGrad!(ADmode, ZerodConstraint) : EmbedScore(CostGradient, ReconstructModelParams, startz, FullInitial; ADmode, Jac!, levels)
    ConstraintHessian! = GenerateNewCostHessian ? GetHess!(ADmode, ZerodConstraint) : EmbedFisher(CostHessian, ReconstructModelParams, startz, FullInitial; ADmode, Jac!, levels)
    ## SolveConstrainedOptimisationProblem rescales the objective by -sense internally, so the objective is passed unscaled here
    MaximizationObjective(z::AbstractVector) = factor * abs(z[end])
    MaximizationGradient!(g, z::AbstractVector) = (g .= 0; g[end] = factor * Sgn(z[end]))
    MaximizationHessian!(H, z::AbstractVector) = (H .= 0)
    lower = fill(-Inf, length(startz));     upper = fill(Inf, length(startz))
    lower[end] = radiuslower; upper[end] = radiusupper
    SolveOne = z -> SolveConstrainedOptimisationProblem(MaximizationObjective, ZerodConstraint, z, meth;
        ADmode, levels, sense=1, Full=false, TransformGuess, ProjectFirst, ProjectIters, ProjectTol, InteriorTol,
        lower, upper, ConstraintGradient!, ConstraintHessian!, ObjectiveGradient! = MaximizationGradient!, ObjectiveHessian! = MaximizationHessian!, kwargs...)
    if Multistart > 0
        Dom = isnothing(MultistartDomain) ? FullDomain(n, maxval) : MultistartDomain
        @assert length(Dom) == n
        Points = GenerateSobolPoints(Dom; maxval, N=Multistart)
        for i in eachindex(Points)
            Coordinates = Basis \ (Points[i] - XP)
            Points[i] = vcat(view(Coordinates, subdim+1:n), 1.0)
        end
        MinimizeFunc = (x, z; meth=nothing, timeout=nothing, Kwargs...) -> SolveOne(z)
        SortingObjective(z) = MaximizationObjective(z) -1e2*abs(ZerodConstraint(z))
        # Expects cost function
        Res = MultistartFit(MaximizationObjective, Points; MinimizeFunc, DM=nothing, showprogress=false, LogLikelihoodFn=SortingObjective, TryCatchOptimizer, kwargs...)
        Full ? Res : ReconstructModelParams(MLE(Res))
    else
        Res = SolveOne(startz)
        # Normalize for different lengths between NonlinearSolve and Optim
        Full ? Res : ReconstructModelParams(GetMinimizer(Res))
    end
end


## Returns new points to add
function BisectInds(FullPs::AbstractVector{T}; factor::Real=1.5, SubSetter::Function=identity, Norm::Function=norm, Median::Function=median) where T<:AbstractVector{<:Number}
    Ps = map(SubSetter, FullPs);    Ds = map(Norm, diff(Ps));    Med = Median(Ds);    Thresh = factor * Med
    Res = [(FullPs[i] .+ FullPs[i+1])./2 for i in eachindex(Ds) if Ds[i] > Thresh]
    Norm(Ps[1]-Ps[end]) > Thresh && push!(Res, (FullPs[1] .+ FullPs[end])./2)
    length(Res) == 0 ? T[] : Res
end

## Project points to two dimensions and order original points counter-clockwise based on projections
function ReorderPointsCCW(FullPs::AbstractVector{<:AbstractVector}; SubSetter::Function=identity, rev::Bool=false,
                    Ps::AbstractVector=map(SubSetter,FullPs), SubSettedMeanPoint::AbstractVector{<:Number}=mean(Ps))
    @assert ConsistentElDims(Ps) == 2
    order = map(p->mod2pi(atan(p[2]-SubSettedMeanPoint[2], p[1]-SubSettedMeanPoint[1])+2π), Ps)
    if !issorted(order; rev)
        @view FullPs[sortperm(order; rev)]
    else
        FullPs
    end
end

function IterativeBisectInds(Ps::AbstractVector{<:AbstractVector}; maxiters::Int=2, ProcessPoints::Function=identity, SubSetter::Function=identity, parallel::Bool=false, 
            XP::AbstractVector{<:Number}=Float64[], SubSettedMeanPoint::Union{Nothing,AbstractVector{<:Number}}=(length(XP) > 0 ? SubSetter(XP) : nothing), kwargs...)
    SubSettedMeanPointTuple = (!isnothing(SubSettedMeanPoint) ? (;SubSettedMeanPoint=SubSettedMeanPoint) : (;))
    Pts = collect(ReorderPointsCCW(Ps; SubSetter, SubSettedMeanPointTuple...))
    for i in 1:maxiters
        ExtraPts = BisectInds(Pts; SubSetter, kwargs...)
        length(ExtraPts) == 0 && break
        Pts = ReorderPointsCCW([Pts; (parallel ? pmap : map)(ProcessPoints,ExtraPts)]; SubSetter, SubSettedMeanPointTuple...)
    end;    Pts
end

## Inner parallelism with parallel=true here should be avoided if GenericLowerTriangular already parallelises over different plots
## Outer parallelism faster since it keeps work more local
function GenerateProjectiveBoundaryPoints(DM::AbstractDataModel, FixedInds::AbstractVector{<:Int}, XP::AbstractVector=MLE(DM); N::Int=50, 
                    parallel::Bool=false, Refine::Bool=true, maxiters::Int=3, factor::Real=1.5, TransformGuess::Bool=false,
                    UnitSpherePointGenerator::Function=subdim->(@assert subdim == 2;  N::Int->[[cos(α), sin(α)] for α in range(0, 2π; length=N+1)[1:end-1]]),
                    Confnum::Real=2, dof::Real=DOF(DM), IC::Real=icdfThreshold(dof, Confnum), sqrtIC::Real=sqrt(IC), reducefactor::Real=0.9, meth=Optim.IPNewton(),
                    ## Unit sphere generates starting values for FixedInds subspace, ScalePoints also of dim FixedInds
                    L::AbstractMatrix=Eye(length(XP)), CostHessian::Function=CostHessian(DM), H::AbstractMatrix=CostHessian(XP), 
                    Hschur::AbstractMatrix=SchurComplement(H, FixedInds, setdiff(1:length(XP), FixedInds)),
                    ScaleMatrix::AbstractMatrix=(E=eigen(Symmetric(Hschur)); E.vectors * Diagonal(inv.(sqrt.(E.values))) * E.vectors'),
                    ScalePoints::Function=Pt::AbstractVector->(@view XP[FixedInds]) .+ reducefactor .* sqrtIC .* (ScaleMatrix*Pt), 
                    SeedFixedInds::Function=(Pt::AbstractVector; Kwargs...)->SolvePointSphereOptimisationProblem(DM, FixedInds, (Z=copy(XP);   Z[FixedInds] .= Pt;   Z), meth; XP, Confnum, dof, IC, TransformGuess, CostHessian, Kwargs...), kwargs...)
    @assert all(1 .≤ FixedInds .≤ length(XP)) && allunique(FixedInds)
    subdim = length(FixedInds);    Points = UnitSpherePointGenerator(subdim)(N)
    SeedFixedIndsInt = (Pt::AbstractVector; Kwargs...)->SeedFixedInds(Pt; Kwargs..., kwargs...)
    Res = (parallel ? pmap : map)(SeedFixedIndsInt∘ScalePoints, Points)
    !Refine && return Res
    IterativeBisectInds(Res; ProcessPoints=SeedFixedIndsInt∘ViewElements(FixedInds), SubSetter=ViewElements(FixedInds), parallel, maxiters, factor, XP)
end


## Generates boundary points for the projection onto the subspace spanned by the columns of `Directions`.
function GenerateProjectiveBoundaryPoints(DM::AbstractDataModel, Directions::AbstractMatrix{<:Number}, XP::AbstractVector=MLE(DM); N::Int=50,
                    parallel::Bool=false, Refine::Bool=true, maxiters::Int=3, factor::Real=1.5, TransformGuess::Bool=false,
                    UnitSpherePointGenerator::Function=subdim->(@assert subdim == 2; N::Int->[[cos(α), sin(α)] for α in range(0, 2π; length=N+1)[1:end-1]]),
                    Confnum::Real=2, dof::Real=DOF(DM), IC::Real=icdfThreshold(dof, Confnum), sqrtIC::Real=sqrt(IC), reducefactor::Real=0.9, meth=Optim.IPNewton(),
                    CostHessian::Function=CostHessian(DM), H::AbstractMatrix=CostHessian(XP), SeedNuisanceBasis::Union{Nothing,AbstractMatrix}=nothing,
                    ScaleMatrix::AbstractMatrix=let
                        k = size(Directions, 2);    Q = isnothing(SeedNuisanceBasis) ? Matrix(qr(Directions).Q[:, 1:length(XP)])[:, k+1:end] : SeedNuisanceBasis
                        B = hcat(Directions, Q);    HB = B' * H * B
                        Hprofile = k == length(XP) ? HB : SchurComplement(HB, 1:k, k+1:length(XP))
                        E = eigen(Symmetric(Hprofile));     E.vectors * Diagonal(inv.(sqrt.(E.values))) * E.vectors'
                    end,
                    ScalePoints::Function=Pt::AbstractVector->XP .+ reducefactor .* sqrtIC .* (Directions * (ScaleMatrix * Pt)), 
                    SeedDirections::Function=(Pt::AbstractVector; Kwargs...)->SolvePointSphereOptimisationProblem(DM, Directions, Pt, meth; XP, Confnum, dof, IC, TransformGuess, CostHessian, Kwargs...), kwargs...)
    @assert size(Directions, 1) == length(XP) && size(Directions, 2) > 0
    @assert rank(Directions) == size(Directions, 2) "Columns of Directions must be linearly independent."
    @assert size(ScaleMatrix) == (size(Directions, 2), size(Directions, 2))
    subdim = size(Directions, 2);    Points = UnitSpherePointGenerator(subdim)(N)
    SeedDirectionsInt = (Pt::AbstractVector; Kwargs...)->SeedDirections(Pt; Kwargs..., kwargs...)
    Res = (parallel ? pmap : map)(SeedDirectionsInt∘ScalePoints, Points)
    !Refine && return Res
    ProjectionCoordinates = (Directions' * Directions) \ Directions'
    IterativeBisectInds(Res; ProcessPoints=SeedDirectionsInt, SubSetter=x->ProjectionCoordinates*x, parallel, maxiters, factor, XP)
end

## N corresponds to nuisance inds, F is indices of interest
SchurComplement(H::AbstractMatrix, F::AbstractVector{<:Int}, N::AbstractVector{<:Int}) = @views H[F, F] - H[F, N] * (H[N, N] \ H[N, F])


"""
GenericLowerTriangular(DM::AbstractDataModel, paridxs::AbstractVector{<:Int}=1:pdim(DM); MLE::AbstractVector=MLE(DM), 
            ProcessInds::Function=(inds; Kwargs...)->collect(GenerateProjectiveBoundaryPoints(DM, inds, MLE; Kwargs...)),
            parallel::Bool=true, parallelinner::Bool=!parallel, plot::Bool=isloaded(:Plots), kwargs...)
Plots projections of confidence region onto planes spanned by all pairs of parameters in `paridxs` to show non-linearity of parameter interdependence.

`parallel=true` parallelizes over parameter pairs and is the recommended default. 
Set `parallelinner=true` only when outer parallelism is disabled since enabling both creates significant scheduling overhead.
"""
function GenericLowerTriangular(DM::AbstractDataModel, paridxs::AbstractVector{<:Int}=1:pdim(DM); MLE::AbstractVector=MLE(DM), 
                CostHessian::Function=CostHessian(DM), H::AbstractMatrix=(Hnew=similar(MLE, length(MLE), length(MLE));  CostHessian(Hnew,MLE);  Hnew), FixedCostHessian::Bool=false,
                ProcessInds::Function=(inds; Kwargs...)->collect(GenerateProjectiveBoundaryPoints(DM, inds, MLE; CostHessian=(FixedCostHessian ? ((Hnew,p)->Hnew .= H) : CostHessian), H, Kwargs...)),
                PrePlot::Function=inds->RecipesBase.plot([MLE[inds]]; ms=3, marker=:hex, label="MLE$(inds)", seriestype=:scatter), 
                ProcessSol::Function=(sol, inds)->map(ViewElements(inds), sol), parallel::Bool=length(paridxs)>2, parallelinner::Bool=!parallel,
                plot::Bool=isloaded(:Plots), pnames::AbstractVector{<:StringOrSymb}=pnames(DM), PlotMethod::Function=RecipesBase.plot!, SkipTests::Bool=true, 
                IndMat::AbstractMatrix{<:AbstractVector{<:Int}}=[[x,y] for y in paridxs, x in paridxs], PlotKwargs=(;),
                comparison::Function=Base.isless, size=PlotSizer(prod(Base.size(IndMat))), kwargs...)
    @assert length(MLE) ≥ 2
    @assert allunique(IndMat) && ConsistentElDims(@view IndMat[:]) == 2 && all(1 .≤ getindex.(IndMat,1) .≤ length(MLE)) && all(1 .≤ getindex.(IndMat,2) .≤ length(MLE))
    parallel && parallelinner && @warn "Enabling both `parallel` and `parallelinner` creates nested process parallelism and is usually slower due to scheduling overhead!"

    !SkipTests && !IsStructurallyIdentifiable(DM) && @warn "Model does not appear to be structurally identifiable. Continuing anyway."
    n = length(paridxs)
    finalidxs = [IndMat[i,j] for i in 2:n for j in 1:(n-1) if comparison(j,i)]
    Sols = (parallel ? progress_pmap : progress_map)(inds->ProcessInds(inds; parallel=parallelinner, kwargs...), finalidxs)
    plot && PlotLowerTriangular(Sols, IndMat; pnames, comparison, size, PrePlot, ProcessSol, PlotMethod, PlotKwargs...)
    Sols, finalidxs
end

function GenericLowerTriangularWithDecorrelation(DM::AbstractDataModel, paridxs::AbstractVector{<:Int}=1:pdim(DM); MLE::AbstractVector=MLE(DM), 
                PrePlot::Function=inds->RecipesBase.plot([MLE[inds]]; ms=3, marker=:hex, label="MLE$(inds)", seriestype=:scatter), 
                ProcessSol::Function=(sol, inds)->map(ViewElements(inds), sol), 
                plot::Bool=isloaded(:Plots), pnames::AbstractVector{<:StringOrSymb}=pnames(DM),
                IndMat::AbstractMatrix{<:AbstractVector{<:Int}}=[[x,y] for y in paridxs, x in paridxs], PlotKwargs=(;),
                comparison::Function=Base.isless, size=PlotSizer(prod(Base.size(IndMat))), Diagonal::Bool=false, 
                Confnum::Real=2, dof::Int=DOF(DM), reducefactor::Real=0.9, kwargs...)
    Emb, invEmb, Jac!, M = DecorrelationTransformsWithJac(DM, MLE; Diagonal)
    dm = ModelEmbedding(DM, Emb, invEmb; Jac!, MLE);     WhitenedDirections = M \ Eye(Base.size(M,1))
    EmbeddedMLE = invEmb(MLE);    H = CostHessian(dm)(EmbeddedMLE)
    ProcessInds = (inds; Kwargs...)->begin
        NuisanceInds = setdiff(1:Base.size(M,1), inds)
        Directions = WhitenedDirections[:, inds]
        NuisanceBasis = WhitenedDirections[:, NuisanceInds]
        # The directional solver profiles in the supplied basis, so use the
        # embedded Hessian and the matching Schur complement for its seeds.
        B = hcat(Directions, NuisanceBasis)
        HB = B' * H * B
        Hprofile = SchurComplement(HB, collect(1:length(inds)), collect(length(inds)+1:Base.size(HB, 1)))
        E = eigen(Symmetric(Hprofile))
        ScaleMatrix = E.vectors * LinearAlgebra.Diagonal(inv.(sqrt.(E.values))) * E.vectors'
        ScalePoints = Pt->EmbeddedMLE + Directions * (reducefactor * sqrt(icdfThreshold(dof, Confnum)) * ScaleMatrix * Pt)
        collect(GenerateProjectiveBoundaryPoints(dm, Directions, EmbeddedMLE;
            NuisanceBasis, SeedNuisanceBasis=NuisanceBasis, H, ScaleMatrix, ScalePoints, Confnum, Kwargs..., parallel=false))
    end
    UntransformedSols, finalidxs = GenericLowerTriangular(dm, paridxs; ProcessInds, plot=false, IndMat, comparison, Confnum, dof, reducefactor, kwargs...)
    Sols = [map(Emb, sol) for sol in UntransformedSols]

    plot && PlotLowerTriangular(Sols, IndMat; pnames, comparison, size, PrePlot, ProcessSol, PlotKwargs...)
    Sols, finalidxs
end



"""
    FullGenericLowerTriangular(DM::AbstractDataModel, paridxs::AbstractVector{<:Int}=length(xdata(DM)) .+ (1:pdim(DM)); MLE::AbstractVector=TotalLeastSquaresV(DM), 
            CostFunction::Function=FullLiftedNegLogLikelihoodAfterEmbedding(DM), CostGradient::Function=GetGrad!(ADmode,CostFunction), CostHessian::Function=MergedMethods(GetHess(ADmode,CostFunction),GetHess!(ADmode,CostFunction)), 
            parallel::Bool=true, parallelinner::Bool=!parallel, plot::Bool=isloaded(:Plots), kwargs...)
Plots projections of confidence region onto planes spanned by all pairs of parameters in `paridxs` to show non-linearity of parameter interdependence.

`parallel=true` parallelizes over parameter pairs and is the recommended default. 
Set `parallelinner=true` only when outer parallelism is disabled since enabling both creates significant scheduling overhead.
"""
function FullGenericLowerTriangular(DM::AbstractDataModel, paridxs::AbstractVector{<:Int}=length(xdata(DM)) .+ (1:pdim(DM)); MLE::AbstractVector=TotalLeastSquaresV(DM), 
                ADmode::Val=Val(:ForwardDiff), pnames::AbstractVector{<:StringOrSymb}=_FullNames(DM), SkipTests::Bool=false,
                CostFunction::Function=FullLiftedNegLogLikelihoodAfterEmbedding(DM), CostGradient::Function=GetGrad!(ADmode,CostFunction), CostHessian::Function=MergedMethods(GetHess(ADmode,CostFunction),GetHess!(ADmode,CostFunction)), 
                H::AbstractMatrix=(Hnew=similar(MLE, length(MLE), length(MLE));  CostHessian(Hnew,MLE);  Hnew), loglikeMLE::Real=-CostFunction(MLE),
                ProcessInds::Function=(inds; Kwargs...)->collect(GenerateProjectiveBoundaryPoints(DM, inds, MLE; ADmode, CostFunction, CostGradient, CostHessian, H, loglikeMLE, Kwargs...)), kwargs...)
    GenericLowerTriangular(DM, paridxs; MLE, ProcessInds, pnames, SkipTests, CostHessian, H, kwargs...)
end