using InformationGeometry, Test, NonlinearSolveFirstOrder, Optim

DM = DataModel(DataSet([1,2,3,4], [4,5,6.5,9], [0.5,0.45,0.6,1]), (x,p)->exp(p[1])*x + BiLog(p[2]))
t0 = -1
mle = MLE(DM)
pred(θ) = (only ∘ Predictor(DM))(t0, θ)

## sense=+1 must yield the upper and sense=-1 the lower edge of the confidence band at t0
pup = pred(InformationGeometry.RefineInitialCondition(DM, mle, t0; sense=1))
plo = pred(InformationGeometry.RefineInitialCondition(DM, mle, t0; sense=-1))
@test pup > pred(mle) > plo

## Results are independent of the warm start guess for reasonable guesses
for g in (mle .+ 0.5, mle .- 0.5, mle .+ [0.1,-2.0], mle .+ [0.05,1.0])
    @test pred(InformationGeometry.RefineInitialCondition(DM, g, t0; sense=1)) ≈ pup rtol=1e-6
    @test pred(InformationGeometry.RefineInitialCondition(DM, g, t0; sense=-1)) ≈ plo rtol=1e-6
end

## Repeated calls with identical inputs are deterministic
@test InformationGeometry.RefineInitialCondition(DM, mle .+ 0.3, t0; sense=1) == InformationGeometry.RefineInitialCondition(DM, mle .+ 0.3, t0; sense=1)
@test InformationGeometry.RefineInitialCondition(DM, mle .- 0.3, t0; sense=-1) == InformationGeometry.RefineInitialCondition(DM, mle .- 0.3, t0; sense=-1)

## Higher confidence level (stronger nonlinearity of the boundary) still respects sense
pup5 = pred(InformationGeometry.RefineInitialCondition(DM, mle, t0, 5; sense=1))
plo5 = pred(InformationGeometry.RefineInitialCondition(DM, mle, t0, 5; sense=-1))
@test pup5 > pred(mle) > plo5
@test pred(InformationGeometry.RefineInitialCondition(DM, mle .+ 0.5, t0, 5; sense=1)) ≈ pup5 rtol=1e-6
@test pred(InformationGeometry.RefineInitialCondition(DM, mle .- 0.5, t0, 5; sense=-1)) ≈ plo5 rtol=1e-6

## Optim method honors sense=±1 as well
@test pred(InformationGeometry.RefineInitialCondition(DM, mle, t0; sense=1, meth=Optim.IPNewton())) ≈ pup rtol=1e-4
@test pred(InformationGeometry.RefineInitialCondition(DM, mle, t0; sense=-1, meth=Optim.IPNewton())) ≈ plo rtol=1e-4
@test pred(InformationGeometry.RefineInitialCondition(DM, mle .+ 0.5, t0; sense=1, meth=Optim.IPNewton())) ≈ pup rtol=1e-4
@test pred(InformationGeometry.RefineInitialCondition(DM, mle .- 0.5, t0; sense=-1, meth=Optim.IPNewton())) ≈ plo rtol=1e-4

## Validation helper flags solutions on the wrong branch
obj(θ) = pred(θ)
ll = loglikelihood(DM)
C = LogLikeMLE(DM) - 0.5*InformationGeometry.icdfThreshold(InformationGeometry.DOF(DM), 2)
Z(θ) = ll(θ) - C
@test InformationGeometry._IsAcceptableConstrainedSolution(obj, Z, mle; sense=1) == false
@test InformationGeometry._IsAcceptableConstrainedSolution(obj, Z, fill(Inf, length(mle)); sense=1) == false

## Confidence levels whose threshold cannot be represented are rejected with an informative error
@test_throws ArgumentError InformationGeometry.RefineInitialCondition(DM, mle, t0, 50; sense=1)
