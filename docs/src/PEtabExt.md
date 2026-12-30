

### PEtab.jl

The [**PEtab.jl**](https://github.com/sebapersson/PEtab.jl) package allows for loading models defined in the [**PEtab**](https://petab.readthedocs.io/en/latest) standard for parameter estimation into Julia.
In addition to datasets of recorded measurements, the PEtab format allows for the specification of a mathematical model for describing said data (which are usually based on Ordinary Differential Equations and provided via [**SBML**](https://sbml.org/documents/specifications/) files), as well as the final parameter values resulting from the estimation process.
Most prominently, the [**PEtab**](https://petab.readthedocs.io/en/latest) standard has been used to publish modelling results in Systems Biology so far, see e.g. the [Benchmark Collection](https://github.com/Benchmarking-Initiative/Benchmark-Models-PEtab).

Currently, it is possible to convert a `PEtabODEProblem` from the [**PEtab.jl**](https://github.com/sebapersson/PEtab.jl) package into a `DataModel`, (or a `ConditionGrid` if it consists of more than one condition) via by applying the `DataModel` constructor. For instance, for the Boehm model with .yaml saved under `BoehmYamlPath`:
```julia
using InformationGeometry, PEtab, Optim, Plots
Boehm = PEtabODEProblem(PEtabModel(BoehmYamlPath); gradient_method=:ForwardEquations, hessian_method=:ForwardDiff)
DM = Refit(ConditionGrid(Boehm; FixedError=true); meth=IPNewton())
```
This will automatically extract a simplified representation of the dataset. 
If error models are used in the `PEtabODEProblem` to estimate the data uncertainties, they are currently dropped and the uncertainties are fixed to the values dictated by the error model at the best fit values of the error parameters. However, since the likelihood function and its gradient are directly accessed from the given `PEtabODEProblem`, this does not affect optimization (such as during profile likelihood computation or multistart optimization), where changes in the given error parameters are properly accounted for.

Therefore, this mainly affects plots of the datasets from the `DM`, if further changes to the values of the error parameters have been made after the import of the `PEtabODEProblem` to a `DataModel` or `ConditionGrid`, as these will currently not be visible in said plots of the dataset.

If the problem consists of several conditions, `ConditionNames(DM)` lists their names. Wherever a condition is specified by name, such as in `EmbeddingMap(DM, θ, C)`, `EmbeddingMatrix(DM, θ, C)`, `DM[C]` or `plot(DM; ConditionNames=[C])`, any of the following identifiers can be used, given either as a `Symbol` or `String`:

| PEtab version | accepted names |
|:--------------|:---------------|
| v1            | `simulationConditionId`, or `preequilibrationConditionId * simulationConditionId` |
| v2            | `experimentId`, the `conditionId` applied at the start of the experiment, or `experimentId_conditionId` |

An error is thrown if a name is ambiguous, for instance if the same `conditionId` occurs in several experiments. For problems with a single condition, the name of the `DataModel` (i.e. of the PEtab model) is accepted in addition.

Most other functionality of `InformationGeometry.jl` should be unaffected by this. In particular, it should be possible to compute `ParameterProfiles`, `MultistartFit`s and so on without issue.
```julia
plot(DM; Confnum=0)
R = MultistartFit(DM; N=5000)
P = ParameterProfiles(DM; N=50, meth=LBFGS(), Domain=nothing, ProfileDomain=InformationGeometry.Domain(DM))
```

!!! note
    With the default settings of [**PEtab.jl**](https://github.com/sebapersson/PEtab.jl), computing the gradient can fail with the error `First call to automatic differentiation for time gradient failed` for some models, including the Boehm model above. Whether this occurs can also depend on what was computed earlier in the same Julia session. It originates from differentiating through an ODE solver which itself uses `ForwardDiff.jl`, and can be avoided by constructing the `PEtabODEProblem` in one of the following ways:
    ```julia
    # Compute gradient via forward sensitivity equations
    PEtabODEProblem(PEtabModel(BoehmYamlPath); gradient_method=:ForwardEquations, hessian_method=:ForwardDiff)

    # Use finite differences inside the ODE solver
    using OrdinaryDiffEqRosenbrock, ADTypes
    PEtabODEProblem(PEtabModel(BoehmYamlPath); odesolver=ODESolver(Rodas5P(autodiff=AutoFiniteDiff())))
    ```
