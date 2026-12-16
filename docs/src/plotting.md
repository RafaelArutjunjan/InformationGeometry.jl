
### Plotting Fit Results

```@setup Plotting
using InformationGeometry, Plots;    gr()
```
Given a dataset type or `DataModel`, there are pre-defined recipes for the [**Plots.jl**](https://github.com/JuliaPlots/Plots.jl) package so that they can be visualized via:
```@example Plotting
DM = DataModel(DataSet(1:4, [4,5,6.5,9], [0.5,0.45,0.6,1]), (x,p)->(p[1]+p[2])*x + exp(p[1]-p[2]), [1.3, 0.2])
plot(DM, MLE(DM))
```
where the best fit corresponding to the MLE parameters `MLE(DM)` is drawn in by default. Alternatively, other parameter values may optionally be specified in the second argument.

By default, a linearized (i.e. *approximate*) confidence band is computed around the prediction via [Gaussian error propagation](https://en.wikipedia.org/wiki/Propagation_of_uncertainty) of the inverse Fisher information, which provides a *lower* bound on the parameter uncertainty by the [Cramér-Rao theorem](https://en.wikipedia.org/wiki/Cram%C3%A9r%E2%80%93Rao_bound#Multivariate_case).

Data error bars show one standard deviation by default. Use `ConfnumData` to multiply both the horizontal and vertical data error bars, independently of the model confidence bands:
```julia
plot(Data(DM); ConfnumData=2)       # 2σ data error bars
plot(DM; ConfnumData=1.96)          # approximately 95% marginal error bars for Gaussian data
plot(DM, :Individual; ConfnumData=3) # 3σ data error bars in separate panels
```
The default is `ConfnumData=1`. This only changes the displayed error bars, not the stored uncertainties, fit, or model confidence/validation bands.
A desired (vector of) confidence level(s) in units of ``\sigma`` can be specified via the `Confnum` keyword for more control over the bands, with `Confnum=0` disabling the bands.
```@example Plotting
plot(DM; Confnum=[1,2])
```
These linearized pointwise confidence bands only take into account the uncertainties in the fit parameters and therefore quantify pointwise at every input `x` (again, *approximately* for non-linearly parametrized models!) and quantify the interval in which the model prediction of the _true_ parameters is estimated to lie with the specified confidence, given the observed data.

However, depending on the uncertainty associated with the measurement process, future recorded data points can lie far outside the confidence bands.
In contrast, to assess the range in which future validation measurements are likely to land, one can draw bands where the data uncertainty is added on top of the prediction uncertainty due to the parameters. This can be achieved via the `Validation=true` keyword in the `plot` method, where the `Confnum` can be controlled as before:
```@example Plotting
plot(DM; Confnum=[1,2], Validation=true)
```
In the literature, these are often instead referred to as "prediction bands" instead of validation bands. However, this terminology is somewhat prone to confusion in my humble opinion which is why I personally prefer to avoid it.

The linearized confidence and validation bands are computed via the `VariancePropagation` and `ValidationPropagation` methods respectively.

!!! note
    Validation Propagation experimental and not reliable, for more exact results, compute actual `ValidationProfiles`.

For `DataModel`s or simply datasets which have multiple different components (i.e. `ydim > 1`), the `Symbol` `:Individual` may be appended as the last argument to split the components into separate plots:
```@example Plotting
DS122 = DataSet([1,2,3],[2,1,4,2,6.8,3.5],[0.5,0.5,0.45,0.45,0.55,0.6], (3,1,2))
DM122 = DataModel(DS122, (x,p)-> [p[1]*x, p[2]*x])
plot(DM122, MLE(DM122), :Individual; Confnum=1, Validation=false)
```
as compared with plotting both in one:
```@example Plotting
plot(DM122, MLE(DM122); Confnum=1, Validation=false)
```

### Makie

Loading Makie (or a backend such as CairoMakie) activates the Makie extension.
Use the qualified `Makie.plot` when Plots.jl is also loaded:

```julia
using InformationGeometry, CairoMakie
Makie.plot(Data(DM); ConfnumData=2)
Makie.plot(DM; Confnum=[1, 2], ConfnumData=1)
Makie.plot(DM, :Individual; Confnum=0)
Makie.plot(CG; ConditionNames=[:control, :treated], Confnum=1)
Makie.plot(profiles; Interpolate=true)
Makie.plot(profiles, :PlotParameterTrajectories; idxs=(1, 2))
Makie.plot(multistart; StepTol=1e-3)                 # waterfall
Makie.plot(multistart, :StepAnalysis; st=:boxplot)    # or :dotplot, :violin
Makie.plot(multistart, :StochasticProfiles)
Makie.plot(multistart, :SubspaceProjection; idxs=(1, 2))
```

The extension leaves Makie's global theme and block construction untouched when
loaded. Opt in to the InformationGeometry styling (theme, rounded legends, and
round tick caps) by calling `adapted_aog_theme`. Its outer figure padding is
configurable through the `figure_padding` keyword (a number or `(left, right,
bottom, top)`):

```julia
Makie.set_theme!(; InformationGeometry.adapted_aog_theme(; figure_padding=8)...)
```

Call this once at top level before creating figures.


### Residuals


```docs
PlotQuantiles
ResidualVsFitted
ResidualPlot
```

### Plotting Parameters


```docs
ParameterPlot
ParameterSavingCallback
TracePlot
```
