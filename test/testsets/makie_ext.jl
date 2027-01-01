using Test, InformationGeometry, Makie, LinearAlgebra, RecursiveArrayTools, OrdinaryDiffEqTsit5, DataInterpolations
const IG = InformationGeometry

@testset "Makie vector field" begin
    @test IG.Plot2DVFMakie(x -> [x[2], -x[1]], HyperCube([-1., -1.], [1., 1.]); N=6) isa Figure
end

@testset "Makie LaTeX names" begin
    @test Base.get_extension(InformationGeometry, :InformationGeometryLaTeXStringsExt) !== nothing
    @test InformationGeometry.latexstringFromSymbol(:plain) == "plain"
    @test InformationGeometry.latexstringFromSymbol(:plain) isa String
    @test InformationGeometry.latexstringFromSymbol(Symbol("Hi \$f(x)\$")) isa Makie.LaTeXString
    latex_name = "Hi " * Makie.latexstring("f(x)")
    ds_latex = DataSet(1:5, -[1.0, 1.8, 3.1, 4.0, 5.2], 0.2;
                       name=latex_name, xnames=["t \$t\$"], ynames=["y \$f(t)\$"])
    dm_latex = DataModel(ds_latex, LinearModel; name=latex_name)
    fig = Makie.plot(dm_latex; Confnum=0)
    ax = only([x for x in fig.content if x isa Axis])
    @test ax.title[] isa Makie.LaTeXString
    @test String(ax.title[]) == "Hi \$f(x)\$"
    @test ax.xlabel[] isa Makie.LaTeXString
    @test ax.ylabel[] isa Makie.LaTeXString
    figd = Makie.plot(ds_latex)
    axd = only([x for x in figd.content if x isa Axis])
    @test axd.title[] isa Makie.LaTeXString
    @test axd.xlabel[] isa Makie.LaTeXString
    @test axd.ylabel[] isa Makie.LaTeXString

    multi_name = "Hi " * Makie.latexstring("f(x)") * " what's up " * Makie.latexstring("g(x)")
    ds_multi = DataSet(1:5, -[1.0, 1.8, 3.1, 4.0, 5.2], 0.2; name=multi_name)
    axm = only([x for x in Makie.plot(ds_multi).content if x isa Axis])
    @test axm.title[] isa Makie.LaTeXString
    @test String(axm.title[]) == "Hi \$f(x)\$ what's up \$g(x)\$"

    ds_plain = DataSet(1:4, [2., 4, 6, 8], fill(0.2, 4))
    dm_plain = DataModel(ds_plain, (x, p) -> p[1] * x, [2.]; SkipOptim=true, name=:plain)
    axp = only([x for x in Makie.plot(dm_plain; Confnum=0).content if x isa Axis])
    @test axp.title[] == "plain"
    @test axp.title[] isa String
end

const IG_AOG_THEME = InformationGeometry.adapted_aog_theme()
Makie.set_theme!(; IG_AOG_THEME...)

@testset "Makie round line caps" begin
    theme = IG_AOG_THEME
    @test theme.linecap == :round
    @test theme.LineSegments.linecap == :butt
    ds = DataSet(1:4, [2., 4, 6, 8], fill(0.2, 4))
    fig = Makie.plot(ds)
    ax = only([x for x in fig.content if x isa Axis])
    errors = only(filter(p -> p isa Makie.Errorbars, ax.scene.plots))
    @test Makie.to_value(errors.linecap) in (:round, 2)
    @test Makie.to_value(errors.plots[1].linecap) in (:round, 2)
    # Spines and grid lines stay butt-capped so axis corners line up.
    for p in (ax.xaxis.elements[:axisline], ax.yaxis.elements[:axisline],
              ax.elements[:xgridlines], ax.elements[:ygridlines],
              ax.elements[:xoppositeline], ax.elements[:yoppositeline])
        @test Makie.to_value(p.linecap) in (:butt, 0)
    end
    # Tick caps are round (including minor and mirrored ticks).
    for p in (ax.xaxis.elements[:ticklines], ax.yaxis.elements[:ticklines],
              ax.xaxis.elements[:minorticklines], ax.yaxis.elements[:minorticklines])
        @test Makie.to_value(p.linecap) in (:round, 2)
    end
    axmirror = Axis(Figure()[1, 1]; xticksmirrored=true, yticksmirrored=true,
                    xminorticksvisible=true, yminorticksvisible=true)
    non_tick = Set{Any}([axmirror.xaxis.elements[:axisline], axmirror.yaxis.elements[:axisline],
                         axmirror.elements[:xgridlines], axmirror.elements[:xminorgridlines],
                         axmirror.elements[:ygridlines], axmirror.elements[:yminorgridlines],
                         axmirror.elements[:xoppositeline], axmirror.elements[:yoppositeline]])
    ticklines = filter(p -> p isa Makie.LineSegments && !(p in non_tick), axmirror.blockscene.plots)
    @test length(ticklines) == 8
    @test all(p -> Makie.to_value(p.linecap) in (:round, 2), ticklines)
end

@testset "Makie datasets and fits" begin
    ds = DataSet(1:4, [2., 4, 6, 8], fill(0.2, 4))
    dm = DataModel(ds, (x, p) -> p[1] * x, [2.]; SkipOptim=true, name=:first)
    @test Makie.plot(ds) isa Figure
    @test Makie.plot(dm; Confnum=0) isa Figure
    @test Makie.plot(dm; Confnum=[1., 2.], Fisher=ones(1, 1)) isa Figure
    fig = Figure(); ax = Axis(fig[1, 1])
    @test Makie.plot!(ax, dm; Confnum=0) === ax
    @test length(ax.scene.plots) ≥ 3
    @test Makie.plot(ds, :Individual) isa Figure
    @test Makie.plot([ds, ds]) isa Figure
    @test Makie.plot(dm, :Individual; Confnum=1, Fisher=ones(1, 1)) isa Figure
    @test Makie.plot!(ax, ds) === ax
    @test Makie.plot(ds; color=:red, markersize=8) isa Figure
    figscale = Figure(); axscale = Axis(figscale[1, 1])
    Makie.plot!(axscale, dm; Confnum=0, ConfnumData=2)
    errors = only(filter(p -> p isa Makie.Errorbars, axscale.scene.plots))
    @test errors.args[][3] ≈ fill(0.4, 4)
    exact = DataSetExact(collect(1.:4.), fill(0.1, 4), [2., 4., 6., 8.], fill(0.2, 4))
    @test Makie.plot(GeneralizedDataSet(exact)) isa Figure
    gdm = DataModel(GeneralizedDataSet(exact), (x,p)->p[1]*x, [2.]; SkipOptim=true)
    @test Makie.plot(gdm; Confnum=0) isa Figure

    # More observables than data points uses one series per observation time.
    dswide = DataSet([1., 2.], [1., 2, 3, 2, 4, 6], fill(0.2, 6), (2, 1, 3))
    dmwide = DataModel(dswide, (x, p) -> p[1] .* x .* [1., 2, 3], [1.]; SkipOptim=true)
    @test Makie.plot(dmwide; Confnum=[1., 2.], Fisher=ones(1, 1)) isa Figure
    @test Makie.plot(dmwide, :Individual; Confnum=1, Fisher=ones(1, 1)) isa Figure
    dsmulti = DataSet([1., 2., 2., 3., 3., 4.], [2., 1., 4., 2., 6., 3.], fill(0.2, 6), (3, 2, 2))
    @test Makie.plot(dsmulti) isa Figure
    @test Makie.plot(dsmulti, :ManyPredictors; rectangular=false) isa Figure
    @test Makie.plot(dsmulti, :IgnoreX; collapse=true) isa Figure
    @test Makie.plot(dsmulti, :IgnoreX; collapse=false) isa Figure
end

@testset "Makie bands with infinite width" begin
    # Infinite widths must be drawn as gaps and not affect the limits of the axis
    BandLimits(w) = (ax = Axis(Figure()[1, 1]);  Base.get_extension(IG, :InformationGeometryMakieExt).SafeBand!(ax, 1:4, -w, w);  autolimits!(ax);  ax.finallimits[])
    @test BandLimits([Inf, 1, 2, 3]) == BandLimits([NaN, 1, 2, 3])
    @test BandLimits([1, Inf, 2, 3]) == BandLimits([1, 2, 2, 3])
end

@testset "Makie missing data and composite datasets" begin
    ds = DataSetUncertain(collect(1:4), [2., 1., NaN, 2., 6., 3., 8., 4.], (4,1,2),
                          (x,y,c)->[exp(-c[1]), exp(-c[1])], IG.DefaultErrorModelSplitter(1), [0.]; verbose=false)
    @test Makie.plot(ds) isa Figure
    dm = DataModel(ds, (x,p)->[p[1]*x, p[1]*x/2], [2., 0.]; SkipOptim=true)
    @test Makie.plot(dm; Confnum=0) isa Figure
    # uvd = UnknownVarianceDataSet(1:4, [2., NaN, 6., 8.],
    #     (x,y,c)->exp(-c[1]), (x,y,c)->exp(-c[1]), [0.], [0.])
    # @test Makie.plot(uvd) isa Figure
    a = DataSet([1., 2., 3.], [2., 4., 6.], fill(0.2, 3); ynames=["a"])
    b = DataSet([1., 3., 4.], [1., 3., 4.], fill(0.3, 3); ynames=["b"])
    cds = CompositeDataSet([a, b])
    @test Makie.plot(cds) isa Figure
    cmd = DataModel(cds, (x,p)->[p[1]*x, p[2]*x], [2., 1.]; SkipOptim=true)
    @test Makie.plot(cmd; Confnum=0) isa Figure
    @test Makie.plot(cmd, :Individual; Confnum=0) isa Figure
end

@testset "Makie condition grid" begin
    ds = DataSet(1:4, [2., 4, 6, 8], fill(0.2, 4))
    dm = DataModel(ds, (x, p) -> p[1] * x, [2.]; SkipOptim=true)
    trafos = IG.ParamTrafo([identity, p -> [2p[1]]], [:first, :second], [1.])
    dm2 = DataModel(ds, (x, p) -> p[1] * x, [2.]; SkipOptim=true, name=:second)
    cg = ConditionGrid([dm, dm2], trafos, nothing, [1.]; SkipOptim=true, SkipTests=true)
    fig = Makie.plot(cg; ConditionNames=[:second], Confnum=0)
    @test fig isa Figure
    @test length([x for x in fig.content if x isa Axis]) == 1
    ax = only([x for x in fig.content if x isa Axis])
    fit = only(filter(p -> p isa Makie.Lines, ax.scene.plots))
    @test last(fit.args[][2]) ≈ 8
    @test Makie.plot(cg; idxs=[2, 1], Confnum=1, Fisher=ones(1, 1)) isa Figure
    @test_throws ArgumentError Makie.plot(cg; ConditionNames=[:missing], Confnum=0)
end

@testset "Makie multistart and profiles" begin
    R = MultistartResults([[1.], [2.], [3.]], [[0.], [0.], [0.]],
                          [0., -2., -Inf], [-1., -3., -Inf], [3, 5, 1], [true, false, false]; verbose=false)
    @test Makie.plot(R) isa Figure
    @test Makie.plot(R, :Waterfall; BiLog=false, MaxInd=1) isa Figure
    @test Makie.plot(R, Val(:Waterfall); MaxValue=0) isa Figure
    @test Makie.plot(R, :StepAnalysis) isa Figure
    @test Makie.plot(R, :StepAnalysis; st=:boxplot) isa Figure
    @test Makie.plot(R, :StochasticProfiles) isa Figure
    sf = Makie.plot(R, :StochasticProfiles; BiLog=false, Nbins=1, OffsetResults=true)
    sa = only([a for a in sf.content if a isa Axis])
    @test only(sa.scene.plots).args[][2] ≈ [0.]
    R2 = MultistartResults([[1., 2.], [2., 3.]], [[0., 0.], [0., 0.]], [0., -2.], [-1., -3.]; verbose=false)
    @test Makie.plot(R2, :SubspaceProjection) isa Figure
    Rmeta = MultistartResults(FinalPoints=[[1.], [2.]], InitialPoints=[[0.], [0.]], FinalObjectives=[0., -1.],
                              InitialObjectives=[-2., -3.], Iterations=[1, 2], Converged=[true, true], pnames=[:a], Meta=:profiles)
    @test Makie.plot(Rmeta) isa Figure
    P = ParameterProfiles([[0. 2. 1.; 1. 0. 1.; 2. 2. 1.]]; dof=1)
    @test Makie.plot(P) isa Figure
    @test Makie.plot(P[1]) isa Figure
    @test Makie.plot(P[1]; Interpolate=true) isa Figure
    @test Makie.plot(P, [1.]) isa Figure
    P2 = ParameterProfiles([VectorOfArray([[0., 1., 2.], [2., 0., 2.], [1., 1., 1.]]),
                            VectorOfArray([[0., 1., 2.], [2., 0., 2.], [1., 1., 1.]])],
                           [[[0., 1.], [1., 1.], [2., 1.]], [[1., 0.], [1., 1.], [1., 2.]]],
                           ["a", "b"], [1., 1.], 2, true)
    @test Makie.plot(P2) isa Figure
    @test Makie.plot(P2[1], true; Confnum=1) isa Figure
    @test Makie.plot(P2, :PlotParameterTrajectories; BiLog=false) isa Figure
end


@testset "Makie solutions, geometry, and intervals" begin
    GetAxis(fig) = only(filter(x->x isa Union{Axis,Axis3}, fig.content))
    GetLines(fig) = [p.args[] for p in GetAxis(fig).scene.plots if p isa Makie.Lines]
    helix = solve(ODEProblem((u,p,t)->[-u[2], u[1], 1.], [1.,0.,0.], (0.,1.)), Tsit5())
    circle = solve(ODEProblem((u,p,t)->[-u[2], u[1]], [1.,0.], (0.,1.)), Tsit5())

    # ODE solutions, also for planar solutions and geodesics
    @test GetAxis(IG.VisualizeSolsMakie([helix, helix])) isa Axis3
    @test length(GetLines(IG.VisualizeSolsMakie([helix, helix]; idxs=(1,2)))) == 2
    PL = Plane([0.,0.,1.], [1.,0.,0.], [0.,1.,0.])
    @test GetAxis(IG.VisualizeSolsMakie([PL, PL], [circle, circle])) isa Axis3
    line = solve(ODEProblem((u,p,t)->[u[3], u[4], 0., 0.], [0.,0.,1.,2.], (0.,1.)), Tsit5())
    xs, ys = only(GetLines(IG.VisualizeGeosMakie(line)))
    @test ys ≈ 2xs
    ts, ys = only(GetLines(Makie.plot(EmbeddedODESolution(helix, x->2x); idxs=(0,3), N=20)))
    @test length(ts) == 20 && ys ≈ 2ts

    # Names of parameters
    dm = DataModel(DataSet(1:4, [3.,5.,7.,9.], 0.2ones(4)), ModelMap((x,p)->p[1]*x + p[2], (1,1,2); pnames=["a", "b"]), [2.,1.]; SkipOptim=true)
    ax = GetAxis(IG.VisualizeSolsMakie(dm, circle))
    @test (ax.xlabel[], ax.ylabel[]) == ("a", "b")

    CI = ConfidenceIntervals(HyperCube([0.5,1.], [1.5,2.]), 1., [1.,1.5], 1, nothing, true, ["PPL(1)", "PPL(2)"], :PredictionProfiles)
    @test GetLines(Makie.plot(CI)) == [([1,2], [0.5,1.]), ([1,2], [1.5,2.])]
    @test Makie.plot([[CI, CI], [CI]]) isa Figure
    @test only(GetLines(Makie.plot(HyperCube([0.,1.], [2.,3.])))) == ([0.,2.,2.,0.,0.], [1.,1.,3.,3.,1.])

    @test Makie.plot([[1.,2.,3.], [2.,3.,4.]]) isa Figure
    @test Makie.plot([QuadraticInterpolation([0.,1.,0.], [0.,1.,2.])]; plotdensity=50) isa Figure
    @test IG.TracePlotMakie([[1.,2.], [1.5,2.5], [2.,3.]]) isa Figure
end
