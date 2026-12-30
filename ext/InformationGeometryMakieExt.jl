module InformationGeometryMakieExt

    using InformationGeometry, Makie
    using Distributions, DataInterpolations, LinearAlgebra, PlotUtils, DerivableFunctionsBase

    import InformationGeometry: ParameterProfilesView, IsPopulated, PlotSizer, GetConverged, Profiles, Trajectories, DOF, ApplyTrafoNames, pnames
    import InformationGeometry: IsCost, Convergify, HasPriors, icdfThreshold, latexstringFromSymbol
    import InformationGeometry: AbstractODESolution, GetProfileTimes, CreateSymbolNames

    ### Taken from AlgebraOfGraphics.jl
    """
        adapted_aog_theme(; fonts=[Makie.to_font("Fira Sans-Medium"), Makie.to_font("Fira Sans-Light")], kwargs...)
    Use via `Makie.set_theme!(; InformationGeometry.adapted_aog_theme()...)`
    Calling this function opts in to redefining Makie's block styling with rounded legend corners and round line caps.
    """
    function InformationGeometry.adapted_aog_theme(; fonts = [Makie.to_font("Fira Sans-Medium"), Makie.to_font("Fira Sans-Regular"), Makie.to_font("Fira Sans-Light")],
                        boldfont = first(fonts), mediumfont = fonts[2], lightfont = last(fonts), legendbackgroundalpha = 0.4, legendfontsize = 12, # default size otherwise is 14
                        figure_padding = 6, px_per_unit = 5.0,
                        xgridvisible = true, ygridvisible = true, zgridvisible = false,
                        color = Makie.wong_colors(), colormap = Makie.Reverse(:deep), marker = :circle,
                        backgroundcolor = :white, textcolor = :black, 
                        ticklabelcolor = 0.85 * Makie.to_color(textcolor) + (1 - 0.85) * Makie.to_color(backgroundcolor), 
                        linecolor = 0.25 * Makie.to_color(textcolor) + (1 - 0.25) * Makie.to_color(backgroundcolor), 
                        markercolor = linecolor, patchcolor = linecolor,
                        framecolor = 0.333 * Makie.to_color(textcolor) + (1 - 0.333) * Makie.to_color(backgroundcolor),
                        gridcolor = 0.1 * Makie.to_color(textcolor) + (1 - 0.1) * Makie.to_color(backgroundcolor),
                        size = (600,450), # Makie default
                        )
        _install_block_overrides!()
        palette = (
            color, patchcolor=color,
            marker = [:circle, :utriangle, :cross, :rect, :diamond, :dtriangle, :pentagon, :xcross],
            linestyle = [:solid, :dash, :dot, :dashdot, :dashdotdot],
            side = [:left, :right],
        )
        # setting marker here is a temporary hack
        # it should either respect `marker = :circle` globally
        # or `:circle` and `Circle` should have the same size
        BoxPlot = (mediancolor = backgroundcolor, marker)
        Scatter = (marker = marker,)
        Violin = (mediancolor = backgroundcolor,)
        # Round caps would make axis frame corners protrude, tick caps are set to :round separately in round_tick_caps!()
        LineSegments = (linecap = :butt,)

        Axis = (
            xgridvisible, ygridvisible, xgridcolor = gridcolor, ygridcolor = gridcolor,
            # topspinevisible = true, rightspinevisible = true, 
            topspinecolor = framecolor,  rightspinecolor = framecolor, bottomspinecolor = framecolor, leftspinecolor = framecolor,
            xtickcolor = framecolor, ytickcolor = framecolor, xminortickcolor = framecolor, yminortickcolor = framecolor,
            xticklabelfont = lightfont, yticklabelfont = lightfont, xticklabelcolor = ticklabelcolor, yticklabelcolor = ticklabelcolor, 
            xlabelfont = mediumfont, ylabelfont = mediumfont, xlabelcolor = textcolor, ylabelcolor = textcolor,
            titlefont = boldfont, titlecolor = ticklabelcolor, backgroundcolor,
        )
        Axis3 = (
            protrusions = 55, # to include label on z axis, should be fixed in Makie
            xgridvisible, ygridvisible, zgridvisible,
            xspinecolor_1 = framecolor, yspinecolor_1 = framecolor, zspinecolor_1 = framecolor, 
            xspinecolor_2 = :transparent, yspinecolor_2 = :transparent, zspinecolor_2 = :transparent, 
            xspinecolor_3 = :transparent, yspinecolor_3 = :transparent, zspinecolor_3 = :transparent,
            xtickcolor = framecolor, ytickcolor = framecolor, ztickcolor = framecolor,
            xticklabelfont = lightfont, yticklabelfont = lightfont, zticklabelfont = lightfont, xticklabelcolor = ticklabelcolor, yticklabelcolor = ticklabelcolor, zticklabelcolor = ticklabelcolor, 
            xlabelfont = mediumfont, ylabelfont = mediumfont, zlabelfont = mediumfont, xlabelcolor = textcolor, ylabelcolor = textcolor, zlabelcolor = textcolor, 
            titlefont = boldfont, titlecolor = ticklabelcolor, backgroundcolor,
        )
        Legend = (
            framevisible = true, # also enables the background rectangle
            framewidth = 0,
            gridshalign = :left,
            padding = (3.0f0, 3.0f0, 3.0f0, 3.0f0),
            labelfont = lightfont, labelcolor = ticklabelcolor, labelsize = legendfontsize,
            titlefont = boldfont, titlecolor = ticklabelcolor, titlesize = legendfontsize,
            backgroundcolor = Makie.to_color((Makie.to_color(backgroundcolor), legendbackgroundalpha)), framecolor,
        )
        Colorbar = (
            flip_vertical_label = true,
            spinewidth = 0,
            ticklabelfont = lightfont, ticklabelcolor = ticklabelcolor,
            labelfont = mediumfont, labelcolor = ticklabelcolor,
        )
        return (;
            linecap=:round, joinstyle=:round, backgroundcolor, textcolor, size, figure_padding,
            CairoMakie = (; px_per_unit),
            fonts = (; regular = lightfont, bold = boldfont), 
            marker, colormap, linecolor, markercolor, patchcolor, palette, BoxPlot, Scatter, Violin, LineSegments, Axis, Axis3, Legend, Colorbar,
        )
    end

    function rounded_legend!(leg::Legend; radius = 3, segments = 12)
        # Hide the rectangular background Makie draws by default.
        leg.scene.plots[1].visible[] = false
        # Track the legend's layout rectangle and turn it into a rounded polygon.
        verts = Makie.lift(leg.blockscene, leg.layoutobservables.computedbbox, leg.margin) do bbox, margin
            la = Makie.round_to_IRect2D(bbox)
            rect = Makie.enlarge(la, -margin[1], -margin[2], -margin[3], -margin[4])
            Makie.roundedrectvertices(rect, radius, segments)
        end
        bg = Makie.poly!(leg.scene, verts; color = leg.backgroundcolor, strokecolor = leg.framecolor, strokewidth = leg.framewidth, inspectable = false)
        Makie.translate!(bg, 0, 0, -7) # same z-order as the original legend background
        return bg
    end
    function round_tick_caps!(ax::Axis)
        # Spines, grid lines, and opposite-spine lines must stay butt-capped so the frame corners meet cleanly, tick lines (including minor and mirrored ticks) can use round caps
        non_tick = Set{Any}()
        for key in (:xgridlines, :xminorgridlines, :ygridlines, :yminorgridlines, :xoppositeline, :yoppositeline)
            haskey(ax.elements, key) && push!(non_tick, ax.elements[key])
        end
        for axis in (ax.xaxis, ax.yaxis)
            haskey(axis.elements, :axisline) && push!(non_tick, axis.elements[:axisline])
            for key in (:ticklines, :minorticklines)
                haskey(axis.elements, key) && (axis.elements[key].linecap = :round)
            end
        end
        for plot in ax.blockscene.plots
            plot isa LineSegments || continue
            plot in non_tick && continue
            plot.linecap = :round
        end
        return ax
    end
    # Installing these methods at package load would monkey-patch Makie's global
    # block construction for everyone who loads Makie and InformationGeometry.
    # Define them only when the user explicitly opts in via adapted_aog_theme.
    const _block_overrides_installed = Ref(false)
    function _install_block_overrides!()
        _block_overrides_installed[] && return nothing
        @eval begin
            # Every Legend construction funnels through this method. Intercepting it here
            # makes rounded legend corners the default without replacing initialize_block!.
            function Makie._block(::Type{Legend}, fig_or_scene::Union{Figure, Scene}, args, kwdict::Dict, bbox; kwdict_complete = false, cornerradius = 3)
                leg = invoke(Makie._block,
                             Tuple{Type{<:Makie.Block}, Union{Figure, Scene}, Any, Dict, Any},
                             Legend, fig_or_scene, args, kwdict, bbox; kwdict_complete)
                rounded_legend!(leg; radius = cornerradius)
                return leg
            end

            function Makie._block(::Type{Axis}, fig_or_scene::Union{Figure,Scene}, args, kwdict::Dict, bbox; kwdict_complete = false)
                ax = invoke(Makie._block, Tuple{Type{<:Makie.Block}, Union{Figure, Scene}, Any, Dict, Any}, Axis, fig_or_scene, args, kwdict, bbox; kwdict_complete)
                round_tick_caps!(ax)
                return ax
            end
        end
        _block_overrides_installed[] = true
        return nothing
    end


    ### ParameterProfiles

    profile_column(T::AbstractMatrix, i) = view(T, :, i)
    profile_column(T, i) = T.u[i]

    function Makie.plot(P::ParameterProfiles; Trafo::Function=identity, ylims::Union{Nothing,Tuple}=nothing, Interpolate::Bool=false, Confnum=1:5, dof::Integer=DOF(P), MaxLevel::Union{Nothing,Real}=nothing, kwargs...)
        PopulatedInds = IsPopulated(P);     n_plots = sum(PopulatedInds)
        n_plots == 0 && error("No populated profiles to plot")
        if ylims === nothing
            tol = 0.05
            M = [maximum(view(profile_column(T, 2), GetConverged(T))) for T in Profiles(P) if !all(isnan, profile_column(T, 1)) && any(GetConverged(T)) && maximum(view(profile_column(T, 2), GetConverged(T))) > tol]
            maxy = length(M) > 0 ? InformationGeometry.median(M) : InformationGeometry.median([maximum(profile_column(T, 2)) for T in Profiles(P) if !all(isnan, profile_column(T, 1))])
            maxy = maxy < tol ? (maxy < 1e-8 ? tol : Inf) : maxy
            ylims = (Trafo(-tol), Trafo(maxy))
        end
        fig_size = PlotSizer(n_plots);  fig = Figure(size=fig_size)
        if P.Meta !== :ParameterProfiles
            fig[0, :] = Label(fig, latexstringFromSymbol(P.Meta), fontsize=18, font=:bold)
        end
        n_cols = min(n_plots, 3); n_rows = ceil(Int, n_plots / n_cols)
        j = 1
        for i in eachindex(Profiles(P))
            if PopulatedInds[i]
                row = (j - 1) ÷ n_cols + 1; col = (j - 1) % n_cols + 1
                ax = fig[row, col] = Axis(fig)
                Makie.plot!(ax, ParameterProfilesView(P, i), Val(false); Trafo=Trafo, ylims=ylims, Interpolate=Interpolate, Confnum=Confnum, dof=dof, MaxLevel=MaxLevel, kwargs...)
                j += 1
            end
        end;    fig
    end
    function Makie.plot!(ax::Axis, PV::ParameterProfilesView, V::Val{false}=Val(false); Trafo::Function=identity, ylims::Union{Nothing,Tuple}=nothing, Interpolate::Bool=false, Confnum=1:5, dof::Integer=DOF(PV), MaxLevel::Union{Nothing,Real}=nothing, kwargs...)
        i = PV.i
        ax.xlabel = latexstringFromSymbol(pnames(PV)[i])
        ax.ylabel = latexstringFromSymbol(ApplyTrafoNames(IsCost(PV) ? "W = 2[ℓ_mle - ℓ(θ)]" : "Conf. level [σ]", Trafo))
        
        if Interpolate
            Interp = QuadraticSpline;   Conv = GetConverged(Profiles(PV))
            !all(Conv) && @warn "Interpolating profile $i but $(sum(.!Conv))/$(length(Conv)) points not converged."
            F = InterpolatedProfiles(PV, Interp); xran = range(F.t[1], F.t[end]; length=300)
            lines!(ax, xran, map(Trafo∘F, xran); color=Makie.wong_colors()[1], linewidth=2, label="Interpolated Profile", linecap=:round, joinstyle=:round, kwargs...)
        else
            Conv = GetConverged(Profiles(PV)); y_vals = Convergify(profile_column(Profiles(PV), 2), Conv)
            lines!(ax, profile_column(Profiles(PV), 1), Trafo.(@view y_vals[:,1]); linewidth=2, color=Makie.wong_colors()[1], label="Profile Likelihood", linecap=:round, joinstyle=:round, kwargs...)
            !all(Conv) && lines!(ax, profile_column(Profiles(PV), 1), Trafo.(@view y_vals[:,2]); color=Makie.wong_colors()[2], linewidth=2, label=nothing, linecap=:round, joinstyle=:round, kwargs...)
        end
        if HasPriors(PV)
            if Interpolate
                Interp = QuadraticSpline;   Conv = GetConverged(Profiles(PV))
                !all(Conv) && @warn "Interpolating profile $i but $(sum(.!Conv))/$(length(Conv)) points not converged."
                F = Interp(profile_column(Profiles(PV), 3), profile_column(Profiles(PV), 1)); xran = range(F.t[1], F.t[end]; length=300)
                lines!(ax, xran, vec(map(Trafo∘F, xran)); color=Makie.wong_colors()[3], linewidth=2, linestyle=:dash, alpha=0.85, label="Prior contribution", linecap=:round, joinstyle=:round)
            else
                Conv = GetConverged(Profiles(PV)); y_vals = Convergify(profile_column(Profiles(PV), 3), Conv)
                lines!(ax, profile_column(Profiles(PV), 1), Trafo.(@view y_vals[:,1]); color=Makie.wong_colors()[3], linewidth=2, linestyle=:dash, alpha=0.85, label="Prior contribution", linecap=:round, joinstyle=:round)
                !all(Conv) && lines!(ax, profile_column(Profiles(PV), 1), Trafo.(@view y_vals[:,2]); color=Makie.wong_colors()[4], linewidth=2, linestyle=:dash, alpha=0.85, label="Prior contribution", linecap=:round, joinstyle=:round)
            end
        end
        scatter!(ax, [MLE(PV)[i]], [Trafo(0.0)]; marker=:hexagon, markersize=12, color=:red, strokewidth=0, label=nothing)
        levels = Confnum isa Real ? [Confnum] : collect(Confnum)
        if IsCost(PV) && !isempty(levels) && all(>(0), levels)
            MaxLevel === nothing && (MaxLevel = maximum(view(profile_column(Profiles(PV), 2), GetConverged(Profiles(PV))); init=-Inf))
            sorted_conf = sort(levels; rev=true)
            for (j, (Conf, Thresh)) in enumerate(zip(sorted_conf, convert.(eltype(MLE(PV)), icdfThreshold.(dof, sorted_conf))))
                Thresh < MaxLevel && hlines!(ax, [Trafo(Thresh)]; linewidth=1.5, linestyle=:dash, color=PlotUtils.palette(:viridis, length(sorted_conf); rev=true)[j], linecap=:round, label="$(Conf)σ level, dof=$dof")
            end
        end
        ylims !== nothing && ylims!(ax, ylims)
        return ax
    end
    function Makie.plot(PV::ParameterProfilesView, V::Val=Val(false); kwargs...)
        fig = Figure(); ax = Axis(fig[1, 1])
        Makie.plot!(ax, PV, V; kwargs...)
        return fig
    end

    function Makie.plot(PV::ParameterProfilesView, ::Val{true};
                        TrafoPath::Function=identity, Interpolate::Bool=false, kwargs...)
        path = Trajectories(PV)
        (isnothing(path) || isempty(path)) && throw(ArgumentError("Profile does not contain trajectories."))
        fig = Figure()
        ax = Axis(fig[1, 1])
        Makie.plot!(ax, PV, Val(false); Interpolate, kwargs...)
        pathax = Axis(fig[2, 1]; xlabel=latexstringFromSymbol(pnames(PV)[PV.i]), ylabel="Parameter value")
        x = profile_column(Profiles(PV), 1)
        for i in eachindex(first(path))
            lines!(pathax, x, TrafoPath.(getindex.(path, i)); label=latexstringFromSymbol(pnames(PV)[i]))
        end
        axislegend(pathax)
        fig
    end
    Makie.plot(PV::ParameterProfilesView, trajectories::Bool; kwargs...) = Makie.plot(PV, Val(trajectories); kwargs...)

    Makie.plot(P::ParameterProfiles, mode::Symbol; kwargs...) = Makie.plot(P, Val(mode); kwargs...)
    Makie.plot(P::ParameterProfiles, ::Val{false}; kwargs...) = Makie.plot(P; kwargs...)
    function Makie.plot(P::ParameterProfiles, trueparams::AbstractVector; kwargs...)
        length(trueparams) == length(Profiles(P)) || throw(DimensionMismatch("Expected one true value per profile"))
        fig = Makie.plot(P; kwargs...)
        axes = [a for a in fig.content if a isa Axis]
        for (ax, i) in zip(axes, findall(IsPopulated(P)))
            vlines!(ax, [trueparams[i]]; linestyle=:dash, label="True value")
        end
        fig
    end

    function Makie.plot(P::ParameterProfiles, ::Val{:PlotParameterTrajectories};
                        idxs=nothing, BiLog::Bool=true,
                        TrafoPath::Function=(BiLog ? InformationGeometry.BiLog : identity), kwargs...)
        InformationGeometry.HasTrajectories(P) || throw(ArgumentError("Profiles do not contain trajectories."))
        paths = Trajectories(P)
        firstpath = findfirst(x -> !isnothing(x) && !isempty(x), paths)
        isnothing(firstpath) && throw(ArgumentError("Profiles do not contain trajectories."))
        n = length(first(paths[firstpath]))
        inds = isnothing(idxs) ? collect(1:min(n, 3)) : collect(idxs)
        2 ≤ length(inds) ≤ 3 && allunique(inds) && all(i -> 1 ≤ i ≤ n, inds) ||
            throw(ArgumentError("Select two or three distinct trajectory coordinates."))
        names = pnames(P)
        labels = [latexstringFromSymbol(ApplyTrafoNames(names[i], TrafoPath)) for i in inds]
        fig = Figure()
        ax = length(inds) == 2 ? Axis(fig[1, 1]; xlabel=labels[1], ylabel=labels[2]) :
            Axis3(fig[1, 1]; xlabel=labels[1], ylabel=labels[2], zlabel=labels[3])
        for (i, path) in enumerate(paths)
            (isnothing(path) || isempty(path)) && continue
            coords = [TrafoPath.(getindex.(path, k)) for k in inds]
            lines!(ax, coords...; label="Comp $i", kwargs...)
        end
        if length(MLE(P)) ≥ maximum(inds)
            scatter!(ax, ([TrafoPath(MLE(P)[k])] for k in inds)...; color=:red, marker=:hexagon)
        end
        fig
    end




    #### Datasets and DataModels
    import InformationGeometry: xdata, name, ynames, Npoints, DOF, ysigma, Windup, Unpack, DomainSamples, xdata, ResidualStandardError, xnames
    import InformationGeometry: AbstractUnknownUncertaintyDataSet, HasXerror
    import InformationGeometry: SubDataSetComponent, predictedY, NotPosDef, WoundY

    # Uncertainty accessors may return flat vectors, vectors of blocks, or a
    # covariance matrix. Reinsert missing observations before splitting series.
    function plot_sigmas(sig, mask=nothing)
        vals = sig isa AbstractMatrix ? sqrt.(diag(sig)) : collect(sig)
        vals = any(v -> v isa AbstractArray, vals) ? reduce(vcat, vals) : vals
        if !isnothing(mask)
            if length(vals) != length(mask)
                full = fill(NaN, length(mask))
                full[mask] .= vals
                return full
            end
            vals = float.(vals)
            vals[.!mask] .= NaN
        end
        vals
    end
    ymask(DS::Union{DataSetUncertain,UnknownVarianceDataSet}) = DS.datakeep
    ymask(DS::AbstractDataSet) = nothing
    xmask(DS::AbstractDataSet) = nothing
    datamatrix(x::AbstractMatrix) = x
    datamatrix(x::AbstractVector) = Unpack(x)

    GetTextColor(ax::Axis) = (theme = ax.blockscene.theme;      haskey(theme, :textcolor) ? Makie.to_value(theme[:textcolor]) : ax.xlabelcolor[])
    GetBackgroundColor(ax::Axis) = (theme = ax.blockscene.theme;    haskey(theme, :backgroundcolor) ? Makie.to_value(theme[:backgroundcolor]) : ax.backgroundcolor[])

    # Scene inherits the theme's `textcolor` (which Axis also uses as the default label color)
    function fit_color(c, ax::Axis, text_fraction::Real=0.2; MixCol=GetTextColor(ax))
        (1 - text_fraction) * Makie.to_color(c) + text_fraction * Makie.to_color(MixCol)
    end
    band_color(c, ax::Axis, text_fraction::Real=0.5; Confnum=1, MixCol=GetBackgroundColor(ax)) = (c, 0.25) # fit_color(c, ax, 1-text_fraction^(0.35*Confnum); MixCol)

    # Makie draws NaN as a gap, but Inf as a vertex which distorts the band and is ignored in the axis limits
    FiniteOrNaN(x::Real) = isfinite(x) ? x : oftype(float(x), NaN)
    SafeBand!(ax::Axis, X::AbstractVector, lower::AbstractVector, upper::AbstractVector; kwargs...) = Makie.band!(ax, X, FiniteOrNaN.(lower), FiniteOrNaN.(upper); kwargs...)

    """
        Makie.plot(DM::AbstractDataModel, mle, xpositions; Confnum=1.0, ConfnumData=1, PlotVariance=false, dof=DOF(DM), Validation=false)
    Inner method: builds a Makie Figure and Axis, plots the data (with errors
    if present), the model fit, and optional variance bands.
    """
    function Makie.plot(DM::InformationGeometry.AbstractNonConditionGrid, mle::AbstractVector{<:Number} = MLE(DM), xpositions::AbstractVector{<:Number} = xdata(DM); Padding::Real = 0.05, kwargs...)

        (xdim(DM) != 1 && Npoints(DM) > 1) && error("Not programmed for plotting xdim != 1 yet.")

        xlabel = latexstringFromSymbol(ydim(DM) > Npoints(DM) ? "Positions" : xnames(DM)[1])
        ylabel = latexstringFromSymbol(ydim(DM) == 1 ? ynames(DM)[1] : "Observations")
        ttl    = latexstringFromSymbol(name(DM))

        fig = Makie.Figure()
        limits = ydim(DM) > Npoints(DM) ? (nothing, nothing) : (HyperCube(extrema(xdata(DM)); Padding)[1], nothing)
        ax  = Makie.Axis(fig[1, 1]; xlabel = xlabel, ylabel = ylabel, title = ttl, limits=limits)
        Makie.plot!(ax, DM, mle, xpositions; kwargs...)
        Makie.axislegend(ax; position=:rb)
        fig
    end

    function Makie.plot!(ax::Axis, DM::InformationGeometry.AbstractNonConditionGrid, mle::AbstractVector{<:Number}=MLE(DM), xpositions::AbstractVector{<:Number}=xdata(DM); Confnum=1.0, ConfnumData::Real=1, PlotVariance::Bool=false,
                         dof::Real=DOF(DM), Validation::Bool=false, Fisher=nothing, Inverter=pinv, verbose::Bool=false, xpred::AbstractVector=(ydim(DM) ≤ Npoints(DM)) ? DomainSamples(extrema(xdata(DM)); N=401) : xpositions,
                         color=nothing, palette_colors=Makie.wong_colors(), kwargs...)
        (xdim(DM) != 1 && Npoints(DM) > 1) && throw(ArgumentError("Plotting a model requires one predictor."))

        colors = isnothing(color) ? palette_colors : [color]

        # Pass unscaled uncertainties at the supplied parameters; the dataset
        # method applies ConfnumData exactly once, independently of the bands.
        if Data(DM) isa GeneralizedDataSet
            Makie.plot!(ax, Data(DM), xpositions; ConfnumData, color=colors[1], kwargs...)
        else
            Makie.plot!(ax, Data(DM), Val(:Default), xpositions; ConfnumData,
                        xsig=Data(DM) isa DataSetUncertain ? xsigma(Data(DM)) : xsigma(DM, mle),
                        ysig=ysigma(DM, mle), palette_colors, color, kwargs...)
        end

        X = xpred
        Y = InformationGeometry.predictedY(DM, mle, X)

        # Prepare line labels + colors
        RSEs = InformationGeometry.HasMissingValues(Data(DM)) ? nothing : ResidualStandardError(DM, mle; verbose)
        RSEs = isnothing(RSEs) ? nothing : (RSEs isa Number ? [Float64(RSEs)] : Float64.(RSEs))

        # ------------------------------------------------------------------
        # Plot the fit lines
        # ------------------------------------------------------------------
        if ydim(DM) == 1
            lbl = "Fit" * (isnothing(RSEs) ? "" : " with RSE≈$(round(RSEs[1]; sigdigits=3))")
            Makie.lines!(ax, X, Y; color = fit_color(colors[1], ax), linewidth = 2, linestyle = :solid, label = latexstringFromSymbol(lbl))
        elseif ydim(DM) ≤ Npoints(DM)
            # One series per y-component
            for i in 1:ydim(DM)
                lbl = ynames(DM)[i] * " Fit" *
                    (isnothing(RSEs) ? "" : " with RSE≈$(round(RSEs[i]; sigdigits=3))")
                Makie.lines!(ax, X, view(Y, :, i);
                    color     = fit_color(colors[mod1(i, length(colors))], ax),
                    linewidth = 2,
                    linestyle = :solid,
                    label     = latexstringFromSymbol(lbl))
            end
        else
            # One series per x-component
            positions = length(xpositions) == ydim(DM) ? xpositions : (1:ydim(DM))
            for (i, xval) in enumerate(xdata(DM))
                lbl = "Fit for $(xnames(DM)[1])=$(round(xval; sigdigits=3))"
                Makie.lines!(ax, positions, view(Y, :, i);
                    color     = fit_color(colors[mod1(i, length(colors))], ax),
                    linewidth = 2,
                    linestyle = :solid,
                    label     = latexstringFromSymbol(lbl))
            end
        end

        levels = Confnum isa Real ? [Confnum] : collect(Confnum)
        if any(>(0), levels)
            F = isnothing(Fisher) ? FisherMetric(DM, mle) : Fisher
            if PlotVariance || !NotPosDef(F)
                for Conf in filter(>(0), levels)
                    if ydim(DM) == 1
                        SqrtVar = VariancePropagation(
                            DM, mle,
                            icdfThreshold(dof,Conf) * Inverter(F);
                            Validation = Validation,
                            Confnum    = Conf,
                            dof        = dof
                        )(Windup(X, xdim(DM)))

                        band_plot = SafeBand!(ax, X, Y .- SqrtVar, Y .+ SqrtVar;
                            color = band_color(colors[1], ax; Confnum=Conf),
                            label = "Linearized $(Conf)σ $((Validation ? "Validation" : "Conf.")) Band")
                        Makie.translate!(band_plot, 0, 0, -1 -Conf*0.05)
                    else
                        SqrtVar = VariancePropagation(
                            DM, mle,
                            icdfThreshold(dof,Conf) * Inverter(F);
                            Validation = Validation,
                            Confnum    = Conf,
                            dof        = dof
                        )(Windup(X, xdim(DM))) .|> x -> Diagonal(x).diag

                        transposed = ydim(DM) > Npoints(DM)
                        positions = length(xpositions) == ydim(DM) ? xpositions : (1:ydim(DM))
                        for i in 1:(transposed ? length(X) : ydim(DM))
                            clr = colors[mod1(i, length(colors))]
                            center = view(Y, :, i)
                            spread = transposed ? SqrtVar[i] : getindex.(SqrtVar, i)
                            band_plot = SafeBand!(ax, transposed ? positions : X,
                                center .- spread, center .+ spread;
                                color = band_color(clr, ax; Confnum=Conf),
                                label = "Linearized $(Conf)σ $((Validation ? "Validation" : "Conf.")) Band")
                            Makie.translate!(band_plot, 0, 0, -1 -Conf*0.05)
                        end
                    end
                end
            end
        end;    ax
    end

    """
        Makie.plot(DS::AbstractDataSet, positions=xdata(DS))
    Outer wrapper: chooses a Val depending on xdim(DS).
    """
    function Makie.plot(DS::AbstractDataSet, positions::AbstractVector{<:Number}=xdata(DS); kwargs...)
        if xdim(DS) == 1
            return Makie.plot(DS, Val(:Default), positions; kwargs...)
        elseif xdim(DS) ≤ 10
            return Makie.plot(DS, Val(:ManyPredictors), positions; kwargs...)
        else
            return Makie.plot(DS, Val(:IgnoreX), positions; kwargs...)
        end
    end

    function Makie.plot(DS::GeneralizedDataSet, positions::AbstractVector{<:Number}=xdata(DS);
                        ConfnumData::Real=1, color=:blue, N::Int=200, kwargs...)
        xdim(DS) + ydim(DS) == 2 || throw(ArgumentError("Uncertainty ellipses require two data dimensions."))
        N ≥ 3 || throw(ArgumentError("At least three ellipse points are required."))
        names = vcat(xnames(DS), ynames(DS))
        fig = Figure()
        ax = Axis(fig[1, 1]; xlabel=latexstringFromSymbol(names[1]), ylabel=latexstringFromSymbol(names[2]), title=latexstringFromSymbol(name(DS)))
        Makie.plot!(ax, DS, positions; ConfnumData, color, N, kwargs...)
        fig
    end
    function Makie.plot!(ax::Axis, DS::GeneralizedDataSet, positions::AbstractVector{<:Number}=xdata(DS);
                         ConfnumData::Real=1, color=:blue, N::Int=200, kwargs...)
        xdim(DS) + ydim(DS) == 2 || throw(ArgumentError("Uncertainty ellipses require two data dimensions."))
        θ = range(0, 2π; length=N)
        unitcircle = [cos.(θ)'; sin.(θ)']
        dist = InformationGeometry.dist(DS)
        for (center, covariance) in InformationGeometry.ToEllipsoidTuples(InformationGeometry.GetMean(dist), InformationGeometry.Sigma(dist), InformationGeometry.dims(DS))
            points = center .+ ConfnumData .* (cholesky(Symmetric(Matrix(covariance))).L * unitcircle)
            poly!(ax, Makie.Point2f.(view(points, 1, :), view(points, 2, :)); color=(color, 0.3), kwargs...)
            scatter!(ax, [center[1]], [center[2]]; color, label="Data")
        end
        ax
    end

    Makie.plot!(ax::Axis, DS::AbstractDataSet, positions::AbstractVector{<:Number}=xdata(DS); kwargs...) =
        Makie.plot!(ax, DS, Val(:Default), positions; kwargs...)

    function Makie.plot(objects::AbstractVector{<:Union{AbstractDataSet,InformationGeometry.AbstractNonConditionGrid}}; kwargs...)
        isempty(objects) && throw(ArgumentError("Select at least one dataset or model."))
        fig = Figure(size=PlotSizer(length(objects)))
        nc = min(length(objects), 3)
        for (i, object) in enumerate(objects)
            xdim(object) == 1 || throw(ArgumentError("Multiple-object plots require one predictor per object."))
            ax = Axis(fig[cld(i, nc), mod1(i, nc)]; title=latexstringFromSymbol(name(object)), xlabel=latexstringFromSymbol(xnames(object)[1]),
                      ylabel=latexstringFromSymbol(ydim(object) == 1 ? ynames(object)[1] : "Observations"))
            Makie.plot!(ax, object; kwargs...)
        end
        fig
    end

    """
        Makie.plot(DS::AbstractDataSet, ::Val{:Default}, xpositions=xdata(DS))
    Plots 1D predictors vs data with error bars (if present).
    """
    function Makie.plot(DS::AbstractDataSet, V::Val{:Default}, xpositions::AbstractVector{<:Number}=xdata(DS); Padding::Real=0.05, kwargs...)
        @assert xdim(DS) == 1 "Use Val(:ManyPredictors) or Val(:IgnoreX) for xdim != 1"

        # Axis labels / title
        xlabel = latexstringFromSymbol(ydim(DS) > Npoints(DS) ? "Positions" : xnames(DS)[1])
        ylabel = latexstringFromSymbol(ydim(DS) == 1 ? ynames(DS)[1] : "Observations")
        ttl    = latexstringFromSymbol(name(DS))

        fig = Makie.Figure()
        limits = ydim(DS) > Npoints(DS) ? (nothing, nothing) : (HyperCube(extrema(xdata(DS)); Padding)[1], nothing)
        ax  = Makie.Axis(fig[1,1]; xlabel = xlabel, ylabel = ylabel, title = ttl, limits=limits)
        Makie.plot!(ax, DS, V, xpositions; kwargs...)
        Makie.axislegend(ax; position=:rb)
        fig
    end
    function Makie.plot!(ax, DS::AbstractDataSet, ::Val{:Default}, xpositions::AbstractVector{<:Number}=xdata(DS); ConfnumData::Real=1, xsig=xsigma(DS), ysig=ysigma(DS), palette_colors = Makie.wong_colors(), color=nothing, label=nothing, kwargs...)
        @assert xdim(DS) == 1 "Use Val(:ManyPredictors) or Val(:IgnoreX) for xdim != 1"
        colors = isnothing(color) ? palette_colors : [color]

        # compute sigmas
        Σ_y  = ConfnumData .* plot_sigmas(ysig, ymask(DS))
        Σ_x  = HasXerror(DS) ? ConfnumData .* plot_sigmas(xsig, xmask(DS)) : nothing
        Xdata, Ydata = InformationGeometry.ReconstructDataMatrices(DS)
        Xdata, Ydata = datamatrix(Xdata), datamatrix(Ydata)
        InformationGeometry.HasMissingValues(DS) && (xpositions = vec(Xdata))

        if ydim(DS) == 1
            # single series
            yvals = vec(Ydata)
            Makie.scatter!(ax, xpositions, yvals; label = latexstringFromSymbol(isnothing(label) ? "Data" : label), color=colors[1], kwargs...)
            Makie.errorbars!(ax, xpositions, yvals, Σ_y; color=colors[1])
            # errors
            !isnothing(Σ_x) && Makie.errorbars!(ax, xpositions, yvals, Σ_x; direction=:x, color=colors[1])
        elseif ydim(DS) ≤ Npoints(DS)
            # one series per y-component
            yvals = Ydata
            yerrs = Unpack(Windup(Σ_y, ydim(DS)))
            for i in 1:ydim(DS)
                Makie.scatter!(ax, xpositions, yvals[:, i];
                        color = colors[mod1(i, length(colors))],
                        label = latexstringFromSymbol(isnothing(label) ? "Data: $(ynames(DS)[i])" : label), kwargs...)
                Makie.errorbars!(ax, xpositions, yvals[:, i], yerrs[:, i]; color = colors[mod1(i, length(colors))])
                !isnothing(Σ_x) && Makie.errorbars!(ax, xpositions, yvals[:, i], Σ_x; direction=:x, color = colors[mod1(i, length(colors))])
            end
        else
            # one series per x-component (transposed)
            yvals = Ydata
            yerrs = Unpack(Windup(Σ_y, ydim(DS)))
            positions = length(xpositions) == ydim(DS) ? xpositions : (1:ydim(DS))
            for i in 1:length(xdata(DS))
                lbl = "Data for $(xnames(DS)[1])=$(round(xdata(DS)[i]; sigdigits=3))"
                Makie.scatter!(ax, positions, yvals[i, :];
                        color = colors[mod1(i, length(colors))],
                        label = latexstringFromSymbol(isnothing(label) ? lbl : label), kwargs...)
                # no robust way to incorporate xpositions if different from xdata
                Makie.errorbars!(ax, positions, yvals[i, :], yerrs[i, :]; color = colors[mod1(i, length(colors))])
            end
        end

        return ax
    end

    # Composite datasets can have different observation positions per component.
    # Keep each component's coordinates and split optional model-level errors.
    function Makie.plot!(ax, DS::CompositeDataSet, V::Val{:Default}, xpositions::AbstractVector{<:Number}=xdata(DS); ConfnumData::Real=1, xsig=nothing, ysig=nothing, palette_colors=Makie.wong_colors(), kwargs...)
        xpositions != xdata(DS) && @warn "Ignoring given xpositions for a CompositeDataSet; components have their own coordinates."
        xoffset = yoffset = 0
        for (i, component) in enumerate(Data(DS))
            nx, ny = length(xdata(component)), length(ydata(component))
            component_xsig = isnothing(xsig) ? xsigma(component) : (xsig isa AbstractVector ? xsig[xoffset+1:xoffset+nx] : xsig[xoffset+1:xoffset+nx, xoffset+1:xoffset+nx])
            component_ysig = isnothing(ysig) ? ysigma(component) : (ysig isa AbstractVector ? ysig[yoffset+1:yoffset+ny] : ysig[yoffset+1:yoffset+ny, yoffset+1:yoffset+ny])
            Makie.plot!(ax, component, V; ConfnumData, xsig=component_xsig, ysig=component_ysig,
                        palette_colors=[palette_colors[mod1(i, length(palette_colors))]], kwargs...)
            xoffset += nx
            yoffset += ny
        end
        return ax
    end

    Makie.plot(DS::AbstractDataSet, mode::Symbol, args...; kwargs...) = Makie.plot(DS, Val(mode), args...; kwargs...)
    function Makie.plot(DS::AbstractDataSet, ::Val{:Individual}, xpositions::AbstractVector{<:Number}=xdata(DS); kwargs...)
        fig = Figure(size=PlotSizer(ydim(DS)))
        for i in 1:ydim(DS)
            component = SubDataSetComponent(DS, i)
            ax = Axis(fig[cld(i, min(ydim(DS), 3)), mod1(i, min(ydim(DS), 3))];
                      xlabel=latexstringFromSymbol(xnames(component)[1]), ylabel=latexstringFromSymbol(ynames(component)[1]))
            positions = DS isa CompositeDataSet ? xdata(component) : xpositions
            Makie.plot!(ax, component, Val(:Default), positions; kwargs...)
        end
        fig
    end

    Makie.plot(DM::InformationGeometry.AbstractNonConditionGrid, mode::Symbol, args...; kwargs...) = Makie.plot(DM, Val(mode), args...; kwargs...)
    Makie.plot(DM::InformationGeometry.AbstractNonConditionGrid, mle::AbstractVector{<:Number}, mode::Symbol; kwargs...) = Makie.plot(DM, Val(mode), mle; kwargs...)
    function Makie.plot(DM::InformationGeometry.AbstractNonConditionGrid, ::Val{:Individual},
                        mle::AbstractVector{<:Number}=MLE(DM), xpositions::AbstractVector{<:Number}=xdata(DM);
                        Confnum=1, ConfnumData::Real=1, PlotVariance::Bool=false, dof::Real=DOF(DM),
                        Validation::Bool=false, Fisher=nothing, Inverter=pinv, verbose::Bool=false,
                        xpred::AbstractVector=(ydim(DM) ≤ Npoints(DM)) ? DomainSamples(extrema(xdata(DM)); N=401) : xpositions,
                        color=nothing, palette_colors=Makie.wong_colors(), kwargs...)
        xdim(DM) == 1 || throw(ArgumentError("Individual model plots require one predictor."))
        colors = isnothing(color) ? palette_colors : [color]
        ds = Data(DM)
        levels = Confnum isa Real ? [Confnum] : collect(Confnum)
        F = isnothing(Fisher) && any(>(0), levels) ? FisherMetric(DM, mle) : Fisher
        X = xpred
        raw = InformationGeometry.EmbeddingMap(Val(true), Predictor(DM), InformationGeometry.GetOnlyModelParams(DM)(mle), X)
        Y = reshape(raw, ydim(DM), :)'
        bands = if !isnothing(F) && (PlotVariance || !NotPosDef(F))
            [(level, VariancePropagation(DM, mle, icdfThreshold(dof, level) * Inverter(F);
                                         Validation, Confnum=level, dof)(Windup(X, 1))) for level in levels if level > 0]
        else
            []
        end
        fig = Figure(size=PlotSizer(ydim(DM)))
        nc = min(ydim(DM), 3)
        ys = plot_sigmas(ysigma(DM, mle), ymask(ds))
        for i in 1:ydim(DM)
            component = SubDataSetComponent(ds, i)
            ax = Axis(fig[cld(i, nc), mod1(i, nc)]; xlabel=latexstringFromSymbol(xnames(DM)[1]), ylabel=latexstringFromSymbol(ynames(DM)[i]))
            positions = ds isa CompositeDataSet ? xdata(component) : xpositions
            err = ds isa CompositeDataSet ? ys[sum(length(ydata(SubDataSetComponent(ds, j))) for j in 1:i-1; init=0) .+ (1:length(ydata(component)))] : ys[i:ydim(DM):end]
            Makie.plot!(ax, component, Val(:Default), positions; ConfnumData, ysig=err, color=colors[1], kwargs...)
            Makie.lines!(ax, X, view(Y, :, i); color=fit_color(colors[1], ax), linewidth=2, label="Fit")
            for (level, spread) in bands
                s = ydim(DM) == 1 ? spread : [diag(v)[i] for v in spread]
                band_plot = SafeBand!(ax, X, view(Y, :, i) .- s, view(Y, :, i) .+ s;
                      color=band_color(colors[1], ax; Confnum=level), label="Linearized $(level)σ $(Validation ? "Validation" : "Conf.") Band")
                Makie.translate!(band_plot, 0, 0, -1 -level*0.05)
            end
            axislegend(ax; position=:rb)
        end
        fig
    end

    """
        Makie.plot(CG::AbstractConditionGrid, mle=MLE(CG); idxs, ConditionNames, Confnum=1, ...)

    Plot selected conditions at their transformed joint parameters. Confidence
    bands use the joint Fisher covariance propagated through each transformation.
    """
    function Makie.plot(CG::InformationGeometry.AbstractConditionGrid, mle::AbstractVector{<:Number}=MLE(CG);
                        idxs=1:length(Conditions(CG)), ConditionNames=nothing, Confnum=1,
                        dof=DOF(CG), Fisher=nothing, ADmode=Val(:ForwardDiff), Inverter=pinv, kwargs...)
        names = InformationGeometry.ConditionNames(CG)
        selected = if isnothing(ConditionNames)
            idxs isa Integer ? [idxs] : collect(idxs)
        else
            requested = ConditionNames isa Symbol ? [ConditionNames] : collect(ConditionNames)
            [something(findfirst(isequal(n), names), 0) for n in requested]
        end
        isempty(selected) && throw(ArgumentError("Select at least one condition."))
        all(i -> 1 ≤ i ≤ length(names), selected) || throw(ArgumentError("Unknown condition index or name."))
        levels = Confnum isa Real ? [Confnum] : collect(Confnum)
        F = isnothing(Fisher) && any(>(0), levels) ? FisherMetric(CG, mle) : Fisher
        !isnothing(F) && size(F) != (length(mle), length(mle)) && throw(DimensionMismatch("Fisher matrix has the wrong size"))
        covariance = isnothing(F) ? nothing : pinv(F)
        fig = Figure(size=PlotSizer(length(selected)))
        nc = min(length(selected), 3)
        fig[0, 1:nc] = Label(fig, latexstringFromSymbol(name(CG)), fontsize=18)
        for (j, i) in enumerate(selected)
            dm = Conditions(CG)[i]
            trafo = InformationGeometry.Trafos(CG)[i]
            localF = if isnothing(F)
                nothing
            elseif trafo === identity
                F
            else
                J = DerivableFunctionsBase._GetJac(ADmode)(trafo, mle)
                Inverter(J * covariance * transpose(J))
            end
            ax = Axis(fig[cld(j, nc), mod1(j, nc)]; title=latexstringFromSymbol(names[i]),
                      xlabel=latexstringFromSymbol(xnames(dm)[1]), ylabel=latexstringFromSymbol(ydim(dm) == 1 ? ynames(dm)[1] : "Observations"))
            Makie.plot!(ax, dm, trafo(mle); Confnum, dof, Fisher=localF, Inverter, kwargs...)
            axislegend(ax; position=:rb)
        end
        fig
    end

    Makie.plot(R::MultistartResults, mode::Symbol=(isnothing(R.Meta) ? :Waterfall : :StochasticProfiles); kwargs...) = Makie.plot(R, Val(mode); kwargs...)
    function Makie.plot(R::MultistartResults, ::Val{:Waterfall}; BiLog::Bool=true,
                        Trafo::Function=(BiLog ? InformationGeometry.BiLog : identity),
                        MaxValue::Real=InformationGeometry.BiExp(8), MaxInd=nothing,
                        StepTol::Real=1e-3, ColorIterations::Bool=true, kwargs...)
        MaxValue ≥ 0 || throw(ArgumentError("MaxValue must be nonnegative"))
        finite = findall(isfinite, R.FinalObjectives)
        isempty(finite) && throw(ArgumentError("No finite multistart results to plot."))
        best = first(finite)
        inds = [i for i in finite if abs(R.FinalObjectives[i] - R.FinalObjectives[best]) ≤ MaxValue]
        if !isnothing(MaxInd)
            1 ≤ MaxInd ≤ length(R) || throw(ArgumentError("MaxInd is out of range"))
            filter!(i -> i ≤ MaxInd, inds)
        end
        isempty(inds) && throw(ArgumentError("No finite multistart results selected."))
        fig = Figure()
        ax = Axis(fig[1, 1]; xlabel="Run (sorted by cost function result)",
                  ylabel=latexstringFromSymbol(ApplyTrafoNames("Final Cost Value", Trafo)), title="Waterfall plot $(length(inds))/$(length(R))")
        for converged in (true, false)
            group = filter(i -> R.Converged[i] == converged, inds)
            isempty(group) && continue
            colors = ColorIterations ? R.Iterations[group] : Makie.wong_colors()[1]
            scatter!(ax, group, Trafo.(-R.FinalObjectives[group]); marker=converged ? :circle : :utriangle,
                     color=colors, label=converged ? "Converged" : "Not converged", kwargs...)
        end
        initial = filter(i -> isfinite(R.InitialObjectives[i]), inds)
        scatter!(ax, initial, Trafo.(-R.InitialObjectives[initial]); marker=:cross, color=:gray, label="Initials")
        if StepTol > 0
            for k in 1:length(inds)-1
                abs(R.FinalObjectives[inds[k+1]] - R.FinalObjectives[inds[k]]) > StepTol &&
                    vlines!(ax, [inds[k] + 0.5]; color=:gray, linestyle=:dash)
            end
        end
        axislegend(ax)
        fig
    end

    function Makie.plot(R::MultistartResults, ::Union{Val{:ParameterPlot},Val{:StepAnalysis}};
                        BiLog::Bool=true, Trafo::Function=(BiLog ? InformationGeometry.BiLog : identity),
                        MaxValue::Real=InformationGeometry.BiExp(8), StepTol::Real=1e-3,
                        Nsteps::Int=5, Spacer::Real=2, pnames=InformationGeometry.pnames(R),
                        st::Symbol=:dotplot, kwargs...)
        StepTol > 0 || throw(ArgumentError("StepTol must be positive"))
        Nsteps > 0 || throw(ArgumentError("Nsteps must be positive"))
        length(pnames) == length(first(R.FinalPoints)) || throw(DimensionMismatch("Incorrect number of parameter names"))
        st in (:dotplot, :boxplot, :violin) || throw(ArgumentError("st must be :dotplot, :boxplot or :violin"))
        finite = findall(isfinite, R.FinalObjectives)
        isempty(finite) && throw(ArgumentError("No finite multistart results to plot."))
        inds = [i for i in finite if abs(R.FinalObjectives[i] - R.FinalObjectives[first(finite)]) ≤ MaxValue]
        isempty(inds) && throw(ArgumentError("No finite multistart results selected."))
        steps = Vector{Vector{Int}}([[first(inds)]])
        for i in inds[2:end]
            abs(R.FinalObjectives[i] - R.FinalObjectives[last(last(steps))]) > StepTol && push!(steps, Int[])
            push!(last(steps), i)
        end
        resize!(steps, min(Nsteps, length(steps)))
        base = collect(1:length(pnames)) .* (Spacer * length(steps))
        fig = Figure()
        ax = Axis(fig[1, 1]; xlabel="Parameter", ylabel=latexstringFromSymbol(ApplyTrafoNames("Parameter Value", Trafo)),
                  xticks=(base .+ Spacer * (length(steps)-1) / 2, latexstringFromSymbol.(pnames)))
        plotter = st === :boxplot ? boxplot! : st === :violin ? violin! : scatter!
        for (j, step) in enumerate(steps)
            xs = repeat(base .+ Spacer * (j-1), length(step))
            ys = Trafo.(reduce(vcat, R.FinalPoints[step]))
            plotter(ax, xs, ys; color=Makie.wong_colors()[mod1(j, length(Makie.wong_colors()))], label="Step $j", kwargs...)
        end
        axislegend(ax)
        fig
    end

    function Makie.plot(R::MultistartResults, ::Union{Val{:StochasticProfile},Val{:StochasticProfiles}};
                        idxs=1:length(first(R.FinalPoints)), BiLog::Bool=true,
                        Trafo::Function=(BiLog ? InformationGeometry.BiLog : identity),
                        Nbins::Int=Int(ceil(clamp(length(R)^(1/length(first(R.FinalPoints))), 3, 100))),
                        OffsetResults::Bool=false, OffsetResultsBy=nothing, kwargs...)
        inds = idxs isa Integer ? [idxs] : collect(idxs)
        isempty(inds) && throw(ArgumentError("Select at least one parameter."))
        Nbins > 0 || throw(ArgumentError("Nbins must be positive."))
        all(i -> 1 ≤ i ≤ length(first(R.FinalPoints)), inds) || throw(ArgumentError("Parameter index out of range."))
        finite = findall(isfinite, R.FinalObjectives)
        isempty(finite) && throw(ArgumentError("No finite multistart results to plot."))
        fig = Figure(size=PlotSizer(length(inds)))
        nc = min(length(inds), 3)
        for (j, i) in enumerate(inds)
            ax = Axis(fig[cld(j, nc), mod1(j, nc)]; xlabel=latexstringFromSymbol(pnames(R)[i]), ylabel=latexstringFromSymbol(ApplyTrafoNames("-2 Log-Likelihood", Trafo)))
            values = getindex.(R.FinalPoints[finite], i)
            lo, hi = extrema(values)
            edges = lo == hi ? [lo - 0.5, hi + 0.5] : collect(range(lo, hi; length=Nbins+1))
            bins = [Float64[] for _ in 1:length(edges)-1]
            for (x, obj) in zip(values, R.FinalObjectives[finite])
                push!(bins[clamp(searchsortedlast(edges, x), 1, length(bins))], obj)
            end
            occupied = findall(!isempty, bins)
            offset = OffsetResults ? (isnothing(OffsetResultsBy) ? maximum(R.FinalObjectives[finite]) : OffsetResultsBy) : 0
            centers = [(edges[k] + edges[k+1]) / 2 for k in occupied]
            profile = [Trafo(-2 * (maximum(bins[k]) - offset)) for k in occupied]
            scatter!(ax, centers, profile; kwargs...)
        end
        fig
    end

    function Makie.plot(R::MultistartResults, ::Val{:SubspaceProjection}; idxs=nothing,
                        BiLog::Bool=true, Trafo::Function=(BiLog ? InformationGeometry.BiLog : identity), kwargs...)
        n = length(first(R.FinalPoints))
        combos = isnothing(idxs) ? [[i, j] for i in 1:n-1 for j in i+1:n] : [collect(idxs)]
        isempty(combos) && throw(ArgumentError("At least two parameters are required."))
        all(c -> 2 ≤ length(c) ≤ 3 && allunique(c) && all(i -> 1 ≤ i ≤ n, c), combos) ||
            throw(ArgumentError("Select two or three distinct parameter indices."))
        finite = findall(isfinite, R.FinalObjectives)
        isempty(finite) && throw(ArgumentError("No finite multistart results to plot."))
        fig = Figure(size=PlotSizer(length(combos)))
        nc = min(length(combos), 3)
        for (j, c) in enumerate(combos)
            names = latexstringFromSymbol.(pnames(R)[c])
            ax = length(c) == 2 ? Axis(fig[cld(j, nc), mod1(j, nc)]; xlabel=names[1], ylabel=names[2]) :
                Axis3(fig[cld(j, nc), mod1(j, nc)]; xlabel=names[1], ylabel=names[2], zlabel=names[3])
            coords = [getindex.(R.FinalPoints[finite], i) for i in c]
            scatter!(ax, coords...; color=Trafo.(R.FinalObjectives[finite]), colormap=:viridis, kwargs...)
        end
        fig
    end

    Makie.plot(DM::InformationGeometry.AbstractNonConditionGrid, R::MultistartResults; kwargs...) = Makie.plot(DM, MLE(R); kwargs...)

    """
        Makie.plot(DS::AbstractDataSet, ::Val{:ManyPredictors}; rectangular = (xdim(DS) ≤ 10))
    Plot multiple (≈10) independent variables separately. If `rectangular` is true,
    create a ydim×xdim grid of subplots; otherwise stack the subplots in one column.
    """
    function Makie.plot(DS::AbstractDataSet, ::Val{:ManyPredictors}, xpositions::AbstractVector{<:Number}=xdata(DS); rectangular::Bool = (xdim(DS) ≤ 10), ConfnumData::Real=1)

        # overall figure + optional “title” label
        fig = Makie.Figure()
        fig[0, :] = Makie.Label(fig, latexstringFromSymbol(name(DS)); fontsize = 18, tellheight = true)

        # error magnitudes
        ysig = ysigma(DS)
        Σ_y  = ConfnumData .* plot_sigmas(ysig, ymask(DS))
        xsig = xsigma(DS)
        Σ_x  = HasXerror(DS) ? ConfnumData .* plot_sigmas(xsig, xmask(DS)) : nothing
        Xdata, Ydata = InformationGeometry.ReconstructDataMatrices(DS)
        Xdata, Ydata = datamatrix(Xdata), datamatrix(Ydata)

        # helper to place axes
        function place_axis(fig, idx, totalrows, totalcols)
            r = fld(idx-1, totalcols) + 1
            c = mod(idx-1, totalcols) + 1
            return Makie.Axis(fig[r, c])
        end

        # rectangular grid
        if rectangular
            nr, nc = ydim(DS), xdim(DS)
            # set column widths / row heights as needed
            for j in 1:ydim(DS)
                for i in 1:xdim(DS)
                    ax = Makie.Axis(fig[j, i]; xlabel = latexstringFromSymbol(xnames(DS)[i]), ylabel = latexstringFromSymbol(ynames(DS)[j]))
                    # data
                    xvals = view(Xdata, :, i)
                    yvals = view(Ydata, :, j)
                    Makie.scatter!(ax, xvals, yvals; color = :black, label = "Data")
                    # errors
                    yerr = getindex.(Windup(Σ_y, ydim(DS)), j)
                    if isnothing(Σ_x)
                        Makie.errorbars!(ax, xvals, yvals, yerr)
                    else
                        xerr = getindex.(Windup(Σ_x, xdim(DS)), i)
                        Makie.errorbars!(ax, xvals, yvals, yerr)
                        Makie.errorbars!(ax, xvals, yvals, xerr; direction=:x)
                    end
                end
            end
        else
            # stack all subplots in one column
            idx = 1
            total = xdim(DS) * ydim(DS)
            grid = GridLayout(fig[1, 1]; nrow = total, ncol = 1)
            for j in 1:ydim(DS)
                for i in 1:xdim(DS)
                    ax = Makie.Axis(grid[idx, 1]; xlabel = latexstringFromSymbol(xnames(DS)[i]), ylabel = latexstringFromSymbol(ynames(DS)[j]))
                    xvals = view(Xdata, :, i)
                    yvals = view(Ydata, :, j)
                    Makie.scatter!(ax, xvals, yvals; color = :black, label = "Data")
                    yerr = getindex.(Windup(Σ_y, ydim(DS)), j)
                    if isnothing(Σ_x)
                        Makie.errorbars!(ax, xvals, yvals, yerr)
                    else
                        xerr = getindex.(Windup(Σ_x, xdim(DS)), i)
                        Makie.errorbars!(ax, xvals, yvals, yerr)
                        Makie.errorbars!(ax, xvals, yvals, xerr; direction=:x)
                    end
                    idx += 1
                end
            end
        end;    fig
    end

    """
        Makie.plot(DS::AbstractDataSet, ::Val{:IgnoreX}; collapse = (ydim(DS) ≤ 5))
    Plot data points in order, ignoring the actual x-values. If `collapse` is true,
    all y-dimensions are overlaid on a single axis; otherwise each y-dimension gets
    its own subplot.
    """
    function Makie.plot(DS::AbstractDataSet, ::Val{:IgnoreX}, xpositions::AbstractVector{<:Number}=xdata(DS); collapse::Bool = (ydim(DS) ≤ 5), ConfnumData::Real=1)

        fig = Makie.Figure()
        fig[0, :] = Makie.Label(fig, latexstringFromSymbol(name(DS)); fontsize = 18, tellheight = true)

        # y-error magnitudes
        ysig = ysigma(DS)
        Σ_y  = ConfnumData .* plot_sigmas(ysig, ymask(DS))
        Ydata = datamatrix(InformationGeometry.ReconstructDataMatrices(DS)[2])

        palette_colors = Makie.wong_colors()

        if collapse
            ax = Makie.Axis(fig[1, 1]; xlabel = "Data Point Index", ylabel = "Observations")
            for j in 1:ydim(DS)
                yvals = view(Ydata, :, j)
                yerr  = getindex.(Windup(Σ_y, ydim(DS)), j)
                xvals = 1:length(yvals)
                Makie.scatter!(ax, xvals, yvals;
                        color = palette_colors[mod1(j, length(palette_colors))],
                        label = latexstringFromSymbol("Data: $(ynames(DS)[j])"))
                Makie.errorbars!(ax, xvals, yvals, yerr;
                        color = palette_colors[mod1(j, length(palette_colors))])
            end
            Makie.axislegend(ax; position = :rb)
        else
            grid = GridLayout(fig[1, 1]; nrow = ydim(DS), ncol = 1)
            for j in 1:ydim(DS)
                ax = Makie.Axis(grid[j, 1];
                        xlabel = "Data Point Index",
                        ylabel = latexstringFromSymbol(ynames(DS)[j]))
                yvals = view(Ydata, :, j)
                yerr  = getindex.(Windup(Σ_y, ydim(DS)), j)
                xvals = 1:length(yvals)
                Makie.scatter!(ax, xvals, yvals; color = :black, label = "Data")
                Makie.errorbars!(ax, xvals, yvals, yerr)
            end
        end;    fig
    end

    """
        Plot2DVFMakie(V::Function, C::HyperCube; N::Int=32, fig=nothing, ax=nothing, colormap=:viridis, arrow_size::Real=11,
                                xlabel="", ylabel="", title="", kwargs...)
    Creates Makie streamplot for 2D vector field.
    """
    function InformationGeometry.Plot2DVFMakie(V::Function, C::HyperCube; N::Int=32, fig=nothing, ax=nothing, colormap=:viridis, arrow_size=Makie.automatic,
                                xlabel="", ylabel="", title="", kwargs...)
        @assert length(C) == length(V(Center(C))) == 2
        Intervals(C::HyperCube) = [Makie.ClosedInterval(C.L[i], C.U[i]) for i in eachindex(C)]
        Vcomp(x) = Makie.Point2f(V(Vector(x)))
        if fig === nothing
            fig = Figure()
        end
        if ax === nothing
            ax = Makie.Axis(fig[1,1]; xlabel=latexstringFromSymbol(xlabel), ylabel=latexstringFromSymbol(ylabel), title=latexstringFromSymbol(title))
        end
        Makie.streamplot!(ax, Vcomp, Intervals(C)...; colormap, gridsize=(N,N), arrow_size, kwargs...)
        fig
    end


    """
        VisualizeSolsMakie(sols::AbstractVector{<:AbstractODESolution}; idxs::Tuple, N::Int=500, leg::Bool=false, ModelMapMeta=nothing, fig=Figure(), ax, kwargs...)
        VisualizeSolsMakie(Planes::AbstractVector{<:Plane}, sols::AbstractVector{<:AbstractODESolution}; color_palette=:default, kwargs...)
        VisualizeSolsMakie(DM::AbstractDataModel, args...; MLE=MLE(DM), kwargs...)
    Makie version of `VisualizeSols`. The two or three components in `idxs` are plotted against each other, where index `0` refers to time.
    To draw on top of an existing plot, pass its axis via the kwarg `ax`.
    """
    function InformationGeometry.VisualizeSolsMakie(sols::AbstractVector{<:AbstractODESolution}; idxs::Tuple=Tuple(1:min(3, length(sols[1].u[1]))), N::Int=500, leg::Bool=false,
                                ModelMapMeta::Union{ModelMap,Nothing}=nothing, fig=Figure(), ax=(length(idxs) == 3 ? Axis3 : Axis)(fig[1, 1]), kwargs...)
        names = isnothing(ModelMapMeta) ? CreateSymbolNames(length(sols[1].u[1])) : pnames(ModelMapMeta)
        labels = [latexstringFromSymbol(i == 0 ? "t" : names[i]) for i in idxs]
        ax.xlabel = labels[1];    ax.ylabel = labels[2]
        length(idxs) == 3 && (ax.zlabel = labels[3])
        for sol in sols
            ts = range(sol.t[1], sol.t[end]; length=N);    U = map(sol, ts)
            lines!(ax, (i == 0 ? ts : getindex.(U, i) for i in idxs)...; kwargs...)
        end
        leg && axislegend(ax)
        fig
    end
    InformationGeometry.VisualizeSolsMakie(sol::AbstractODESolution; kwargs...) = InformationGeometry.VisualizeSolsMakie([sol]; kwargs...)

    # Planar solutions are embedded into the ambient space first
    InformationGeometry.VisualizeSolsMakie(PL::Plane, sol::AbstractODESolution; kwargs...) = InformationGeometry.VisualizeSolsMakie(PL, [sol]; kwargs...)
    InformationGeometry.VisualizeSolsMakie(PL::Plane, sols::AbstractVector{<:AbstractODESolution}; kwargs...) = InformationGeometry.VisualizeSolsMakie([EmbeddedODESolution(sol, PL) for sol in sols]; kwargs...)
    function InformationGeometry.VisualizeSolsMakie(PLs::AbstractVector{<:Plane}, sols::AbstractVector{<:AbstractODESolution}; color_palette=:default, color=PlotUtils.palette(color_palette)[3], kwargs...)
        length(PLs) != length(sols) && throw("VisualizeSols: Must receive same number of Planes and Solutions.")
        InformationGeometry.VisualizeSolsMakie(EmbeddedODESolution(sols, PLs); color, kwargs...)
    end
    InformationGeometry.VisualizeSolsMakie(X::Tuple, args...; kwargs...) = InformationGeometry.VisualizeSolsMakie(X..., args...; kwargs...)

    function InformationGeometry.VisualizeSolsMakie(DM::AbstractDataModel, args...; MLE::AbstractVector{<:Number}=InformationGeometry.MLE(DM), idxs::Tuple=Tuple(1:min(3, length(MLE))),
                                ModelMapMeta=(!(DM isa InformationGeometry.AbstractConditionGrid) && Predictor(DM) isa ModelMap) ? Predictor(DM) : nothing,
                                fig=Figure(), ax=(length(idxs) == 3 ? Axis3 : Axis)(fig[1, 1]), kwargs...)
        scatter!(ax, ([MLE[i]] for i in idxs)...; label="MLE")
        InformationGeometry.VisualizeSolsMakie(args...; idxs, ModelMapMeta, fig, ax, kwargs...)
    end

    # Geodesics: only plot positions, not velocities
    InformationGeometry.VisualizeGeosMakie(sol::AbstractODESolution; kwargs...) = InformationGeometry.VisualizeGeosMakie([sol]; kwargs...)
    InformationGeometry.VisualizeGeosMakie(sols::AbstractVector{<:AbstractODESolution}; kwargs...) = InformationGeometry.VisualizeSolsMakie(sols; idxs=Tuple(1:length(sols[1].u[1])÷2), kwargs...)


    function Makie.plot(esol::EmbeddedODESolution; idxs::Tuple=(length(esol.u[1]) == 3 ? (1,2,3) : (1,2)), N::Int=300, fig=Figure(), ax=(length(idxs) == 3 ? Axis3 : Axis)(fig[1, 1]),
                                xlabel=nothing, ylabel=nothing, zlabel=nothing, kwargs...)
        @assert 2 ≤ length(idxs) ≤ 3 && allunique(idxs) && all(≥(0), idxs)
        ts = range(esol.t[1], esol.t[end]; length=N);    U = map(esol, ts)
        GetInd(ind::Int) = ind == 0 ? ts : getindex.(U, ind)
        GetIndName(ind::Int) = ind == 0 ? "t" : "u[$ind]"

        # When plotting a single component over time, its name goes into the legend instead of the y-axis.
        OverTime = length(idxs) == 2 && idxs[1] == 0
        ax.xlabel = latexstringFromSymbol(something(xlabel, GetIndName(idxs[1])))
        ax.ylabel = latexstringFromSymbol(something(ylabel, OverTime ? "" : GetIndName(idxs[2])))
        length(idxs) == 3 && (ax.zlabel = latexstringFromSymbol(something(zlabel, GetIndName(idxs[3]))))
        lines!(ax, GetInd.(idxs)...; label=(OverTime ? GetIndName(idxs[2]) : ""), kwargs...)
        fig
    end


    function Makie.plot!(ax::Axis, CI::ConfidenceIntervals; ObsInd::Int=1, palette_colors=Makie.wong_colors(), color=palette_colors[mod1(ObsInd, length(palette_colors))], linestyle=:dash,
                                label="$(round(CI.Confnum; sigdigits=3))σ $(CI.Meta === :PredictionProfiles ? "Prediction" : "Validation") CIs with dof=$(DOF(CI))", kwargs...)
        Ts = GetProfileTimes(CI);    C = HyperCube(CI)
        lines!(ax, Ts, C.L; color, linestyle, label, kwargs...)
        lines!(ax, Ts, C.U; color, linestyle, label=nothing, kwargs...)
        ax
    end
    function Makie.plot!(ax::Axis, CIs::AbstractArray{<:ConfidenceIntervals}; kwargs...)
        for (i, CI) in enumerate(CIs)
            Makie.plot!(ax, CI; ObsInd=i, kwargs...)
        end
        ax
    end
    function Makie.plot(CI::Union{ConfidenceIntervals, AbstractArray{<:ConfidenceIntervals}}; fig=Figure(), ax=Axis(fig[1, 1]), kwargs...)
        Makie.plot!(ax, CI; kwargs...)
        fig
    end
    # One panel per condition
    function Makie.plot(ConditionCIs::AbstractArray{<:AbstractArray{<:ConfidenceIntervals}}; fig=Figure(size=PlotSizer(length(ConditionCIs))), kwargs...)
        ncols = min(length(ConditionCIs), 3)
        for (j, CIs) in enumerate(ConditionCIs)
            Makie.plot!(Axis(fig[cld(j, ncols), mod1(j, ncols)]), CIs; kwargs...)
        end
        fig
    end


    function Makie.plot(C::HyperCube; fig=Figure(), ax=Axis(fig[1, 1]), kwargs...)
        length(C) != 2 && throw("Cube not Planar, cannot Plot Box.")
        (x1, x2), (y1, y2) = C[1], C[2]
        lines!(ax, [x1, x2, x2, x1, x1], [y1, y1, y2, y2, y1]; kwargs...)
        fig
    end

    # Point clouds in up to three dimensions
    function Makie.plot(X::AbstractVector{<:AbstractVector{<:Number}}; fig=Figure(), ax=(length(X[1]) == 3 ? Axis3 : Axis)(fig[1, 1]), markersize=2, kwargs...)
        length(X[1]) ≤ 3 || throw(ArgumentError("Can only plot points with up to three coordinates, got $(length(X[1]))."))
        scatter!(ax, eachcol(Unpack(X))...; markersize, kwargs...)
        fig
    end

    # One panel per interpolation
    function Makie.plot(X::AbstractVector{<:DataInterpolations.AbstractInterpolation}; plotdensity::Int=10_000, denseplot::Bool=true, color=Makie.wong_colors()[1], linewidth::Real=1.5, markersize::Real=1.5, kwargs...)
        fig = Figure(size=PlotSizer(length(X)));    ncols = min(length(X), 3)
        for (i, A) in enumerate(X)
            ax = Axis(fig[cld(i, ncols), mod1(i, ncols)])
            ts = denseplot ? range(A.t[1], A.t[end]; length=plotdensity) : A.t
            lines!(ax, ts, A.(ts); color, linewidth, label=string(nameof(typeof(A))), kwargs...)
            scatter!(ax, A.t, A.u; color, markersize, strokewidth=0, label="Data points")
        end
        fig
    end

    # One panel per parameter
    function InformationGeometry.TracePlotMakie(Pars::AbstractVector{<:AbstractVector{<:Number}}; pnames::AbstractVector=CreateSymbolNames(length(Pars[1])), linewidth::Real=1.5, kwargs...)
        length(pnames) == length(Pars[1]) || throw(DimensionMismatch("Got $(length(pnames)) names for $(length(Pars[1])) parameters."))
        fig = Figure(size=PlotSizer(length(pnames)));    ncols = min(length(pnames), 3)
        for (i, pname) in enumerate(pnames)
            ax = Axis(fig[cld(i, ncols), mod1(i, ncols)]; xlabel="Iteration", ylabel="Parameter Value")
            lines!(ax, eachindex(Pars), getindex.(Pars, i); linewidth, label=latexstringFromSymbol(pname), kwargs...)
        end
        fig
    end

end # module
