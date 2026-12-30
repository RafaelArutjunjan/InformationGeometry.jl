
module InformationGeometry

# using Reexport
# @reexport
using LinearAlgebra, GenericLinearAlgebra, Random, Distributions, DataFrames
using ComponentArrays, StaticArrays, PreallocationTools, RecursiveArrayTools, FillArrays, BlockDiagonals

using Distributed, ForwardDiff
using SciMLBase, OrdinaryDiffEqCore, OrdinaryDiffEqVerner, OrdinaryDiffEqTsit5, OrdinaryDiffEqLowOrderRK, OrdinaryDiffEqRosenbrock
using DiffEqCallbacks
using Symbolics, DataInterpolations
using DerivableFunctionsBase
using Optim, LineSearches, ADTypes, OptimizationBase
using BenchmarkTools, Measurements, HCubature
using SpecialFunctions, Tullio, Roots, Combinatorics
using ProgressMeter, Suppressor
using RecipesBase, PlotUtils
using PrettyTables

import Sobol as SOBOL


import DataInterpolations: AbstractInterpolation
import SciMLBase: AbstractODESolution, AbstractODEFunction, AbstractODEAlgorithm, AbstractADType

import SciMLBase: remake
export remake

const MaxArgLen = 200

import DerivableFunctionsBase: suff, MaximalNumberOfArguments, KillAfter, GetArgLength, Builder
import DerivableFunctionsBase: DerivableFunction, DFunction, EvalF, EvaldF, EvalddF
import DerivableFunctionsBase: GetDeriv, GetGrad, GetJac, GetHess, GetMatrixJac
import DerivableFunctionsBase: GetGrad!, GetJac!, GetHess!, GetMatrixJac!, diff_backends

DerivableFunctionsBase.MaximalNumberOfArguments(F::SciMLBase.AbstractDiffEqFunction) = DerivableFunctionsBase.MaximalNumberOfArguments(F.f)


# include("NumericalTools/Differentiation.jl")
export diff_backends
export GetDeriv, GetGrad, GetJac, GetMatrixJac, GetHess, GetDoubleJac
export GetGrad!, GetHess!, GetJac!, GetMatrixJac!


############## TODOs ##############


# Make GetModelRobust (vs. GetModelFast) default
# Give a warning message for GetModelFast that time gradients are not possible



#### Functionality

# More in-place overloads
# Use InDomain function specified for ModelMaps for constrained optimization.
# Employ ShadowTheatre to project simultaneous x-θ-confidence regions to M.
# Geodesic coordinates - use geodesic radius and angles to specify parameter configurations.
# Allow for inplace models and dmodels -- potentially very large performance benefits
# Integrate along structural unidentifiability -- Switching ODE functions mid-integration: https://diffeq.sciml.ai/stable/basics/faq/
# Symbolic Fisher? Christoffel (from 2nd derivatives)?
# Use vector-callback with domain hypercube for continuous boundary detection

# Employ MultistartOptimization for obtaining the MLE.
# Propose transformations which make parametrization "less non-linear", i.e. try to recognize if components of θ are inside exp or log via EmbeddingMatrices


#### Needs Tests

# CompositeDataSet
# Parameter Space and X-Y data transformations
# F-Boundaries
# GenerateInterruptedBoundary
# ExponentialMap and LogarithmicMap


#### Cosmetic / Convenience

# Custom type for confidence boundaries?
# Custom type for confidence Profiles?
# Show distribution types for DataSetExact
# Show dataset and model names
# IO methods for ModelMaps in general
# Rewrite Plot methods, particularly for datasets


#### Performance / Optimization

# Make OrthVF in-place everywhere
# Optimize GetModel() for ODEs for performance by only executing ODEFunction once
# Use IntegrateND() instead of MonteCarloArea()
# Change EvaluateAlongGeodesicLength using affine reparametrization to save computations
# Use Cuba.jl for Monte Carlo integration
# Generalize FisherMetric to other error distributions


#### Miscellaneous

# Add data transforms to docs
# Add parameter transform docstrings
# Add exporting methods and detailed examples to docs
# Fix FindConfBoundary() and GenerateBoundary() for BigFloat
# Make user-facing keywords (even) more uniform: tol, meth, Big, OptimMeth...


abstract type AbstractDataSet end
# Can be ConditionGrid or DataModel:
abstract type AbstractDataModel end
abstract type AbstractConditionGrid <: AbstractDataModel end
# Explicitly excludes ConditionGrid and only allows DataModel-like:
abstract type AbstractNonConditionGrid <: AbstractDataModel end
abstract type AbstractPEtabBasedConditionGrid <: AbstractConditionGrid end

abstract type Cuboid end
abstract type AbstractProfiles end
abstract type AbstractSingleProfile end
abstract type AbstractMultistartResults end
export AbstractDataSet, AbstractDataModel, Cuboid

abstract type AbstractUnknownUncertaintyDataSet <: AbstractDataSet end
abstract type AbstractFixedUncertaintyDataSet <: AbstractDataSet end

abstract type AbstractParameterTransformations{F<:Function} <: AbstractVector{F} end


import Base: length, rand, BigFloat, in, join, ==
import DataFrames.DataFrame
import Distributions.loglikelihood

const BoolArray = Union{BitArray,AbstractArray{<:Bool}}
const BoolVector = Union{BitVector,AbstractVector{<:Bool}}
const StringOrSymb = Union{Symbol, <:AbstractString}

"""
    latexstringFromSymbol(x::Union{<:AbstractString,Symbol}) -> AbstractString
When LaTeXStrings.jl is loaded, this method to convert symbols or strings containing `\$...\$` math delimiters into `LaTeXString`s for printing.
"""
latexstringFromSymbol(x) = string(x)
export latexstringFromSymbol

const DiagonalType = Union{LinearAlgebra.Diagonal, FillArrays.Eye}

function BiLog end
function BiExp end
function BiRoot end
function BiPower end


const DefaultZerothOrderOptimizer = Optim.NelderMead()
const DefaultFirstOrderOptimizer = Optim.LBFGS(;linesearch=LineSearches.BackTracking())
const DefaultSecondOrderOptimizer = Optim.NewtonTrustRegion()
const DefaultStochasticOptimizer = isdefined(Optim, :AdaMax) ? Optim.AdaMax() : DefaultZerothOrderOptimizer


include("Subspaces.jl")
export Plane
export BasisVector, PlaneCoordinates, IsOnPlane, TranslatePlane, RotatePlane, DecomposeWRTPlane
export DistanceToPlane, ProjectOntoPlane, IsNormalToPlane, MinimizeOnPlane, ParallelPlanes
export HyperPlane, HyperCube
export ConstructCube, CubeWidths, CubeVol, Center, TranslateCube, ResizeCube
export DropCubeDims, FaceCenters, Corners
export PositiveDomain, NegativeDomain, FullDomain, rand, EmbeddedODESolution


include("ModelMaps.jl")
export ModelMap, ModelOrFunction, InformNames, IsInDomain
# Parameter Space transforms
export ComponentwiseModelTransform
export ScaleTransform, TranslationTransform, LinearTransform, AffineTransform, LinearDecorrelation
export EmbedModelVia, ModelEmbedding
# Input and Output Transforms
export TransformXdata, TransformYdata


include("PredefinedModels.jl")
# Predefined Models
export LinearModel, QuadraticModel, ExponentialModel, SumExponentialsModel, PolynomialModel, GetLinearModel, GetGeneralLinearModel


include("DataStructures/DistributionTypes.jl")
export GeneralProduct


include("GeneralDataStructures.jl")
# export HealthyData, HealthyCovariance, CheckModelHealth
export xdata, ydata, xsigma, ysigma, xInvCov, yInvCov, Npoints, xdim, ydim, pdim, xpdim, DataspaceDim, Data, MLE, MLEuncert, LogLikeMLE, WoundX
export xnames, ynames, pnames
export xdist, ydist, dist, ScaledResiduals
export Predictor, dPredictor, LogPrior, ConsistentElDims
export MeasureAutoDiffPerformance
export DataDist, SortDataSet, SortDataModel, SubDataSet, SubDataModel, DataFrame, join, length, AddDataPoint
export MLEinPlane, PlanarDataModel, DetermineDmodel

include("DataStructures/DataSet.jl")
export DataSet


include("DataStructures/DataSetExact.jl")
export DataSetExact, LogLike


include("DataStructures/CompositeDataSet.jl")
export CompositeDataSet, ReadLongTable


include("DataStructures/GeneralizedDataSet.jl")
export GeneralizedDataSet


include("DataStructures/DataSetUncertain.jl")
export DataSetUncertain
export ProportionalInvErrorModelFixed, ProportionalErrorModelFixed, ProportionalInvErrorModel, ProportionalErrorModel


include("DataStructures/UnknownVarianceDataSet.jl")
export UnknownVarianceDataSet


include("DataStructures/DataModel.jl")
export DataModel, AddLogPrior, CombinePriors, InformDataSetErrors


include("DataStructures/ConditionGrid.jl")
export ConditionGrid, Conditions, ConditionSpecificProfiles, ConditionSpecificWaterFalls
export SplitObservablesIntoConditions


include("NumericalTools/Miscellaneous.jl")
export BiLog, BiExp, BiLog10, BiExp10, BiRoot, BiPower, SoftAbs, SoftLog, SoftNorm, ViewElements
export WeightedAverage, WeightedCovariance, WeightedStandardError
export ⊕, ⊖, ⊗, ⨸


include("NumericalTools/Integration.jl")
include("NumericalTools/Optimization.jl")
export Unpack, Unwind, Windup, PromoteStatic, SplitAfter
export GetH, suff, ToCols
export ConfAlpha, ConfVol, InvConfVol, ChisqCDF, InvChisqCDF, icdfThreshold
export KillAfter
export Integrate1D, IntegrateND, IntegrateOverConfidenceRegion, IntegrateOverApproxConfidenceRegion
export LineSearch, MonteCarloArea
export ParameterSavingCallback, BlockMatrix
export TotalLeastSquares, TotalLeastSquaresV, Minimize, Refit, Prefit, Curve_fit, RobustFit, IncrementalTimeSeriesFit
export AlternatingMinimization, PartialMinimization


include("NumericalTools/ConstrainedOptimization.jl")
export SolveConstrainedOptimisationProblem


include("Likelihoods.jl")
export likelihood, loglikelihood, Score, GetRemainderFunction, GeneralizedDOF


include("ModelPredictions.jl")
export EmbeddingMap, EmbeddingMatrix, EmbeddingMap!, EmbeddingMatrix!


include("ConfidenceRegions.jl")
export WilksCriterion, WilksTest, OrthVF, OrthVF!, FindMLE
export AutoScore, AutoMetric
export FindConfBoundary, FCriterion, FTest, FindFBoundary, ChisquaredReduced
export GenerateBoundary, ConfidenceRegion, ConfidenceRegions
export GenerateInterruptedBoundary, InterruptedConfidenceRegion
export IsStructurallyIdentifiable, StructurallyIdentifiable, IdentifiabilityReport, IdentifiabilityReportGraph
export FisherMetric, GeometricDensity, VariancePropagation, ValidationPropagation, FullVariancePropagation
export ConfidenceRegionVolume, CoordinateVolume
export ExpectedInvariantVolume, GeodesicRadius, CoordinateDistortion, Sensitivity

export Pullback, Pushforward
export AIC, AICc, BIC, CAIC, CAICF, ModelComparison, IsLinearParameter, IsLinear, LeastInformativeDirection

export FindConfBoundaryOnPlane, LinearCuboid, IntersectCube, IntersectRegion, MincedBoundaries
export ContourDiagram, ContourDiagramLowerTriangular

export ApproxInRegion, ShadowTheatre, CastShadow, CrossValidation



include("ProfileLikelihood.jl")
# export ProfileLikelihood
export InterpolatedProfiles, ProfileBox, PracticallyIdentifiable
export ValInserter, ValInserter!, InsertIntoFirst, InsertIntoLast, FixParameters, FixNonIdentifiable, LinkParameters
export ParameterProfiles, FullParameterProfiles
export ProfileTransform, PlotAlongProfilePaths, ReoptimizeProfile, ProfileConfidenceTransform
export IntegrationParameterProfiles
export PlotProfilePaths, PlotProfilePaths!, PlotProfilePathDiffs, PlotProfilePathDiffs!
export PlotProfileTrajectories, PlotProfileTrajectories!, PlotProfilePathNormDiffs, PlotProfilePathNormDiffs!
export ValidationProfiles, PredictionProfiles, ConvertValidationToPredictionProfiles
export IntegrationValidationProfiles, IntegrationPredictionProfiles
export FullValidationProfiles, FullPredictionProfiles
export ConfidenceIntervals, SubConfidenceIntervals
export Profiles2D, Profiles2DLowerTriangular, FullProfiles2D, FullProfiles2DLowerTriangular


include("NumericalTools/Multistart.jl")
export MultistartFit, LocalMultistartFit, MultistartResults, SubsetMultistartResults, WaterfallPlot, ParameterPlot, GetStepParameters
export DistanceMatrixWithinStep, DistanceMatrixBetweenSteps
export StochasticProfileLikelihood, FindGoodStart


include("Divergences.jl")
export KullbackLeibler


include("Geodesics.jl")
export ComputeGeodesic, GeodesicLength, GeodesicCrossing, DistanceAlongGeodesic, Endpoints, EvaluateEach
export RadialGeodesics, BoundaryViaGeodesic, BoundaryViaGeodesicDirect, GeodesicBetween, GeodesicDistance, GeodesicEnergy, ExponentialMap, LogarithmicMap, KarcherMean, MBAM
# Needs redo:
# export ConstLengthGeodesics, ConstParamGeodesics


include("Curvature.jl")
export ChristoffelSymbol, Riemann, Ricci, RicciScalar
export SecondFundamentalForm, SFFNormSquared, EfronScalarCurvature, EfronMeanCurvature, EfronRicciCurvature, EfronRiemannCurvature, EfronCurvatureIsotropy
export CencovTensor
# EfronSectionalCurvature, EfronSectionalCurvatureMap, EfronShapeOperator, 
## Also add Kretschmann, Schouten, Weyl?


include("DiffEqModels.jl")
export GetModel, ModifyODEmodel


include("SymbolicComputations.jl")
export OptimizeModel, OptimizedDM, InplaceDM, SymbolicModel, SymbolicdModel


include("Plotting.jl")
export PlotFit, ResidualPlot, ResidualVsFittedPlot, PlotQuantiles
export PlotScalar, PlotLogLikelihood, Plot2DVF
export PlotScalarSlices, PlotVFSlices
export ResidualStandardError, PlotEllipses
export ParameterPlot, PlotErrorModel, TracePlot
export Deplanarize, VisualizeSols, VisualizeGeos, VisualizeSolPoints
export ConfidenceBands, ApproxConfidenceBands, PlotConfidenceBands, ConfidenceBandWidth, PredictionEnsemble, PlotMatrix
export XCube, PropagateUncertainty
export EvaluateAlongGeodesic, PlotAlongGeodesic, EvaluateAlongCurve, PlotAlongCurve, PhaseSpacePlot
# export RectangularFacetIndices, RectToTriangFacets, CreateMesh, ToObj, WriteObj


include("Exporting.jl")
export SaveAdaptive, SaveConfidence, SaveGeodesics, SaveDataSet
# export Homogenize, Dehomogenize


include("CustomIO.jl")
# export GeneratedFromAutoDiff, GeneratedFromSymbolic


## LsqFitExt
Curve_fit(args...; kwargs...) = throw("Need to load LsqFit.jl first.")
@deprecate curve_fit Curve_fit


# For debugging of PEtabExt
function GetNllh end
function GetNllhGrads end
function GetNllhHesses end
function GetFixedDataUncertainty end
function GetConditionData end
function GetDataSets end
function GetModelFunction end
function GetPredictionsJacobian end
function SplitParamsIntoCategories end
function NicifyPEtabNames end
function GetDynamicParamInds end
function GetErrorParamInds end
function GetNondynamicParamInds end
function GetObservableParamInds end

## MakieExt
function adapted_aog_theme end
function Plot2DVFMakie end
function VisualizeSolsMakie end
function VisualizeGeosMakie end
function TracePlotMakie end
export VisualizeSolsMakie, VisualizeGeosMakie, TracePlotMakie

## LuxExt
function NeuralNet end
function NormalizedNeuralModel end

export NeuralNet, NormalizedNeuralModel

## GraphsExt
ParameterGraph(args...; kwargs...) = throw("Need to load Graphs.jl and TikzGraphs.jl first.")
ParameterGraphSymmetric(args...; kwargs...) = throw("Need to load Graphs.jl and TikzGraphs.jl first.")
ParameterGraphAsymmetric(args...; kwargs...) = throw("Need to load Graphs.jl and TikzGraphs.jl first.")
function IdentifiabilityReportGraph end
export ParameterGraph, ParameterGraphSymmetric, ParameterGraphAsymmetric, IdentifiabilityReportGraph


using SnoopPrecompile

SnoopPrecompile.@precompile_all_calls begin
    ConfidenceIntervals(ParameterProfiles(DataModel(DataSet([1,2,3,4], [4,5,6.5,9], [0.5,0.45,0.6,1]), LinearModel), 1.2; plot=false), 1)
    ParameterProfiles(DataModel(DataSetUncertain([1,2,3,4], [4,5,6.5,9]; verbose=false), (x,p)->p[1].*x .+ p[2], [1.5,2,-0.4]); plot=false, verbose=false)
    MultistartFit(DataModel(DataSetExact([1,2,3,4], 0.5*[0.5,0.45,0.6,1], [4,5,6.5,9], [0.5,0.45,0.6,1]), (x,p)->p[1]*x + p[2], [1.48,2.27], true); N=2, maxval=5, verbose=false, showprogress=false)

    function SIR!(du,u,p,t)
        S, I, R = u
        β, γ = p
        du[1] = -β * I * S
        du[2] = +β * I * S - γ * I
        du[3] = +γ * I
        nothing
    end
    DataModel(DataSet(collect(1:14), [3, 8, 28, 75, 221, 291, 255, 235, 190, 126, 70, 28, 12, 5], 15ones(14); xnames= ["Days"], ynames=["Infected"]),
            ODEFunction(SIR!), X->([763.0-X[1], X[1], 0.0], @view X[2:3]), x->x[2], [0.614,0.00231,0.458], true; SkipTests=true, tol=1e-4)

    SIR! = nothing

    io = IOBuffer()
    ParamSummary(io, DataModel(DataSet([0.33, 1, 3], [0.88,0.5,0.35], [0.1,0.3,0.2]),
                ModelMap((x::Real,p::AbstractVector)->exp(-p[1]*x) + exp(-p[2]*x), θ::AbstractVector -> θ[1]-θ[2], PositiveDomain(2,1e2), (1,1,2)), [16, 0.41]))
    close(io)

    TotalLeastSquaresV(
        DataModel(DataSetExact([0.33, 1, 3], 0.5*[0.1,0.3,0.2], [0.88,0.5,0.35], [0.1,0.3,0.2]),
                ModelMap((x::Real,p::AbstractVector)->exp(-p[1]*x) + exp(-p[2]*x), θ::AbstractVector -> θ[1]-θ[2], PositiveDomain(2,1e2), (1,1,2)), [16, 0.41], true)
    )
    nothing
end


end # module
