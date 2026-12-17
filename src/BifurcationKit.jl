module BifurcationKit
    import Dates
    import Printf: @printf, @sprintf
    import StructArrays, LinearMaps
    import DataStructures # used for Polynomial predictor
    import ForwardDiff
    import Random: randn!
    import LinearAlgebra as LA
    import BlockArrays as BA
    import SparseArrays as SPA

    using Parameters: @with_kw, @with_kw_noshow
    import PreallocationTools: DiffCache, get_tmp
    using DocStringExtensions: DocStringExtensions, FIELDS, SIGNATURES, TYPEDEF, TYPEDFIELDS, TYPEDSIGNATURES

    import EnumX
    import SciMLBase # used in Problems.jl

    import Reexport
    Reexport.@reexport using Accessors: setproperties, @set, @reset, PropertyLens, getall, set, @optic, IndexLens, ComposedOptic
    Reexport.@reexport using ArnoldiMethod: LM, LR, LI, SR, SI

    include("Accessors.jl")
    include("jacobianTypes.jl")
    include("ContKind.jl")
    include("Problems.jl")
    include("dae/Problems.jl")

    # we put this here to be used in LinearBorderSolver and Continuation
    abstract type AbstractContinuationAlgorithm end
    abstract type AbstractContinuationIterable{kind} end
    abstract type AbstractContinuationState{Tv} end

    include("BorderedArrays.jl")
    include("LinearSolver.jl")
    include("EigSolver.jl")
    include("GeneralizedEigenSolver.jl")
    include("LinearBorderSolver.jl")
    include("Preconditioner.jl")
    include("Newton.jl")
    include("ContParameters.jl")
    include("Results.jl")

    include("events/Event.jl")

    include("DeflationOperator.jl")

    # continuation
    include("Continuation.jl")

    # events
    include("events/EventDetection.jl")
    include("events/BifurcationDetection.jl")

    include("Bifurcations.jl")

    # continuers
    include("continuation/Contbase.jl")
    include("continuation/Palc.jl")
    include("continuation/Tangents.jl")
    include("continuation/Natural.jl")
    include("continuation/Multiple.jl")
    include("continuation/MoorePenrose.jl")
    include("continuation/AutoSwitch.jl")
    include("DeflatedContinuation.jl")
    include("Utils.jl")

    # generic codim 2
    include("codim2/codim2.jl")
    include("codim2/MinAugFold.jl")
    include("codim2/MinAugHopf.jl")
    include("codim2/MinAugBT.jl")

    include("BifurcationPoints.jl")

    include("PredictorStructs.jl")

    include("bifdiagram/BranchSwitching.jl")
    normal_form(args...; kwargs...) = get_normal_form(args...; kwargs...)
    include("NormalForms.jl")
    include("codim2/BifurcationPoints.jl")
    include("codim2/NormalForms.jl")
    include("bifdiagram/BifurcationDiagram.jl")

    include("TimeMesh.jl")


    function updatesection! end
    function saved_solution end
    
    # BVP problem
    include("bvp/BVP.jl")
    using .BVP
    export  BVPModel, PeriodicOrbitModel, POModel,
        Shooting, Trapeze, Collocation,
        discretize, generate_solution,
        bvp_residual, bvp_jacobian, jvp,
        BVPBifProblem, POBifProblem, UpdateFunctionForPOFunctional, state_dimension, getperiod
    export MeshCollocationCache, CollocationCache, n_mesh_pts
    export get_times, update_mesh!, get_Ls, get_mesh_coll, get_full_mesh, get_gauss_nodes, get_gauss_weight, get_max_time_step
    export BVPSavedSolutionAndState, BVPInterpolation
    export get_periodic_orbit, get_bvp
    export integrate_shooting, integrate_with_sensitivity

    # periodic orbit problems
    include("bvp/Sections.jl")
    include("periodicorbit/Sections.jl")
    include("periodicorbit/PeriodicOrbits.jl")
    include("periodicorbit/PeriodicOrbitTrapeze.jl")
    include("periodicorbit/PeriodicOrbitCollocation.jl")
    include("periodicorbit/Flow.jl")
    include("periodicorbit/FlowDE.jl")
    include("periodicorbit/StandardShooting.jl")
    include("periodicorbit/PoincareShooting.jl")
    include("periodicorbit/ShootingDE.jl")
    include("periodicorbit/cop_legacy.jl")
    include("periodicorbit/cop.jl")
    include("periodicorbit/Floquet.jl")
    include("periodicorbit/BifurcationPoints.jl")
    include("periodicorbit/PeriodicOrbitUtils.jl")

    include("periodicorbit/Collocation.jl")

    include("periodicorbit/PoincareRM.jl")
    include("periodicorbit/NormalForms.jl")

    # periodic orbit codim 2
    include("periodicorbit/codim2/BifurcationPoints.jl")
    include("periodicorbit/codim2/NormalForms.jl")
    include("periodicorbit/codim2/codim2.jl")
    include("periodicorbit/codim2/utils.jl")
    # include("periodicorbit/codim2/PeriodicOrbitTrapeze.jl")
    include("periodicorbit/codim2/PeriodicOrbitCollocation.jl")
    include("periodicorbit/codim2/StandardShooting.jl")
    include("periodicorbit/codim2/MinAugPD.jl")
    include("periodicorbit/codim2/MinAugNS.jl")

    # DAE problem
    include("dae/EigSolver.jl")
    include("dae/Continuation.jl")

    # DAE codim 2
    include("dae/LinearSolver.jl")
    include("dae/codim2/MinAugHopf.jl")
    include("dae/codim2/MinAugFold.jl")

    # wave problem
    include("wave/WaveProblem.jl")
    include("wave/EigSolver.jl")
    include("wave/codim2.jl")

    # plotting
    include("plotting/Utils.jl")

    # wrappers for SciML
    include("Diffeqwrap.jl")

    function save_to_file end
    save_to_file(iter, sol, p, i, br) = error("`save_to_file` requires the JLD2 extension. Run `using JLD2` to enable saving branches to file.")
    save_to_file(iter, br) = error("`save_to_file` requires the JLD2 extension. Run `using JLD2` to enable saving branches to file.")

    # linear solvers
    export norminf

    export DefaultLS, GMRESIterativeSolvers, GMRESKrylovKit, KrylovLS, KrylovLSInplace
    export DefaultEig, EigArpack, EigKrylovKit, EigArnoldiMethod, geteigenvector, AbstractEigenSolver

    # Problems
    export BifurcationProblem, BifFunction, getlens, getparams, getparam, getu0, re_make, ODEBifProblem, setparam

    # bordered nonlinear problems
    # export BorderedProblem, JacobianBorderedProblem, LinearSolverBorderedProblem, newtonBordered, continuationBordered

    # preconditioner based on deflation
    export PrecPartialSchurKrylovKit, PrecPartialSchurArnoldiMethod

    export BorderedArray

    # bordered linear problems
    export MatrixBLS, BorderingBLS, MatrixFreeBLS, LSFromBLS

    # nonlinear deflation
    export DeflationOperator, DeflatedProblem

    # predictors for continuation
    export Natural, PALC, Multiple, Secant, Bordered, DefCont, Polynomial, MoorePenrose, MoorePenroseLS, AutoSwitch

    # newton methods
    export NewtonPar, Newton, newton, newton_palc, newton_hopf, NonLinearSolution, NewtonConverged

    # continuation methods
    export ContinuationPar, ContResult, continuation, continuation!, continuation_fold, continuation_hopf, eigenvec, eigenvals, get_solx, get_solp, bifurcation_points, SpecialPoint

    # events
    export ContinuousEvent, DiscreteEvent, PairOfEvents, SetOfEvents, SaveAtEvent, FoldDetectEvent, BifDetectEvent

    # iterators for continuation
    export ContIterable, iterate, ContState, getsolution, getx, getp, getpreviousx, getpreviousp, gettangent, getpredictor, get_previous_solution

    # codim2 Fold continuation
    export FoldLinearSolverMinAug

    # codim2 Hopf continuation
    export HopfLinearSolverMinAug

    # normal form
    export get_normal_form, hopf_normal_form, predictor, normal_form

    # automatic bifurcation diagram
    export bifurcationdiagram, bifurcationdiagram!, Branch, BifDiagNode, get_branch, get_branches_from_BP, getbranches

    # Periodic orbit computation
    export generate_solution, getperiod, get_periodic_orbit, generate_ci_problem

    # Periodic orbit computation based on Trapeze method
    export Trapeze

    # Periodic orbit computation based on Shooting
    export Flow, Shooting, PoincareShooting, SectionPS, SectionSS

    # Periodic orbit computation based on Collocation
    export Collocation, COPBLS, COPLS

    # Floquet multipliers computation
    export FloquetQaD, FloquetColl, FloquetGEV

    # waves
    export TWModel
end
