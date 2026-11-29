# The next type is for holding the methods related to the vector field.
# Namely: the residual, its jacobian and higher differentials.
# It is not strictly necessary but proves useful for the current implementation.
abstract type AbstractBifurcationFunction end
# The next type is the abstract type for a bifurcation problem. It should implement
# the following methods. See below for a description.
#   - getparams(pb::AbstractBifurcationProblem) 
#   - getlens(pb::AbstractBifurcationProblem)
#   - record_from_solution(pb::AbstractBifurcationProblem)
#   - plot_solution(pb::AbstractBifurcationProblem)
#   - residual(pb::AbstractBifurcationProblem, x, p)
#   - jacobian(pb::AbstractBifurcationProblem, x, p)
#   - jacobian_adjoint(pb::AbstractBifurcationProblem, x, p)
#   - getdelta(pb::AbstractBifurcationProblem)
#   - dF(pb::AbstractBifurcationProblem, x, p, dx). This is the jvp. !! 🚧🚧 TODO change name for jvp 🚧🚧
#   - vjp(pb::AbstractBifurcationProblem, x, p, dx)
abstract type AbstractBifurcationProblem end
# The current ``implementation'' of this abstract type is based on the BifFunction (<: AbstractBifurcationFunction), see below.
# It provides all derivatives aka the Taylor jet. In practice, we factor the jet out
# of BifFunction because we rarely needs the Taylor jet except for very specific normal forms.
# The type definition of BifFunction would be very long otherwise if we had to parameterize all jets.
abstract type AbstractAllJetBifProblem <: AbstractBifurcationProblem end
abstract type AbstractDAEBifProblem <: AbstractAllJetBifProblem end
#━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# This is the abstract type for Minimally Augmented problems. See codimension two continuation.
abstract type AbstractMABifurcationProblem{T, Tjac} <: AbstractBifurcationProblem end
#━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
abstract type AbstractBoundaryValueProblem <: AbstractBifurcationProblem end
abstract type AbstractPeriodicOrbitProblem <: AbstractBoundaryValueProblem end
#####################################
# Periodic orbit computations by discretizing the time derivative (collocation, trapezoid)
abstract type AbstractPODifferentialProblem <: AbstractPeriodicOrbitProblem end
# finite differences is a sub-case of Differential discretization
abstract type AbstractPOFiniteDifferencesProblem <: AbstractPODifferentialProblem end
#####################################
# Periodic orbit computations by shooting method
abstract type AbstractPOShootingProblem <: AbstractPeriodicOrbitProblem end
abstract type AbstractPOPoincareShootingProblem <: AbstractPOShootingProblem end
#####################################
# wrapper problems for periodic orbits, basically making them a BifurcationProblem
# these problems are based on a AbstractPeriodicOrbitDiscretization
abstract type AbstractWrapperPeriodicOrbitProblem <: AbstractPeriodicOrbitProblem end
abstract type AbstractWrapperPOShootingProblem <: AbstractWrapperPeriodicOrbitProblem end
abstract type AbstractWrapperPODifferentialProblem <: AbstractWrapperPeriodicOrbitProblem end
abstract type AbstractWrapperPOFiniteDifferencesProblem <: AbstractWrapperPODifferentialProblem end
#━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
abstract type AbstractWaveProblem <: AbstractBifurcationProblem end
#━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
abstract type HasJetUserPassedTrait end
struct TraitUserPassed <: HasJetUserPassedTrait end
struct TraitNoUserPassed  <: HasJetUserPassedTrait end

has_dpF(::Type{T}) where T = isbits(T) ? TraitUserPassed() : TraitNoUserPassed()
#━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# const type to hold "all" types of optics. Note that we used to rely on `Setfield.jl` where optics were called lens. Hence, we still have some of the old terminology in the package (i.e. name lens instead of optic).
const OpticType = Union{Nothing, AllOpticTypes}

"""
Determine if the vector field is of the form `f!(out, z, p)`.
"""
function _isinplace(f)
    m = minimum(SciMLBase.numargs(f))
    if ~(1 < m < 4) 
        error("You have too many/few arguments in your vector field F. It should be of the form `F(x,p)` or `F!(x,p)`.")
    end
    return m == 3
end

# define the ϵ for finite differences
_getprecision(::Type{T}) where {T} = sqrt(eps(T))
_getprecision(x) = _getprecision(VI.scalartype(x))

"""
$(TYPEDEF)

Structure to hold the vector field and its derivatives. It should rarely be called directly. Also, in essence, it is very close to `SciMLBase.ODEFunction`.

# Internal fields

$(TYPEDFIELDS)

# Methods
- `residual(pb::BifFunction, x, p)` calls `pb.F(x,p)`
- `residual!(pb::BifFunction, o, x, p)` calls `pb.F(o, x, p)`
- `jacobian(pb::BifFunction, x, p)` calls `pb.J(x, p)`
- `dF(pb::BifFunction, x, p, dx)` calls `pb.dF(x, p, dx)`
- `R21(pb::BifFunction, x, p, dx1, dx2, dp1)` calls `pb.jet.R21(x, p, dx1, dx2, dp1)`. Same for the other jet functions.
- etc
"""
struct BifFunction{Tf, TFinp, Tdf, Tdfad, Tj, Tjad, TJinp, Td2f, Td2fc, Td3f, Td3fc, Tδ, Tjet} <: AbstractBifurcationFunction
    "Vector field. Function of type out-of-place `result = f(x, p)` or inplace `f(result, x, p)`. For type stability, the types of `x` and `result` should match"
    F::Tf
    "Same as F but inplace with signature F!(result, x, p)"
    F!::TFinp
    "Differential of `F` with respect to `x`, signature `dF(x,p,dx)`"
    dF::Tdf
    "Adjoint of the Differential of `F` with respect to `x`, signature `dFad(x,p,dx)`"
    dFad::Tdfad
    "Jacobian of `F` at `(x, p)`. It can assume three forms.
        1. Either `J` is a function and `J(x, p)` returns a `::AbstractMatrix`. In this case, the default arguments of `contparams::ContinuationPar` will make `continuation` work.
        2. Or `J` is a function and `J(x, p)` returns a function taking one argument `dx` and returning `dr` of the same type as `dx`. In our notation, `dr = J * dx`. In this case, the default parameters of `contparams::ContinuationPar` will not work and you have to use a Matrix Free linear solver, for example `GMRESIterativeSolvers`,
        3. Or `J` is a function and `J(x, p)` returns a variable `j` which can assume any type. Then, you must implement a linear solver `ls` as a composite type, subtype of `AbstractLinearSolver` which is called like `ls(j, rhs)` and which returns the solution of the jacobian linear system. See for example `examples/SH2d-fronts-cuda.jl`. This linear solver is passed to `NewtonPar(linsolver = ls)` which itself passed to `ContinuationPar`. Similarly, you have to implement an eigensolver `eig` as a composite type, subtype of `AbstractEigenSolver`."
    J::Tj
    "jacobian adjoint, it should be implemented in an efficient manner. For matrix-free methods, `transpose` is not readily available and the user must provide a dedicated method. In the case of sparse based jacobian, `Jᵗ` should not be passed as it is computed internally more efficiently, i.e. it avoids recomputing the jacobian as it would be if you pass `Jᵗ = (x, p) -> transpose(dF(x, p))`."
    Jᵗ::Tjad
    "Inplace jacobian"
    J!::TJinp
    "Second Differential of `F` with respect to `x`, signature `d2F(x,p,dx1,dx2)`"
    d2F::Td2f
    "Third Differential of `F` with respect to `x`, signature `d3F(x,p,dx1,dx2,dx3)`"
    d3F::Td3f
    "[internal] Second Differential of `F` with respect to `x` which accept complex vectors dxi"
    d2Fc::Td2fc
    "[internal] Third Differential of `F` with respect to `x` which accept complex vectors dxi"
    d3Fc::Td3fc
    "Whether the jacobian is auto-adjoint."
    isSymmetric::Bool
    "used internally to compute derivatives (with finite differences), for example for normal form computation and codim 2 continuation."
    δ::Tδ
    "optionally sets whether the function is inplace or not. You can use `in_bisection(state)` to inquire whether the current state is in bisection mode."
    inplace::Bool
    "jet of the vector field."
    jet::Tjet
end

# getters
is_symmetric(pb::BifFunction) = pb.isSymmetric
has_hessian(pb::BifFunction) = ~isnothing(pb.d2F)
has_adjoint(pb::BifFunction) = ~isnothing(pb.Jᵗ)
has_adjoint_MF(pb::BifFunction) = ~isnothing(pb.dFad)
isinplace(pb::BifFunction) = pb.inplace
getdelta(pb::BifFunction) = pb.δ

residual(pb::BifFunction, x, p) = pb.F(x, p)
function residual!(pb::BifFunction, o, x, p)
    pb.F!(o, x, p)
    return o
end
#####
jacobian(pb::BifFunction, x, p) = pb.J(x, p)

function jacobian(pb::BifFunction{Tf, TFinp, Tdf, Tdfad, Nothing}, x, p) where {Tf, TFinp, Tdf, Tdfad}
    ForwardDiff.jacobian(z -> pb.F(z, p), x)
end
#####
jacobian!(pb::BifFunction, J, x, p) = pb.J!(J, x, p)

function jacobian!(pb::BifFunction{Tf, TFinp, Tdf, Tdfad, Tj, Tjad, Nothing}, J, x, p) where {Tf, TFinp, Tdf, Tdfad, Tj, Tjad}
    J .= jacobian(pb, x, p)
end
#####
"""
$(SIGNATURES)

Return the adjoint `dx -> dFᵗ(x, p)⋅dx`. This is also called the vector jacobian product (VJP).
"""
jacobian_adjoint(pb::BifFunction, x, p) = pb.Jᵗ(x, p)
dFad(pb::BifFunction, x, p, dx) = pb.dFad(x, p, dx) #vpj change name!!
#####
dF(pb::BifFunction, x, p, dx) = pb.dF(x, p, dx) # 🚧🚧 TODO call it jvp ! 🚧🚧

function dF(pb::BifFunction{Tf, TFinp, Nothing}, x, p, dx) where {Tf, TFinp}
    ForwardDiff.derivative(t -> pb.F(x .+ t .* dx, p), zero(VI.scalartype(dx)))
end
#####
d2F(pb::BifFunction, x, p, dx1, dx2) = pb.d2F(x, p, dx1, dx2)

function d2F(pb::BifFunction{Tf, TFinp, Tdf, Tdfad, Tj, Tjad, TJinp, Nothing}, x, p, dx1, dx2) where {Tf, TFinp, Tdf, Tdfad, Tj, Tjad, TJinp}
    ForwardDiff.derivative(t -> dF(pb, x .+ t .* dx2, p, dx1), zero(VI.scalartype(dx1)))
end

function d2Fc(pb::BifFunction{Tf, TFinp, Tdf, Tdfad, Tj, Tjad, TJinp, Nothing}, x, p, dx1, dx2) where {Tf, TFinp, Tdf, Tdfad, Tj, Tjad, TJinp}
    dx1r = real.(dx1); dx2r = real.(dx2)
    dx1i = imag.(dx1); dx2i = imag.(dx2)
    return d2F(pb, x, p, dx1r, dx2r) .- 
           d2F(pb, x, p, dx1i, dx2i) .+ 
           im .* (d2F(pb, x, p, dx1r, dx2i) .+ 
                  d2F(pb, x, p, dx1i, dx2r))
end
#####
d3F(pb::BifFunction, x, p, dx1, dx2, dx3) = pb.d3F(x, p, dx1, dx2, dx3)

function d3F(pb::BifFunction{Tf, TFinp, Tdf, Tdfad, Tj, Tjad, TJinp, Td2f, Td2fc, Nothing}, x, p, dx1, dx2, dx3) where {Tf, TFinp, Tdf, Tdfad, Tj, Tjad, TJinp, Td2f, Td2fc}
    ForwardDiff.derivative(t -> d2F(pb, x .+ t .* dx3, p, dx1, dx2), zero(VI.scalartype(dx1)))
end
#####

const _type_jet  = vcat(:T01!, vec([ Symbol("T", i, j)  for i=0:3, j=1:7 if i+i<7]), :T40, :T50)
const _field_jet = vcat((:R01!) ,vec([Symbol('R', i, j) for i=0:3, j=1:7 if i+i<7]), :R40, :R50)

@eval begin
    """
    $(TYPEDEF)

    Structure to hold the jet of a vector field. It saves the different functions `Rᵢⱼ` which correspond to the following (i+j) linear form 

    Rᵢⱼ(x,p)(dx₁, ⋅⋅⋅, dxᵢ, dp₁, ⋅⋅⋅, dpⱼ)

    More precisely

    Rᵢⱼ(x,p) = dⁱₓdʲₚF(x, p)

    ## Note

    For now, we ask the user to pass an out-of-place formulation of the functions.

    # Internal fields

    $(TYPEDFIELDS)
    """
    @with_kw_noshow struct Jet{Tδ, $(_type_jet...)}
        δ::Tδ
        $(map(i -> :( $(_field_jet[i])::$(_type_jet[i]) = nothing ), 1:length(_type_jet))...)
    end
end

# getters for the jet
for Rij in _field_jet
    has_fname = Symbol(:has_, Rij)
    fname_trait = Symbol(:has_, Rij, :_trait)
    # empty R40/R50 fields use AutoDiff, other empty fields keep the FD fallback
    default_trait = Rij in (:R40, :R50) ? :(AutoDiff()) : :(FiniteDifferences())
    @eval begin
        $has_fname(::Nothing) = false
        $fname_trait(::Nothing) = $default_trait

        $has_fname(jet::Jet) = ~isnothing(jet.$(Rij))
        $has_fname(pb::BifFunction) = $has_fname(pb.jet)
        $fname_trait(pb::BifFunction) = $fname_trait(pb.jet)
        
        $has_fname(pb::AbstractAllJetBifProblem) = $has_fname(pb.VF)
        $fname_trait(pb::AbstractAllJetBifProblem) = $fname_trait(pb.VF)
    end

    @eval begin
        $fname_trait(jet::Jet) = if jet.$(Rij) == AutoDiff()
            AutoDiff()
        elseif jet.$(Rij) == FiniteDifferences()
            FiniteDifferences()
        elseif isnothing(jet.$(Rij))
            $default_trait
        else
            TraitUserPassed()
        end
        $(Rij)(jet::Jet, args...; kwargs...) = jet.$(Rij)(args...; kwargs...)
        @inline $(Rij)(::TraitUserPassed, pb::BifFunction, args...; kwargs...) = $(Rij)(pb.jet, args...; kwargs...)
        @inline $(Rij)(::TraitUserPassed, pb::AbstractAllJetBifProblem, args...; kwargs...) = $(Rij)(TraitUserPassed(), pb.VF, args...; kwargs...)
        @inline $(Rij)(pb::AbstractAllJetBifProblem, args...; kwargs...) = $(Rij)($fname_trait(pb.VF.jet), pb, args...; kwargs...)
    end
end

function Base.show(io::IO, jet::Jet; prefix = "")
    println(io, prefix * "┌─ Tayor jet [fields not shown are nothing]")
    for Rij in _field_jet
        rij = getproperty(jet, Rij)
        if ~isnothing(rij)
            println(io, "├─ " * String(Rij) * " = ", rij)
        end
    end
end

function R01!(::AutoDiff,
                prob::AbstractBifurcationProblem,
                dpF,
                x0,
                par,
                p::Number, res_f = nothing; δ = nothing)
    _copyto!(dpF, ForwardDiff.derivative(z -> residual(prob, x0, set(par, getlens(prob), z)), p))
end

function R01(::AutoDiff,
                prob::AbstractBifurcationProblem,
                x,
                par; δ = nothing)
    dFdp = VI.zerovector(x)
    R01!(AutoDiff(), prob, dFdp, x, par, _get(par, getlens(prob)))
    return dFdp
end

"""
$(SIGNATURES)

Inplace computation of the derivative of the residual `F` with respect to the
parameter axis `getlens(prob)`:

    dFdp .= ∂_p F(x, p) ≈ (F(x, p + δ) - F(x, p)) / δ

by forward finite differences with step `δ = getdelta(prob)`.

# Arguments
- `prob` bifurcation problem
- `dFdp` output vector, overwritten inplace. It must have the same layout as the residual `F(x, p)`, which may differ from that of `x`.
- `x` current solution
- `par` full set of parameters
- `p` current value of the parameter `getlens(prob)`

# Optional arguments
- `res_f` residual `F(x, p)` if already available (avoids one evaluation)
- `δ` finite difference step, `getdelta(prob)` by default
"""
function R01!(::FiniteDifferences,
                prob::AbstractBifurcationProblem,
                dFdp,
                x,
                par,
                p::Number, res_f = nothing; δ = getdelta(prob))
    # dFdp = (F(x, p + ϵ) - F(x, p)) / ϵ)
    ϵ = δ
    𝒯 = VI.scalartype(x)
    residual!(prob, dFdp, x, set(par, getlens(prob), p + ϵ)) #TODO with VI??
    if isnothing(res_f)
        res_f = residual(prob, x, set(par, getlens(prob), p))
    end
    dFdp = minus!!(dFdp, res_f)
    dFdp = VI.scale!(dFdp, one(𝒯) / ϵ)
end

function R01(::FiniteDifferences,
                prob::AbstractBifurcationProblem,
                x,
                par; δ = getdelta(prob))
    res_f = residual(prob, x, par)
    # dFdp lives in the residual space, whose layout may differ from the state x
    dFdp = VI.zerovector(res_f)
    R01!(FiniteDifferences(), prob, dFdp, x, par, _get(par, getlens(prob)), res_f; δ)
    return dFdp
end

function R02(::FiniteDifferences,
                prob::AbstractBifurcationProblem,
                x0,
                par; δ = getdelta(prob))
    lens = getlens(prob)
    p = _get(par, getlens(prob))
        (residual(prob, x0, set(par, lens, p + δ)) .- 
    2 .* residual(prob, x0, set(par, lens, p + 0)) .+
         residual(prob, x0, set(par, lens, p - δ))) ./ (δ^2)
end

function R02(::AutoDiff,
                prob::AbstractBifurcationProblem,
                x,
                par; δ = nothing)
    p = _get(par, getlens(prob))
    ∂(z -> residual(prob, x, set(par, getlens(prob), z)), Val(2))(p)
end

function R11(::FiniteDifferences,
                prob::AbstractBifurcationProblem,
                x0,
                par,
                dx; δ = getdelta(prob))
    lens = getlens(prob)
    p = _get(par, getlens(prob))
    (apply(jacobian(prob, x0, set(par, lens, p + δ)), dx) .- 
     apply(jacobian(prob, x0, set(par, lens, p - δ)), dx)) ./ (2δ)
end

function R11(::AutoDiff,
                prob::AbstractBifurcationProblem,
                x0,
                par,
                dx; δ = getdelta(prob))
    lens = getlens(prob)
    p = _get(par, getlens(prob))
    ForwardDiff.derivative(x -> apply(jacobian(prob, x0, set(par, lens, x)), dx), p)
end

function R40(::AutoDiff,
                prob::AbstractBifurcationProblem,
                x,
                par,
                dx1, dx2, dx3, dx4; δ = nothing)
    ForwardDiff.derivative(t -> d3F(prob, x .+ t .* dx4, par, dx1, dx2, dx3), zero(VI.scalartype(dx1)))
end

function R40(::FiniteDifferences,
                prob::AbstractBifurcationProblem,
                x,
                par,
                dx1, dx2, dx3, dx4; δ = getdelta(prob))
    ϵ = δ
    (d3F(prob, x .+ ϵ .* dx4, par, dx1, dx2, dx3) .-
     d3F(prob, x .- ϵ .* dx4, par, dx1, dx2, dx3)) ./ (2ϵ)
end

function R50(::AutoDiff,
                prob::AbstractBifurcationProblem,
                x,
                par,
                dx1, dx2, dx3, dx4, dx5; δ = nothing)
    ForwardDiff.derivative(t -> R40(prob, x .+ t .* dx5, par, dx1, dx2, dx3, dx4), zero(VI.scalartype(dx1)))
end

function R50(::FiniteDifferences,
                prob::AbstractBifurcationProblem,
                x,
                par,
                dx1, dx2, dx3, dx4, dx5; δ = getdelta(prob))
    ϵ = δ
    (R40(prob, x .+ ϵ .* dx5, par, dx1, dx2, dx3, dx4) .-
     R40(prob, x .- ϵ .* dx5, par, dx1, dx2, dx3, dx4)) ./ (2ϵ)
end

const _dict_doc_string_prob = Dict(
    :BifurcationProblem => "Generic case, the user has to set most options.", 
    :ODEBifProblem => """Specific to Ordinary Differential Equations  (ODE). The options are set accordingly.
    !!! tip "Continuation parameters"
        - `nev` is set automatically.
    🚧🚧 This is work in progress 🚧🚧.""", 
    :PDEBifProblem => "Specific to Partial Differential Equations   (PDE). The options are set accordingly.\n 🚧🚧 This is work in progress 🚧🚧.", 
)

@inline save_solution_default(x, p) = x
@inline restore_problem_default(prob, x, pars) = prob
@inline update_default(args...; kwargs...) = true
@inline record_sol_default(x, p; kwargs...) = norm(x)
plot_default(x, p; kwargs...) = nothing              # for Plots.jl
plot_default(ax, x, p; kwargs...) = nothing, nothing # for Makie.jl

# create specific problems where pretty much is available
for (op, at, kd) in (
                (:BifurcationProblem, nothing, nothing), # <: AbstractAllJetBifProblem
                (:ODEBifProblem, nothing, nothing), # <: AbstractAllJetBifProblem
                (:PDEBifProblem, nothing, nothing), # <: AbstractAllJetBifProblem

                (:FoldMAProblem, AbstractMABifurcationProblem, nothing),
                (:HopfMAProblem, AbstractMABifurcationProblem, nothing),
                (:PDMAProblem,   AbstractMABifurcationProblem, nothing),
                (:NSMAProblem,   AbstractMABifurcationProblem, nothing),
                (:BTMAProblem,   AbstractMABifurcationProblem, nothing),

                (:PeriodicOrbitFunctionalTrap, AbstractWrapperPOFiniteDifferencesProblem, :PeriodicOrbit),
                (:PeriodicOrbitFunctionalSh,   AbstractWrapperPOShootingProblem, :PeriodicOrbit),
                (:PeriodicOrbitFunctionalColl, AbstractWrapperPODifferentialProblem, :PeriodicOrbit),

                (:WrapTW, AbstractWaveProblem, :TravellingWave),
           )
    if op in (:BifurcationProblem, :ODEBifProblem, :PDEBifProblem)
        @eval begin
            """
            $(TYPEDEF)

            Structure to hold a bifurcation problem. $($(_dict_doc_string_prob[op]))

            # Methods

            - `re_make(pb; kwargs...)` modify a bifurcation problem
            - `getu0(pb)` calls `pb.u0`
            - `getparams(pb)` calls `pb.params`
            - `getlens(pb)` calls `pb.lens`
            - `getparam(pb)` calls `get(pb.params, pb.lens)`
            - `setparam(pb, p0)` calls `set(pb.params, pb.lens, p0)`
            - `record_from_solution(pb)` calls `pb.recordFromSolution`
            - `plot_solution(pb)` calls `pb.plotSolution`
            - `is_symmetric(pb)` calls `is_symmetric(pb.VF)`
            - `getdelta(prob)`

            # Constructors
            - `$($op)(F, u0, params, lens)` all derivatives are computed using ForwardDiff.
            - `$($op)(F, u0, params, lens; J, Jᵗ, d2F, d3F, kwargs...)` and `kwargs` are the fields above. You can pass your own jacobian with `J` (see [`BifFunction`](@ref) for description of the jacobian function) and jacobian adjoint with `Jᵗ`. For example, this can be used to provide finite differences based jacobian using `BifurcationKit.finite_differences`. You can also pass
                - `record_from_solution` see above
                - `plot_solution` see above
                - `issymmetric[=false]` whether the jacobian is symmetric, this remove the need of providing an adjoint
                - `jvp` jacobian-vector product, signature `jvp(x, p, dx)`
                - `vjp` vector-jacobian product (adjoint of jvp), signature `vjp(x, p,dx)`
                - `d2F` second Differential of `F` with respect to `x`, signature `d2F(x, p, dx1, dx2)`
                - `d3F` third Differential of `F` with respect to `x`, signature `d3F(x, p, dx1, dx2, dx3)`
                - `save_solution` specify a particular way to record solution which are written in `br.sol`. This can be useful in very particular situations and we recommend using `record_from_solution` instead. For example, it is used internally to record the mesh in the collocation method because this mesh can be modified.
                - `restore_problem!` function used to restore the problem to the state it had at a saved solution, signature `restore_problem!(prob, x_saved, pars)`
                - `update!` function used to update the problem after each continuation step, signature `update!(prob, iter, state)`

            # Internal fields
            $(TYPEDFIELDS)
            """
            struct $op{Tvf, Tu, Tp, Tl <: AllOpticTypes, Tplot, Trec, Tgets, Trestore, Tupdate} <: AbstractAllJetBifProblem
                "Vector field, typically a [`BifFunction`](@ref)."
                VF::Tvf
                "Initial guess."
                u0::Tu
                "Parameters."
                params::Tp
                "Typically a `Accessors.PropertyLens`. It specifies which parameter axis among `params` is used for continuation. For example, if `par = (α = 1.0, β = 1.78)`, we can perform continuation w.r.t. `α` by using `lens = (@optic _.α)`. If you have an array `par = [1.0, 2.0]` and want to perform continuation w.r.t. the first variable, you can use `lens = (@optic _[1])` or pass directly `lens = 1`. For more information, we refer to `Accessors.jl`."
                lens::Tl
                "user function to plot solutions during continuation. Signature: `plot_solution(x, p; kwargs...)` for `Plot.jl` and `plot_solution(ax, x, p; ax1 = nothing, kwargs...)` for the `Makie.jl`."
                plotSolution::Tplot
                "`record_from_solution = (x, p; k...) -> norm(x)` function used to record a few indicators about the solution. It could be `norm` or `(x, p; k...) -> x[1]`. This is also useful when saving several huge vectors is not possible for memory reasons (for example on GPU). This function can return pretty much everything but you should keep it small. For example, you can do `(x, p; k...) -> (x1 = x[1], x2 = x[2], nrm = norm(x))` or simply `(x, p; k...) -> (sum(x), 1)` or `(x, p; k...) -> [x[1], x[2]]`. This will be stored in `contres.branch` where `contres::AbstractBranchResult` is the continuation curve of the bifurcation problem. Finally, the first component is used for plotting in the continuation curve."
                recordFromSolution::Trec
                "Function to save the full solution on the branch. Some problem are updated during computation (like periodic orbit functional with adaptive mesh) and this function allows to save the state of the problem along with the solution itself. Note that this should allocate the output (i.e. not as a view). Signature: `save_solution(x, p)`. Defaults to `save_solution_default(x, p) = x`. The saved solution can be retrieved back using `saved_solution` with signature `saved_solution(x_saved)`. See the field `restore_problem!` to restore the problem to the state it was at `x_saved`"
                save_solution::Tgets
                "Function to restore the problem to the state it had when a saved solution was recorded. Signature: `restore_problem!(prob, x_saved, pars)`. Defaults to `restore_problem_default(prob, x_saved, pars) = prob`."
                restore_problem!::Trestore
                "Function to update the problem after each continuation step. Defaults to `update_default`. It has signature `update!(prob, iter, state)` where `prob` is the current bifurcation problem, `iter::ContIterable` the current iterable and `state::ContState` the current state of the continuation. It should return `true` if the update was successful and `false` otherwise. The continuation will stop if `false` is returned. This type of function is useful for example to update the problem internals like meshes, preconditioners, etc. Note that you can extract the type of continuation from `iter` (for example `FoldCont`) and thus modify the method `update!` accordingly."
                update!::Tupdate
            end

            _getvectortype(::$op{Tvf, Tu}) where {Tvf, Tu} = Tu
            plot_solution(prob::$op) = prob.plotSolution
            record_from_solution(prob::$op, x, p; k...) = prob.recordFromSolution(x, p; k...)
            save_solution(prob::$op, x, p) = prob.save_solution(x, p)
            restore_problem!(prob::$op, x, pars) = prob.restore_problem!(prob, x, pars)
            @inline update!(prob::$op, args...; kwargs...) = prob.update!(args...; kwargs...)
        end
    elseif op in (:FoldMAProblem, :HopfMAProblem, :PDMAProblem, :NSMAProblem, :BTMAProblem)
        @eval begin
            """
            $(TYPEDEF)

            Problem wrap of a functional. It is not meant to be used directly albeit perhaps by advanced users.

            $(TYPEDFIELDS)
            """
            struct $op{Tprob, Tjac, Tu0, Tl <: OpticType, Tplot, Trecord} <: $at{Tprob, Tjac}
                prob::Tprob
                jacobian::Tjac
                u0::Tu0
                lens::Tl # Cannot be removed, it is distinct from getlens(disc)
                plotSolution::Tplot
                recordFromSolution::Trecord
            end

            _getvectortype(::$op{Tprob, Tjac, Tu0}) where {Tprob, Tjac, Tu0} = Tu0
            isinplace(pb::$op) = isinplace(get_formulation(pb))
            @inline getparams(prob::$op) = getparams(get_formulation(prob))
            # dummy constructor
            $op(prob, lens = getlens(prob)) = $op(prob, nothing, nothing, lens, nothing, nothing)
        end
    else
        @eval begin #PeriodicOrbitFunctionalTrap, PeriodicOrbitFunctionalSh, PeriodicOrbitFunctionalColl, WrapTW
        # we could have defined a single type PeriodicOrbitFunctional and dispatch on
        # PeriodicOrbitFunctional{Tprob} but that would complicate a bit the methods
            """
            $(TYPEDEF)

            Problem wrap of a functional based on a discretization. It is not meant to be used directly albeit perhaps by advanced users.

            !!! danger "Parameters et optic"
                The discretization must implement `getparams` and `getlens`.

            $(TYPEDFIELDS)
            """
            struct $op{Tdisc, Tjac, Tu0, Tplot, Trecord} <: $at
                disc::Tdisc
                jacobian::Tjac
                u0::Tu0
                plotSolution::Tplot
                recordFromSolution::Trecord
            end

            _getvectortype(::$op{Tdisc, Tjac, Tu0}) where {Tdisc, Tjac, Tu0} = Tu0
            # dummy constructor
            $op(disc, lens = getlens(disc)) = $op(disc, nothing, nothing, nothing, nothing)
            @inline getparams(pb::$op) = getparams(get_discretization(pb))
            @inline getlens(pb::$op) = getlens(get_discretization(pb))
            @inline get_discretization(pb::$op) = pb.disc
            @inline isinplace(pb::$op) = isinplace(get_discretization(pb))
            residual(pb::$op, x, p) = residual($kd(get_discretization(pb)), x, p)
            residual!(pb::$op, o, x, p) = residual!($kd(get_discretization(pb)), o, x, p)
            @inline getdelta(pb::$op) = getdelta(get_discretization(pb))
        end
    end

    # forward getters
    if op in (:BifurcationProblem, :ODEBifProblem, :PDEBifProblem)
        @eval begin
            """
            ($SIGNATURES)

            Constructor for a bifurcation problem.
            
            ## Optional argument
            - `R01` correspond to the computation of dₚF. Can be `AutoDiff(), FiniteDifferences()` or a function `dpF(x,par,p)`
            - `R40`, `R50` correspond to the computation of the fourth and fifth derivatives of `F` with respect to `x`. Can be `AutoDiff(), FiniteDifferences()` or a function. They default to `AutoDiff()`.
            """
            function $op(_F, u0, parms, lens = (@optic _);
                         jvp = nothing,
                         vjp = nothing,
                         J = nothing,
                         J! = nothing,
                         Jᵗ = nothing,
                         d2F = nothing,
                         d2Fc = nothing,
                         d3F = nothing,
                         d3Fc = nothing,
                         issymmetric::Bool = false,
                         record_from_solution = record_sol_default,
                         plot_solution = plot_default,
                         delta = _getprecision(u0),
                         save_solution = save_solution_default,
                         inplace::Union{Nothing, Bool} = nothing,
                         restore_problem! = restore_problem_default,
                         update! = update_default,
                         R01 = AutoDiff(),
                         R02 = AutoDiff(),
                         R11 = FiniteDifferences(),
                         R40 = AutoDiff(),
                         R50 = AutoDiff(),
                         kwargs_jet...)
                @assert lens isa Int || lens isa AllOpticTypes
                inplace = something(inplace, _isinplace(_F))
                new_lens = lens isa Int ? (@optic _[lens]) : lens
                if _get(parms, new_lens) isa Int
                    @warn "You passed the parameter value $(_get(parms, new_lens)) for the optic `$new_lens` which is an integer. This may error. Please use a float."
                end
                Foop = if inplace
                    # promote_type useful for R01 and R11
                    (x, p) -> _F(similar(x, promote_type(VI.scalartype(x), typeof(_get(p, new_lens)))), x, p)
                else
                    _F
                end

                Finp = if inplace
                    _F
                else
                    (o, x, p) -> _copyto!(o, _F(x, p))
                end

                J! = if isnothing(J!) && u0 isa AbstractArray
                    nothing 
                else
                    J!
                end

                # type unstable but simplifies the types a lot
                jet = Jet(;δ = delta, R01 , R02, R11, R40, R50, kwargs_jet...)
                vf = BifFunction(Foop,
                                Finp,
                                jvp,
                                vjp,
                                J,
                                Jᵗ,
                                J!,
                                d2F,
                                d3F,
                                d2Fc,
                                d3Fc,
                                issymmetric,
                                delta,
                                inplace,
                                jet)
                return $op(vf,
                            u0,
                            parms,
                            new_lens,
                            plot_solution,
                            record_from_solution,
                            save_solution,
                            restore_problem!,
                            update!)
            end
        end
    end
end

# getters for AbstractBifurcationProblem
restore_problem!(prob::AbstractBifurcationProblem, x, pars) = prob
getu0(pb::AbstractBifurcationProblem) = pb.u0
"""
$(TYPEDSIGNATURES)

Return the parameters of the bifurcation problem.
"""
@inline getparams(pb::AbstractBifurcationProblem) = pb.params
@inline getlens(pb::AbstractBifurcationProblem) = pb.lens
getparam(pb::AbstractBifurcationProblem) = _get(getparams(pb), getlens(pb))
setparam(pb::AbstractBifurcationProblem, p0) = set(getparams(pb), getlens(pb), p0)
record_from_solution(pb::AbstractBifurcationProblem) = pb.recordFromSolution
plot_solution(pb::AbstractBifurcationProblem) = pb.plotSolution

getmassmatrix(::AbstractBifurcationProblem, x, p) = IdentityOperator() # for Hopf continuation
apply_mass_matrix(::AbstractBifurcationProblem, x, p, dx) = dx
has_massmatrix_adjoint(::AbstractBifurcationProblem) = false
getmassmatrix_adjoint(prob::AbstractBifurcationProblem, x, p) = adjoint(getmassmatrix(prob, x, p))
is_mass_matrix_constant(::AbstractBifurcationProblem) = true
has_trivial_mass_mastrix(::AbstractBifurcationProblem) = true

# specific to AbstractAllJetBifProblem
isinplace(pb::AbstractAllJetBifProblem) = isinplace(pb.VF)
is_symmetric(pb::AbstractAllJetBifProblem) = is_symmetric(pb.VF)
residual(pb::AbstractAllJetBifProblem, x, p) = residual(pb.VF, x, p)
residual!(pb::AbstractAllJetBifProblem, o, x, p) = residual!(pb.VF, o, x, p)
jacobian(pb::AbstractAllJetBifProblem, x, p) = jacobian(pb.VF, x, p)
jacobian!(pb::AbstractAllJetBifProblem, J, x, p) = jacobian!(pb.VF, J, x, p)
jacobian_adjoint(pb::AbstractAllJetBifProblem, x, p) = jacobian_adjoint(pb.VF, x, p)
dF(pb::AbstractAllJetBifProblem, x, p, dx) = dF(pb.VF, x, p, dx)
d2F(pb::AbstractAllJetBifProblem, x, p, dx1, dx2) = d2F(pb.VF, x, p, dx1, dx2)
d2Fc(pb::AbstractAllJetBifProblem, x, p, dx1, dx2) = d2Fc(pb.VF, x, p, dx1, dx2)
d3F(pb::AbstractAllJetBifProblem, x, p, dx1, dx2, dx3) = d3F(pb.VF, x, p, dx1, dx2, dx3)
d3Fc(pb::AbstractAllJetBifProblem, x, p, dx1, dx2, dx3) = d3Fc(pb.VF, x, p, dx1, dx2, dx3)
has_hessian(pb::AbstractAllJetBifProblem) = has_hessian(pb.VF)
has_adjoint(pb::AbstractAllJetBifProblem) = has_adjoint(pb.VF)
has_adjoint_MF(pb::AbstractAllJetBifProblem) = has_adjoint_MF(pb.VF)
getdelta(pb::AbstractAllJetBifProblem) = getdelta(pb.VF)

function apply_jacobian(pb::AbstractBifurcationProblem, x, par, dx, transpose_jac = false)
    if is_symmetric(pb)
        # return apply(pb.J(x, par), dx)
        return dF(pb, x, par, dx)
    else
        if transpose_jac == false
            # return apply(pb.J(x, par), dx)
            return dF(pb, x, par, dx)
        else
            if has_adjoint(pb)
                return apply(jacobian_adjoint(pb, x, par), dx)
            else
                return apply(transpose(jacobian(pb, x, par)), dx)
            end
        end
    end
end
#━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
"""
$(SIGNATURES)

This function changes the fields of a problem `::AbstractBifurcationProblem`. For example, you can change the initial condition by doing

```
re_make(prob; u0 = new_u0)
```
"""
function re_make(prob::AbstractBifurcationProblem;
                u0 = prob.u0,
                params = prob.params,
                lens::AllOpticTypes = prob.lens,
                record_from_solution = prob.recordFromSolution,
                plot_solution = prob.plotSolution,
                J = missing,
                Jᵗ = missing,
                d2F = missing,
                d3F = missing)
    new_prob = setproperties(prob; u0, params, lens, recordFromSolution = record_from_solution, plotSolution = plot_solution)
    if ~ismissing(J)
        @reset new_prob.VF.J = J
    end
    if ~ismissing(Jᵗ)
        @reset new_prob.VF.Jᵗ = Jᵗ
    end
    if ~ismissing(d2F)
        @reset new_prob.VF.d2F = d2F
    end
    if ~ismissing(d3F)
        @reset new_prob.VF.d3F = d3F
    end
    return new_prob
end

function re_make(prob::AbstractMABifurcationProblem;
                u0 = prob.u0,
                params = getparams(prob),
                plot_solution = plot_solution(prob)
                )
    disc = re_make(get_formulation(prob); params)
    new_prob = setproperties(prob; prob = disc, u0, plotSolution = plot_solution)
end

function re_make(prob::Union{AbstractWaveProblem, AbstractWrapperPeriodicOrbitProblem};
                u0 = prob.u0,
                params = getparams(prob),
                record_from_solution = prob.recordFromSolution,
                plot_solution = plot_solution(prob)
                )
    disc = re_make(get_discretization(prob); params)
    new_prob = setproperties(prob; disc, u0, plotSolution = plot_solution, recordFromSolution = record_from_solution)
end
#━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# simple trait for dispatching on user passed functions
struct NoUserPassedFunction end
struct UserPassedFunction end
user_passed_function(f) = UserPassedFunction()
user_passed_function(::Nothing) = NoUserPassedFunction()
########
for op in (:PeriodicOrbitFunctionalTrap, :PeriodicOrbitFunctionalSh, :PeriodicOrbitFunctionalColl, :WrapTW)
    @eval begin
        function Base.show(io::IO, wrap::$op)
            printstyled(io, "Problem wrap of\n", bold = true)
            show(io, get_discretization(wrap))
        end
    end
end
########
@inline get_formulation(𝐏𝐛::AbstractMABifurcationProblem) = 𝐏𝐛.prob

for (op, txt) in ((:NSMAProblem, "NS"), (:PDMAProblem, "PD"))
    @eval begin
        function Base.show(io::IO, 𝐏𝐛::$op)
            printstyled(io, "Problem wrap for curve of " * $txt * " of periodic orbits.\n", bold = true)
            println("Based on the formulation:")
            show(io, get_formulation(𝐏𝐛).prob_vf)
        end
    end
end
########
function Base.show(io::IO, prob::AbstractBifurcationProblem; prefix = "")
    color = :cyan; bold = true
    print(io, prefix * "┌─ Bifurcation problem with uType ")
    printstyled(io, _getvectortype(prob); color, bold)
    print(io, "\n" * prefix * "├─ Inplace: ")
    printstyled(io, isinplace(prob); color, bold)
    print(io, "\n" * prefix * "├─ Dimension: ")
    printstyled(io, length(getu0(prob)); color, bold)
    print(io, "\n" * prefix * "├─ Symmetric: ")
    printstyled(io, is_symmetric(prob); color, bold)
    print(io, "\n" * prefix * "└─ Parameter: ")
    printstyled(io, get_lens_symbol(getlens(prob)); color, bold)
end
#━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# the following structs are a machinery to extend multilinear mapping from Real valued to Complex valued Arrays
# this is done so as to use AD (ForwardDiff.jl,...) to provide the differentials which only works on reals (usually).
"""
$(TYPEDEF)

This structure wraps a linear map to allow evaluation on Complex arguments. This is especially useful when these maps are produced by ForwardDiff.jl.
"""
struct LinearMap{Tm}
    bl::Tm
end

function (R1::LinearMap)(dx1)
    dx1r = real.(dx1); dx1i = imag.(dx1)
    return R1(dx1r) .+ im .* R1(dx1i)
end
(b::LinearMap)(dx1::T) where {T <: AbstractArray{<: Real}} = b.bl(dx1)

"""
$(TYPEDEF)

This structure wraps a bilinear map to allow evaluation on Complex arguments. This is especially useful when these maps are produced by ForwardDiff.jl.
"""
struct BilinearMap{Tm}
    bl::Tm
end

function (R2::BilinearMap)(dx1, dx2)
    dx1r = real.(dx1); dx2r = real.(dx2)
    dx1i = imag.(dx1); dx2i = imag.(dx2)
    return R2(dx1r, dx2r) .- R2(dx1i, dx2i) .+ im .* (R2(dx1r, dx2i) .+ R2(dx1i, dx2r))
end
(b::BilinearMap)(dx1::T, dx2::T) where {T <: AbstractArray{<: Real}} = b.bl(dx1, dx2)

"""
$(TYPEDEF)

This structure wraps a trilinear map to allow evaluation on Complex arguments. This is especially useful when these maps are produced by ForwardDiff.jl.
"""
struct TrilinearMap{Tm}
    tl::Tm
end

function (R3::TrilinearMap)(dx1, dx2, dx3)
    dx1r = real.(dx1); dx2r = real.(dx2); dx3r = real.(dx3)
    dx1i = imag.(dx1); dx2i = imag.(dx2); dx3i = imag.(dx3)
    outr =  R3(dx1r, dx2r, dx3r) .- R3(dx1r, dx2i, dx3i) .-
            R3(dx1i, dx2r, dx3i) .- R3(dx1i, dx2i, dx3r)
    outi =  R3(dx1r, dx2r, dx3i) .+ R3(dx1r, dx2i, dx3r) .+
            R3(dx1i, dx2r, dx3r) .- R3(dx1i, dx2i, dx3i)
    return Complex.(outr, outi)
end

(b::TrilinearMap)(dx1::T, dx2::T, dx3::T) where {T <: AbstractArray{<: Real}} = b.tl(dx1, dx2, dx3)
#━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
for op in (
        :RecordForFold,
        :RecordForHopf,
        :RecordForPeriodicOrbits,
        :RecordForNS,
        :RecordForPD,
        :RecordForTW, # travelling waves
        )
    @eval begin
        """
        $(TYPEDEF)

        [Internal] Structure to hold the record functions for chained bifurcation problems.

        ## Internal fields

        $(TYPEDFIELDS)
        """
        struct $op{T1, T2}
            "User passed record function for the vector field as a kwargs say for periodic orbits computation from a Hopf bifurcation point."
            user_record_from_solution::T1
            "Initial (upper most) record solution, usually associated with a BifurcationProblem."
            vf_record_from_solution::T2
        end
        (fr::$op)(x, p; kwargs...) = fr.user_record_from_solution(x, p; kwargs...)
        (fr::$op{Nothing})(x, p; kwargs...) = fr.vf_record_from_solution(x, p; kwargs...)
        (fr::$op{Nothing, Nothing})(x, p; kwargs...) = (norm(x))
        $op(u::$op, vf) = u # constructor, do not iterate the same structure
    end
end

