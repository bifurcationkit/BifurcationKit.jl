import FastGaussQuadrature

"""
    cache = MeshCollocationCache(Ntst::Int, m::Int, Ty = Float64)

Structure to hold the cache for the collocation method. More precisely, it starts from a partition of [0, 1] based on the mesh points:

    0 = τ₁ < τ₂ < ... < τₙₜₛₜ₊₁ = 1

On each mesh interval [τⱼ, τⱼ₊₁] mapped to [-1, 1], a Legendre polynomial of degree m is formed.

# Internal fields
$(TYPEDFIELDS)

# Constructor

    MeshCollocationCache(Ntst::Int, m::Int, 𝒯 = Float64)

- `Ntst` number of intervals of the coarse mesh.
- `m` degree of the collocation polynomials.
- `𝒯` type of the time variable.
"""
struct MeshCollocationCache{𝒯}
    "Coarse mesh size."
    Ntst::Int
    "Collocation degree, usually named `m`."
    degree::Int
    "Lagrange matrix."
    lagrange_vals::Matrix{𝒯}
    "Lagrange matrix for derivative."
    lagrange_∂::Matrix{𝒯}
    "Gauss nodes."
    gauss_nodes::Vector{𝒯}
    "Gauss weights. Useful to compute integrals."
    gauss_weight::Vector{𝒯}
    "Values of the coarse mesh, named τj. This can be adapted."
    τs::Vector{𝒯}
    "Values of collocation points, named σj. These are fixed."
    σs::Vector{𝒯}
    "Full mesh containing both the coarse mesh and the collocation points."
    full_mesh::Vector{𝒯}
end

function MeshCollocationCache(Ntst::Int, m::Int, 𝒯 = Float64)
    τs = LinRange{𝒯}( 0, 1, Ntst + 1) |> collect
    σs = LinRange{𝒯}(-1, 1, m + 1) |> collect
    L, ∂L, zg, wg = compute_legendre_matrices(σs)
    cache = MeshCollocationCache{𝒯}(Ntst, m, L, ∂L, zg, wg, τs, σs, zeros(𝒯, n_mesh_pts(m, Ntst)))
    # save the mesh where we removed redundant timing
    cache.full_mesh .= get_times(cache)
    return cache
end

@inline Base.eltype(::MeshCollocationCache{𝒯}) where {𝒯} = 𝒯
@inline Base.size(cache::MeshCollocationCache) = (cache.degree, cache.Ntst)
@inline get_Ls(cache::MeshCollocationCache) = (cache.lagrange_vals, cache.lagrange_∂)
@inline getmesh(cache::MeshCollocationCache) = cache.τs
@inline get_mesh_coll(cache::MeshCollocationCache) = cache.σs
@inline get_full_mesh(cache::MeshCollocationCache) = cache.full_mesh
@inline get_gauss_nodes(cache::MeshCollocationCache) = cache.gauss_nodes
@inline get_gauss_weight(cache::MeshCollocationCache) = cache.gauss_weight
get_max_time_step(cache::MeshCollocationCache) = maximum(diff(getmesh(cache)))
@inline _τj(σ, τⱼ₊₁, τⱼ) = τⱼ + (1 + σ)/2 * (τⱼ₊₁ - τⱼ) # for σ ∈ [-1, 1], τj ∈ [τⱼ, τs[j+1]]
@inline τj(σ, τs, j) = _τj(σ, τs[j+1], τs[j])
"Get the `σ` corresponding to `τ` in the interval (τs[j], τs[j+1])"
@inline σj(τ, τs, j) = (2*τ - τs[j] - τs[j + 1])/(τs[j + 1] - τs[j]) # for τ ∈ [τs[j], τs[j+1]], σj ∈ [-1, 1]

"""
$(TYPEDSIGNATURES)

Evaluate Lagrange polynomial at `x`.
"""
function lagrange(i::Int, x, z)
    nz = length(z)
    l = one(z[1])
    for k in 1:(i-1)
        l = l * (x - z[k]) / (z[i] - z[k])
    end
    for k in (i+1):nz
        l = l * (x - z[k]) / (z[i] - z[k])
    end
    return l
end

dlagrange(i, x, z) = ForwardDiff.derivative(x -> lagrange(i, x, z), x)

# should accept a range, ie σs = LinRange(-1, 1, m + 1)
function compute_legendre_matrices(σs::AbstractVector{𝒯}) where {𝒯}
    m = length(σs) - 1
    zg, wg = FastGaussQuadrature.gausslegendre(m)
    @assert length(zg) == m
    L  = zeros(𝒯, m + 1, m)
    ∂L = zeros(𝒯, m + 1, m)
    for j in 1:m+1
        for (i,z) in pairs(zg)
             L[j, i] =  lagrange(j, z, σs)
            ∂L[j, i] = dlagrange(j, z, σs)
        end
    end
    return (;L, ∂L, zg, wg)
end

"""
$(TYPEDSIGNATURES)

Return the times at which the problem is evaluated.

!!! danger "This is a bit tricky"
    In order to remove the obvious continuity conditions at the coarse mesh border, we form the mesh by evaluating `_τj(σs[l], τs[j+1], τs[j])` for `l=2:m+1`. The only point not present is then `t=0` which is added to the list.
"""
function get_times(cache::MeshCollocationCache{𝒯}) where {𝒯}
    m, Ntst = size(cache)
    tsvec = zeros(𝒯, n_mesh_pts(m, Ntst))
    τs = cache.τs
    σs = cache.σs
    ind = 2
    @inbounds for j in 1:Ntst
        for l in 2:m+1
            t = _τj(σs[l], τs[j+1], τs[j])
            tsvec[ind] = t
            ind += 1
        end
    end
    return tsvec
end

function update_mesh!(cache::MeshCollocationCache, τs)
    cache.τs .= τs
    cache.full_mesh .= get_times(cache)
end
#━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
"""
Cache to remove allocations from Collocation
"""
struct POCollCache{𝒯}
    gj::DiffCache{Matrix{𝒯},  Vector{𝒯}}
    gi::DiffCache{Matrix{𝒯},  Vector{𝒯}}
    ∂gj::DiffCache{Matrix{𝒯}, Vector{𝒯}}
    uj::DiffCache{Matrix{𝒯},  Vector{𝒯}}
    vj::DiffCache{Matrix{𝒯},  Vector{𝒯}}
    tmp::DiffCache{Vector{𝒯}, Vector{𝒯}}
    ∇phase::Vector{𝒯}
    In::Matrix{Bool}
end

"""
$(TYPEDSIGNATURES)

[Internal] In case `save_mem = true`, we do not allocate the identity matrix. Indeed think about `n = 100_000`.
"""
function POCollCache(𝒯::Type, Ntst::Int, n::Int, m::Int, save_mem = false)
    gj  = DiffCache(zeros(𝒯, n, m))
    gi  = DiffCache(zeros(𝒯, n, m))
    ∂gj = DiffCache(zeros(𝒯, n, m))
    uj  = DiffCache(zeros(𝒯, n, m + 1))
    vj  = DiffCache(zeros(𝒯, n, m + 1))
    tmp = DiffCache(zeros(𝒯, n))
    ∇phase = zeros(𝒯, n * n_mesh_pts(m, Ntst))
    In = Array(LA.I(save_mem ? 1 : n))
    return POCollCache(gj, gi, ∂gj, uj, vj, tmp, ∇phase, In)
end
#━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
const _pocoll_jacobian_types = (AutoDiffDense(),
                                DenseAnalytical(),
                                FullSparse(),
                                DenseAnalyticalInplace(),
                                FullSparseInplace(),
                                AutoDiffMF())

"""
$(TYPEDEF)

This composite type implements an orthogonal collocation (at Gauss points) method of piecewise polynomials to locate periodic orbits / BVP. More details (maths, notations, linear systems) can be found [online](https://bifurcationkit.github.io/BifurcationKitDocs.jl/dev/periodicOrbitCollocation/).

# Internal fields

$(TYPEDFIELDS)

# Methods

Here are some useful methods you can apply to `coll::Collocation`:

- `length(coll)` gives the total number of unknowns.
- `size(coll)` returns the triplet `(N, m, Ntst)`.
- `getmesh(coll)` returns the mesh `0 = τ₁ < ... < τₙₜₛₜ₊₁ = 1`. This is useful because this mesh is bound to vary during automatic mesh adaptation.
- `get_mesh_coll(coll)` returns the (static) mesh `-1 = σ₁ < ... < σₘ₊₁ = 1`.
- `get_times(coll)` returns the vector of times (length `1 + m * Ntst`) at which the collocation is applied.
- `generate_solution(coll, orbit, period)` generates a guess from a function `t -> orbit(t)` which approximates the periodic orbit.
- `POInterpolation(coll, x)` returns a function interpolating the solution `x` using a piecewise polynomial function.
- `getperiod(coll, po, p)` returns the period of the periodic orbit `po`.

# Orbit guess
An orbit guess `orbitguess` must be of size 1 + N * (1 + m * Ntst) where N is the number of unknowns in the state space and `orbitguess[end]` is an estimate of the period `T` of the limit cycle.

`Collocation` is a discretization, not a functional. You can evaluate the residual `G` and its jacobian on an orbit guess using `po_residual(coll, orbitguess, p)`, `po_residual!(coll, out, orbitguess, p)` and `po_analytical_jacobian(coll, orbitguess, p)`.

Note that you can generate this guess from a function using `generate_solution` or `generate_ci_problem`.

# Jacobian

Specify the choice of the jacobian (and linear algorithm), `jacobian` must belong to `$_pocoll_jacobian_types`.\n\nThis is used to
  select a way of inverting the jacobian dG of the functional G. See website for more information.

# Mesh adaptation

Mesh adaptation is activated by setting `meshadapt = true`. It then modifies the mesh, i.e. the distribution of the `Ntst` intervals over `[0, 1]`, so as to equilibrate an estimate of the discretization error along the orbit. More precisely, it is performed every `update_section_every_step` continuation steps after a successful Newton convergence (and not during bisection).

At each adaptation, the local error is estimated from the jump of the `m`-th derivative of the polynomial interpolating the orbit, which stands in for the `(m + 1)`-th derivative of the true solution. From this, a monitor function `ϕ` is built and a new mesh is computed by equipartition of `∫ϕ`, i.e. the intervals are redistributed so that each of them carries the same amount of error.

The new mesh is enforced to satisfy `max(hᵢ) / min(hᵢ) ≤ K`, where `hᵢ` denotes the time steps; this bound is set through the parameter `K`. Set `verbose_mesh_adapt = true` to print information about the new mesh and the monitor function at each adaptation.

Note that mesh adaptation modifies `getmesh(coll)` in place. The mesh is stored in the solutions saved along the branch (see `POSavedSolutionAndState`), so that it can be restored, e.g. when starting a new branch from a bifurcation point.

# Constructors
- `Collocation(Ntst::Int, m::Int; kwargs)` creates an empty functional with `Ntst` and `m`.

# Functional
 A functional, hereby called `G`, encodes this problem. `Collocation` is a discretization of `G`; it is wrapped into the functional `PeriodicOrbit(coll)`. The following methods are available on this functional

- `residual(PeriodicOrbit(coll), orbitguess, p)` evaluates the functional G on `orbitguess`
- `residual!(PeriodicOrbit(coll), out, orbitguess, p)` evaluates the functional G on `orbitguess`
- `jacobian(probPO, orbitguess, p)` evaluates the jacobian dG of the functional G on `orbitguess`, where `probPO = PeriodicOrbitFunctionalColl(coll)` is the wrapped problem.
"""
@with_kw_noshow struct Collocation{Tprob <: Union{Nothing, AbstractBifurcationProblem}, Tjac <: AbstractJacobianType, 𝒯, Tsection, Tmass} <: AbstractDifferentialDiscretization
    "Bifurcation problem."
    prob_vf::Tprob = nothing

    "Phase constraint section."
    section::Tsection = SectionCollocation(nothing, nothing)

    "Dimension of the state space."
    N::Int = 0

    "Whether the vector field is autonomous, i.e. does not depend explicitly on time."
    isautonomous::Bool = true

    "Mass matrix to handle differential-algebraic (DAE) problems. Defaults to `nothing` for standard ODE problems."
    massmatrix::Tmass = nothing

    "Update the section every `update_section_every_step` step during continuation."
    update_section_every_step::UInt = 1

    "Describes the type of jacobian used in Newton/PALC/etc iterations. See below for more information."
    jacobian::Tjac = DenseAnalytical()

    "Cache for collocation. See docs of `MeshCollocationCache`."
    mesh_cache::MeshCollocationCache{𝒯}

    "Cache for allocation free computations. See docs of `POCollCache`."
    cache::POCollCache{𝒯}

    #################
    "Whether to use mesh adaptation."
    meshadapt::Bool = false

    "Verbose mesh adaptation information."
    verbose_mesh_adapt::Bool = false

    "Parameter for mesh adaptation, control new mesh step size. More precisely, we set max(hᵢ) / min(hᵢ) ≤ K if hᵢ denotes the time steps."
    K::Float64 = 100
end

# trivial constructor
function Collocation(Ntst::Int,
                    m::Int,
                    𝒯 = Float64;
                    cache_In = false,
                    N::Int = 1,
                    ϕ = nothing,
                    kwargs...)

    _ϕ = isnothing(ϕ) ? zeros(𝒯, N * n_mesh_pts(m, Ntst)) : ϕ

    if !isnothing(ϕ) && length(_ϕ) != N * n_mesh_pts(m, Ntst)
        throw(ArgumentError("The length of `ϕ` ($(length(_ϕ))) is inconsistent with the collocation dimensions (expected $(N * n_mesh_pts(m, Ntst))). Did you forget to specify `N`?"))
    end

    _∂ϕ = Matrix{𝒯}(undef, N, Ntst * m)
    _section = SectionCollocation(_ϕ, _∂ϕ)

    coll = Collocation(; mesh_cache = MeshCollocationCache(Ntst, m, 𝒯),
                                    cache = POCollCache(𝒯, Ntst, N, m, cache_In),
                                    section = _section,
                                    N = N,
                                    kwargs...)

    # Compute ∂ϕ from ϕ and initialize ∇phase cache.
    updatesection!(coll, _ϕ, nothing)

    return coll
end

"""
$(TYPEDSIGNATURES)

This function changes the parameters `Ntst, m` for the collocation functional `coll` and return a new problem.
"""
function set_collocation_size(coll::Collocation, Ntst, m)
    𝒯 = eltype(coll)
    coll2 = @set coll.mesh_cache = MeshCollocationCache(Ntst, m, eltype(coll))
    resize!(coll2.section.ϕ, length(coll2))
    # there is no resize method for matrices
    @reset coll2.section.∂ϕ = zeros(eltype(coll), coll.N, Ntst * m)
    @reset coll2.cache.∇phase = zeros(𝒯, coll.N * n_mesh_pts(m, Ntst))
    return coll2
end

@inline get_mesh_size(coll::Collocation) = coll.mesh_cache.Ntst

"""
$(TYPEDSIGNATURES)

The method `size` returns (n, m, Ntst) when applied to a `Collocation`
"""
@inline Base.size(coll::Collocation) = (coll.N, size(coll.mesh_cache)...)

@inline n_mesh_pts(m::Int, Ntst::Int) = 1 + m * Ntst
@inline n_mesh_pts(coll::Collocation) = n_mesh_pts(coll.mesh_cache.degree, coll.mesh_cache.Ntst)

@inline function length(coll::Collocation)
    n, m, Ntst = size(coll)
    return n * n_mesh_pts(m, Ntst)
end

@inline Base.eltype(::Collocation{𝒯p, 𝒯j, 𝒯}) where {𝒯p, 𝒯j, 𝒯} = 𝒯

"""
    L, ∂L = get_Ls(coll::Collocation)

Return the collocation matrices for evaluation and derivation.
"""
get_Ls(coll::Collocation) = get_Ls(coll.mesh_cache)

@inline getparams(coll::Collocation{ <: AbstractBifurcationProblem}) = getparams(coll.prob_vf)
@inline getlens(coll::Collocation{ <: AbstractBifurcationProblem}) = getlens(coll.prob_vf)
@inline setparam(coll::Collocation{ <: AbstractBifurcationProblem}, p) = setparam(coll.prob_vf, p)

@inline getperiod(::Collocation, x, par = nothing) = x[end]
@inline getperiod(coll::Collocation, x::POSavedSolutionAndState, par = nothing) = getperiod(coll, x.sol, par)

# these functions extract the time slices components
@inline get_time_slices(x::AbstractVector, N, degree, Ntst) = reshape(x, N, degree * Ntst + 1)
"""
$(TYPEDSIGNATURES)

The method returns an array of size N x (m * Ntst + 1)
"""
get_time_slices(coll::Collocation, x) = @views get_time_slices(x[begin:end-1], size(coll)...) # array of size Ntst ⋅ (m+1) ⋅ n
get_time_slices(coll::Collocation, x::POSavedSolutionAndState) = get_time_slices(coll, x.sol)
get_times(coll::Collocation) = get_times(coll.mesh_cache)
@inline get_gauss_nodes(coll::Collocation) = get_gauss_nodes(coll.mesh_cache)
@inline get_gauss_weight(coll::Collocation) = get_gauss_weight(coll.mesh_cache)

"""
Returns the vector of size Ntst + 1,  `0 = τ₁ < ... < τₙₜₛₜ₊₁ = 1`
"""
getmesh(coll::Collocation) = getmesh(coll.mesh_cache)
get_mesh_coll(coll::Collocation) = get_mesh_coll(coll.mesh_cache)
get_full_mesh(coll::Collocation) = get_full_mesh(coll.mesh_cache)
get_max_time_step(coll::Collocation) = get_max_time_step(coll.mesh_cache)
update_mesh!(coll::Collocation, mesh) = update_mesh!(coll.mesh_cache, mesh)
@inline isinplace(coll::Collocation) = isinplace(coll.prob_vf)
@inline is_symmetric(coll::Collocation) = is_symmetric(coll.prob_vf)
@inline getdelta(coll::Collocation) = getdelta(coll.prob_vf)
@inline get_state_dim(coll::Collocation) = coll.N
@inline meshadapt(coll::Collocation) = coll.meshadapt

function Base.show(io::IO, coll::Collocation)
    N, m, Ntst = size(coll)
    println(io, "┌─ Collocation method for periodic orbits (PO) / bvp")
    println(io, "├─ type               : Vector{", eltype(coll), "}")
    println(io, "├─ time slices (Ntst) : ", Ntst)
    println(io, "├─ degree      (m)    : ", m)
    println(io, "├─ dimension   (N)    : ", N)
    println(io, "├─ update section     : ", coll.update_section_every_step)
    println(io, "├─ jacobian           : ", coll.jacobian)
    println(io, "├─ mesh adaptation    : ", meshadapt(coll))
    if meshadapt(coll)
        println(io, "├───── K              : ", coll.K)
    end
    println(io, "└─ # unknowns (without phase condition for PO) : ", length(coll))
end

"""
$(TYPEDSIGNATURES)

This function generates an initial guess for the solution of the problem `coll` based on the orbit `t -> orbit(t * period)` for t ∈ [0, 1] and the `period`. Used also in `generate_ci_problem`.
"""
function generate_solution(coll::Collocation{𝒯p, 𝒯j, 𝒯}, orbit, period) where {𝒯p, 𝒯j, 𝒯}
    n, _m, Ntst = size(coll)
    ts = get_times(coll)
    Nt = length(ts)
    ci = zeros(𝒯, n, Nt)
    for (l, t) in pairs(ts)
        ci[:, l] .= orbit(t * period)
    end
    return vcat(vec(ci), period)
end

using SciMLBase: AbstractTimeseriesSolution
"""
$(TYPEDSIGNATURES)

Generate a guess and a periodic orbit problem from a solution.

## Arguments
- `pb` a `Collocation`
- `bifprob` a bifurcation problem to provide the vector field
- `sol` an `AbstractTimeseriesSolution` (e.g. the output of `solve` on an `ODEProblem`)
- `period` estimate of the period of the periodic orbit
- `cache_In = false` saves memory by not allocating the identity matrix inside `POCollCache` (see `save_mem`).
- `optimal_period = true` optimizes the period
- `use_adapted_mesh = false` adapt the mesh to minimize error. Should be used with mesh adaptation `meshadapt = true`.

## Output
- returns a `Collocation` and an initial guess.
"""
function generate_ci_problem(_coll::Collocation,
                            bifprob::AbstractBifurcationProblem,
                            sol_ode::AbstractTimeseriesSolution,
                            period;
                            cache_In = false,
                            optimal_period::Bool = true,
                            use_adapted_mesh::Bool = false)
    if use_adapted_mesh && ~meshadapt(_coll)
        @warn "You initialize an adapted mesh but do not use mesh adaptation in the collocation problem!"
    end
    t0 = sol_ode.t[begin]
    u0 = sol_ode(t0)
    @assert u0 isa AbstractVector
    N = length(u0)
    𝒯 = eltype(u0)

    n, m, Ntst = size(_coll)
    n_unknowns = N * n_mesh_pts(m, Ntst)

    params = sol_ode.prob.p
    prob_vf = re_make(bifprob; params = params)

    coll = setproperties(_coll;
                            N,
                            prob_vf,
                            section = SectionCollocation(zeros(𝒯, n_unknowns), zeros(𝒯, N, Ntst * m)),
                            cache = POCollCache(eltype(_coll), Ntst, N, m, cache_In))

    # find best period candidate
    if optimal_period
        _times = LinRange(period * 0.8, period * 1.2, 5 * Ntst)
        period = _times[argmin(norm(sol_ode(t + t0) - sol_ode(t0)) for t in _times)]
    end
    ci = copy(generate_solution(coll, t -> sol_ode(t0 + t), period))
    if use_adapted_mesh
        for _ = 1:10
        compute_error!(coll, ci, verbosity = _coll.verbose_mesh_adapt)
        ci = generate_solution(coll, t -> sol_ode(t0 + t), period)
        end
    end
    updatesection!(coll, ci, nothing)
    return coll, ci
end

"""
$(TYPEDSIGNATURES)

[INTERNAL] Implementation of ∫₀ᵀ < u(t), v(t) > dt.

    ∫(coll, uc, vc, period = one(VI.scalartype(uc)))

# Arguments
- `uc` n x (m * Ntst + 1)
- `vc` n x (m * Ntst + 1)
"""
@views function ∫(coll::Collocation,
                    uc::AbstractMatrix,
                    vc::AbstractMatrix,
                    period = one(VI.scalartype(uc)))
    𝒯y = promote_type(VI.scalartype(uc), VI.scalartype(vc))
    phase = zero(𝒯y)

    n, m, Ntst = size(coll)
    L, _ = get_Ls(coll.mesh_cache)
    ω = get_gauss_weight(coll)
    mesh = getmesh(coll)

    guj = zeros(𝒯y, n, m)
    gvj = zeros(𝒯y, n, m)

    rg = UnitRange(1, m+1)
    @inbounds for j in 1:Ntst
        LA.mul!(guj, uc[:, rg], L)
        LA.mul!(gvj, vc[:, rg], L)
        dt = (mesh[j+1] - mesh[j]) / 2
        @inbounds for l in 1:m
            phase += LA.dot(guj[:, l], gvj[:, l]) * ω[l] * dt
        end
        rg = rg .+ m
    end
    return phase * period
end

function ∫(coll::Collocation,
            u::AbstractVector,
            v::AbstractVector,
            period = one(VI.scalartype(u)))
    uc = get_time_slices(coll, u)
    vc = get_time_slices(coll, v)
    return ∫(coll, uc, vc, period)
end

"""
$(TYPEDSIGNATURES)

[INTERNAL] Implementation of ∫₀ᵀ < u(t), v(t) > dt from Gauss-point values.

    ∫_gauss(coll, ug, vg, period = one(VI.scalartype(ug)))

The inputs are arrays of values already evaluated at the Gauss points (the
row layout of the collocation operator J), in contrast to `∫` which takes
node slices and interpolates to the Gauss points internally.

# Arguments
- `ug` n x (m * Ntst) values at the Gauss points
- `vg` n x (m * Ntst) values at the Gauss points
"""
@views function ∫_gauss(coll::Collocation,
                        ug::AbstractMatrix,
                        vg::AbstractMatrix,
                        period = one(VI.scalartype(ug)))
    𝒯y = promote_type(VI.scalartype(ug), VI.scalartype(vg))
    n, m, Ntst = size(coll)
    if !((size(ug) == (n, m*Ntst) && size(vg) == (n, m*Ntst)))
        error("∫_gauss expects n x (m*Ntst) arrays of Gauss-point values")
    end
    ω = get_gauss_weight(coll)
    mesh = getmesh(coll)
    result = zero(𝒯y)
    @inbounds for j in 1:Ntst
        dt = (mesh[j+1] - mesh[j]) / 2
        @inbounds for l in 1:m
            p = (j-1)*m + l
            result += LA.dot(ug[:, p], vg[:, p]) * ω[l] * dt
        end
    end
    return result * period
end


"""
$(TYPEDSIGNATURES)

[INTERNAL] Implementation of the phase condition (1/T)∫₀ᵀ < u(t), ∂ϕ(t) > dt. Note that it works for non uniform mesh.

# Arguments
- `uc` n x (m * Ntst + 1)
- `Ls = (L, ∂L)` from `get_Ls`
- `period` period of the orbit
"""
function phase_condition(coll::Collocation,
                        uc,
                        Ls,
                        period)
    puj = get_tmp(coll.cache.gj, uc) # zeros(𝒯, n, m)
    uj  = get_tmp(coll.cache.uj, uc)  #zeros(𝒯, n, m+1)

    # vc = get_time_slices(coll.section.ϕ, size(coll)...)
    pvj = get_tmp(coll.cache.∂gj, uc) #zeros(𝒯, n, m)
    vj  = get_tmp(coll.cache.vj, uc)  #zeros(𝒯, n, m+1)

    _phase_condition(coll,
                    uc,
                    Ls,
                    (puj, uj, pvj, vj),
                    period)
end

# we do not check the indexing of uc, puj, ...
# these matrices were passed by the previous function
@views function _phase_condition(coll::Collocation,
                                    uc,
                                    (L, ∂L),
                                    (pu, _, pϕ, _),
                                    period)
    𝒯 = VI.scalartype(uc)
    phase = zero(𝒯)
    _, m, Ntst = size(coll)
    ω = get_gauss_weight(coll)
    ϕc = get_time_slices(coll.section.ϕ, size(coll)...)
    rg = axes(uc, 2)[UnitRange(1, m+1)]

    @inbounds for j in 1:Ntst
        LA.mul!(pu, uc[:, rg], L) # pu : n x m
        LA.mul!(pϕ, ϕc[:, rg], ∂L)
        @inbounds for l in Base.OneTo(m)
            phase += LA.dot(pu[:, l], pϕ[:, l]) * ω[l]
        end
        rg = rg .+ m
    end
    return phase / period
end

function _POO_coll_scheme!(coll::Collocation, dest, ∂u, u, par, h, tmp)
    residual!(coll.prob_vf, tmp, u, par)
    @. dest = ∂u - h * tmp
end

# functional for collocation problem
@views function po_residual_bare!(coll::Collocation,
                                    out::AbstractMatrix,
                                    u::AbstractMatrix{𝒯},
                                    period,
                                    (L, ∂L),
                                    pars;
                                    compute_phase::Val{CP} = Val(true)) where {𝒯, CP}
    # out is of size (n, m⋅Ntst + 1)
    n, ntimes = size(u)
    _n, m, Ntst = size(coll) # _n should equal n but let's not check it
    ω = get_gauss_weight(coll)
    # we want slices at fixed times, hence pj[:, j] is the fastest
    # temporaries to reduce allocations
    pj  = get_tmp(coll.cache.gj, u)  # zeros(𝒯, n, m)
    ∂pj = get_tmp(coll.cache.∂gj, u) # zeros(𝒯, n, m)
    tmp = get_tmp(coll.cache.tmp, u)
    mesh = getmesh(coll)
    # range for locating time slices
    phase = zero(𝒯)
    rg = axes(out, 2)[UnitRange(1, m+1)] #Base.OneTo(m+1)
    @inbounds for j in 1:Ntst
        dt = (mesh[j+1] - mesh[j]) / 2
        LA.mul!( pj, u[:, rg], L)  # size (n, m)
        LA.mul!(∂pj, u[:, rg], ∂L) # size (n, m)
        # compute the collocation residual
        for l in Base.OneTo(m)
            _POO_coll_scheme!(coll, out[:, rg[l]], ∂pj[:, l], pj[:, l], pars, period * dt, tmp)
        end
        if CP === true # statically known, should be removed by compiler
            @inbounds for l in Base.OneTo(m)
                phase += LA.dot(pj[:, l], coll.section.∂ϕ[:, (j-1)*m + l]) * ω[l]
            end
        end
        # careful here https://discourse.julialang.org/t/is-this-a-bug-scalar-ranges-with-the-parser/70670/4"
        rg = rg .+ m
    end
    return phase / period
end

function po_residual!(coll::Collocation,
                        out::AbstractMatrix,
                        u::AbstractMatrix,
                        period,
                        (L, ∂L),
                        pars)
    phase = po_residual_bare!(coll, out, u, period, (L, ∂L), pars)
    # add the periodicity condition
    @views @. out[:, end] = u[:, end] - u[:, 1]
    return phase
end

function po_residual(coll::Collocation, u::AbstractVector, pars)
    out = zero(u)
    po_residual!(coll, out, u, pars)
    out
end

function po_residual!(coll::Collocation, result, u::AbstractVector, pars)
    uc = get_time_slices(coll, u)
    T = getperiod(coll, u, nothing)
    resultc = get_time_slices(coll, result)
    Ls = get_Ls(coll.mesh_cache)
    # add the phase condition ∫_0^T < u(t), ∂ϕ(t) > dt / T
    result[end] = po_residual!(coll, resultc, uc, T, Ls, pars)
    return result
end

"""
$(TYPEDSIGNATURES)

Compute the identity matrix associated with the collocation problem.
"""
function I(coll::Collocation, u, par)
    T = getperiod(coll, u, par)
    N = get_state_dim(coll)
    Icoll = po_analytical_jacobian(coll, u, par; ρD = 0, ρF = 0, ρI = -1/T)
    Icoll[:, end] .= 0
    Icoll[end, :] .= 0
    Icoll[end-N:end-1, 1:N] .= 0
    Icoll[end-N:end-1, end-N:end-1] .= 0
    Icoll
end

"""
$(TYPEDSIGNATURES)

Compute the jacobian of the problem defining the periodic orbits by orthogonal collocation using an analytical formula. More precisely, it discretises

ρD * D - T * (ρF * F + ρI * I)

"""
@views function po_analytical_jacobian!(J,
                                    coll::Collocation,
                                    u::AbstractVector{𝒯},
                                    pars; kw...) where {𝒯}
    uc = get_time_slices(coll, u)
    period = getperiod(coll, u, nothing)
    _collocation_analytical_jacobian!(J, coll, u, pars, uc, period; kw...)
    return J
end

@views function _collocation_analytical_jacobian!(J,
                                    coll::Collocation{ <: AbstractBifurcationProblem},
                                    u::AbstractVector{𝒯},
                                    pars,
                                    um::AbstractMatrix{𝒯},
                                    period::𝒯; 
                                    _transpose::Val{TransposeBool} = Val(false),
                                    _compute_borders::Val{Compute_borders} = Val(true),
                                    ρD = one(𝒯),
                                    ρF = one(𝒯),
                                    ρI = zero(𝒯)) where {𝒯, TransposeBool, Compute_borders}
    n, m, Ntst = size(coll)
    nJ = length(coll) + 1
    L, ∂L = get_Ls(coll.mesh_cache) # L is of size (m+1, m)
    mesh = getmesh(coll)
    ω = coll.mesh_cache.gauss_weight
    phase = zero(𝒯)
    pj = get_tmp(coll.cache.gi, u) # zeros(𝒯, n, m)
    In = coll.cache.In # this helps greatly the for loop for J0 below
    J0 = zeros(𝒯, n, n)

    # vector field
    VF = coll.prob_vf

    # put boundary condition
    J[nJ-n:nJ-1, nJ-n:nJ-1] .= In
    J[nJ-n:nJ-1, 1:n] .= (-1) .* In

    # loop over the mesh intervals
    rg = UnitRange(1, m+1)
    rgNx = UnitRange(1, n)
    rgNy = UnitRange(1, n)

    for j in 1:Ntst
        dt = (mesh[j+1] - mesh[j]) / 2
        α = period * dt
        LA.mul!(pj, um[:, rg], L) # pj ≈ (L * uj')'
        # put the jacobian of the vector field
        for l in 1:m
            _rgX = rgNx .+ (l-1)*n
            if TransposeBool == false
                jacobian!(VF, J0, pj[:, l], pars)
            else
                J0 .= LA.transpose(jacobian(VF, pj[:, l], pars))
            end

            for l2 in 1:m+1
                J[_rgX, rgNy .+ (l2-1)*n ] .= @. (-α * L[l2, l] * ρF) * J0 +
                                                (ρD * ∂L[l2, l] - α * L[l2, l] * ρI) * In
            end
            if Compute_borders
                # add derivative w.r.t. the period
                residual!(VF, J[_rgX, nJ], pj[:, l], pars)
                J[_rgX, nJ] .*= (-dt)

                phase += LA.dot(pj[:, l], coll.section.∂ϕ[:, (j-1)*m + l]) * ω[l]
            end
        end
        rg = rg .+ m
        rgNx = rgNx .+ (m * n)
        rgNy = rgNy .+ (m * n)
    end

    if Compute_borders
        J[end, begin:end-1] .= coll.cache.∇phase ./ period
        J[nJ, nJ] = -phase / period^2
    end
    return J
end

function po_analytical_jacobian(coll::Collocation,
                            u::AbstractArray,
                            pars;
                            𝒯 = VI.scalartype(u),
                            k...)
    if coll.jacobian isa AbstractJacobianSparseMatrix
        return po_analytical_jacobian_sparse(
                        coll,
                        u,
                        pars;
                        𝒯,
                        k...)
    else
        return po_analytical_jacobian!(zeros(𝒯, length(coll)+1, length(coll)+1),
                        coll,
                        u,
                        pars;
                        k...)
    end
end

function po_analytical_jacobian_sparse(coll::Collocation,
                                    u::AbstractVector,
                                    pars;
                                    k...)
    jacBlock = po_jacobian_block(coll, u, pars; array_zeros = SPA.spzeros, k...)
    block_to_sparse(jacBlock)
end

function po_jacobian_block(coll::Collocation,
                                u::AbstractVector,
                                pars;
                                𝒯 = VI.scalartype(u),
                                array_zeros = zeros,
                                kwargs...)
    n, m, Ntst = size(coll)
    blocks = n * ones(Int64, n_mesh_pts(m, Ntst) + 1); blocks[end] = 1
    J = BA.BlockArray(array_zeros(𝒯, length(u), length(u)), blocks,  blocks)
    po_jacobian_block!(J, coll, u, pars; kwargs...)
    return J
end

@views function po_jacobian_block!(J::BA.BlockArray,
                                coll::Collocation{ <: AbstractBifurcationProblem},
                                u::AbstractVector{𝒯},
                                pars;
                                _transpose::Val{TransposeBool} = Val(false),
                                ρD = one(𝒯),
                                ρF = one(𝒯),
                                ρI = zero(𝒯)) where {𝒯, TransposeBool}
    n, m, Ntst = size(coll)
    n_blocks = size(J.blocks, 1)
    L, ∂L = get_Ls(coll.mesh_cache) # L is of size (m+1, m)
    ω = coll.mesh_cache.gauss_weight
    mesh = getmesh(coll)
    period = getperiod(coll, u, nothing)
    um = get_time_slices(coll, u)
    pj = get_tmp(coll.cache.gi, u)   # zeros(𝒯, n, m)
    phase = zero(𝒯)

    # vector field
    VF = coll.prob_vf

    J0 = jacobian(VF, u[1:n], pars) # this works for sparse
    In = LA.I(n)

    # put boundary condition
    view(J, BA.Block(n_mesh_pts(m, Ntst), n_mesh_pts(m, Ntst))) .= In
    view(J, BA.Block(n_mesh_pts(m, Ntst), 1)) .= (-1) .* In

    # loop over the mesh intervals
    rg = UnitRange(1, m+1)
    rgNx = UnitRange(1, n)
    iₚ = 0
    i∇ = 1

    for j in 1:Ntst
        dt = (mesh[j+1] - mesh[j]) / 2
        α = period * dt
        LA.mul!(pj, um[:, rg], L) # pj ≈ (L * uj')'
        # put the jacobian of the vector field
        for l in 1:m
            if TransposeBool == false
                jacobian!(VF, J0, pj[:, l], pars)
            else
                J0 .= LA.transpose(jacobian(VF, pj[:, l], pars))
            end

            for l2 in 1:m+1
                view(J, BA.Block(l + (j-1)*m, l2 + (j-1)*m)) .= @. (-α * L[l2, l] * ρF) * J0 +
                                                (ρD * ∂L[l2, l] - α * L[l2, l] * ρI) * In
            end
            # add derivative w.r.t. the period
            residual!(VF, view(J, BA.Block(l + (j-1)*m, n_blocks)), pj[:, l], pars)
            view(J, BA.Block(l + (j-1)*m, n_blocks)) .*= (-dt)

            phase += LA.dot(pj[:, l], coll.section.∂ϕ[:, iₚ + l]) * ω[l]
            view(J, BA.Block(n_blocks, i∇)) .= coll.cache.∇phase[rgNx]' ./ period
            i∇ += 1; rgNx = rgNx .+ n
        end
        iₚ += m
        rg = rg .+ m
    end
    view(J, BA.Block(n_blocks, i∇)) .= coll.cache.∇phase[rgNx]' ./ period # last bit
    J.blocks[end, end][1] = -phase / period^2
    return J
end

@views function jacobian_poocoll_sparse_indx!(coll::Collocation{ <: AbstractBifurcationProblem},
                                        J::SPA.AbstractSparseMatrix,
                                        u::AbstractVector{𝒯},
                                        pars,
                                        indx;
                                        _transpose::Val{TransposeBool} = Val(false),
                                        ρD = one(𝒯),
                                        ρF = one(𝒯),
                                        ρI = zero(𝒯),
                                        δ = convert(𝒯, getdelta(coll)),
                                        updateborder = true) where {𝒯, TransposeBool}
    n, m, Ntst = size(coll)
    @assert size(indx, 1) == n_mesh_pts(m, Ntst) + 1

    L, ∂L = get_Ls(coll.mesh_cache) # L is of size (m+1, m)
    ω = coll.mesh_cache.gauss_weight
    mesh = getmesh(coll)
    period = getperiod(coll, u, nothing)
    phase = zero(𝒯)
    um = get_time_slices(coll, u)
    pj = zeros(𝒯, n, m)
    In = SPA.sparse(LA.I(n))
    J0 = jacobian(coll.prob_vf, um[1:n], pars)
    tmpJ = copy(J0 + In)
    @assert J0 isa SPA.AbstractSparseMatrix

    # vector field
    VF = coll.prob_vf

    # put boundary condition
    J.nzval[indx[n_mesh_pts(m, Ntst), n_mesh_pts(m, Ntst)]] = In.nzval
    J.nzval[indx[n_mesh_pts(m, Ntst), 1]] = -In.nzval

    # loop over the mesh intervals
    rg = UnitRange(1, m+1)
    rgNx = UnitRange(1, n)

    for j in 1:Ntst
        LA.mul!(pj, um[:, rg], L) # pj ≈ (L * uj')'
        dt = (mesh[j+1]-mesh[j]) / 2
        α = period * dt
        # put the jacobian of the vector field
        for l in 1:m
            if ~TransposeBool
                @inbounds jacobian!(VF, J0, pj[:, l], pars)
            else
                J0 .= LA.transpose(jacobian(coll.prob_vf, pj[:,l], pars))
            end

            for l2 in 1:m+1
                tmpJ .= (-α * L[l2, l]) .* (ρF .* J0 + ρI * LA.I) .+ ρD * (∂L[l2, l] .* In)
                J.nzval[indx[ l + (j-1) * m, l2 + (j-1)*m] ] .= (tmpJ).nzval
            end
            # add derivative w.r.t. the period
            J[rgNx .+ (l-1)*n, end] .= residual(coll.prob_vf, pj[:,l], pars) .* (-dt)
            phase += LA.dot(pj[:, l], coll.section.∂ϕ[:, (j-1)*m + l]) * ω[l]
        end
        rg = rg .+ m
        rgNx = rgNx .+ (m * n)
    end

    J[end, begin:end-1] .= coll.cache.∇phase ./ period
    J[end, end] = -phase / period^2
    return J
end

"""
$(TYPEDSIGNATURES)

Compute the full periodic orbit associated to `x`. Mainly for plotting purposes.
"""
@views function get_periodic_orbit(coll::Collocation, u, p)
    T = getperiod(coll, u, p)
    ts = get_times(coll)
    um = get_time_slices(coll, u)
    return BVPSolution(t = ts .* T, u = um)
end

# same function as above but for coping with mesh adaptation
@views function get_periodic_orbit(coll::Collocation,
                x::Tx,
                p) where { Tx <: POSavedSolutionAndState}
    mesh = x.mesh
    u = saved_solution(x)
    T = getperiod(coll, u, p)
    um = get_time_slices(coll, u)
    return BVPSolution(t = mesh .* T, u = um)
end

"""
$(TYPEDSIGNATURES)

Function needed for automatic branch switching from a Hopf bifurcation point.
"""
function re_make(coll::Collocation,
                 prob_vf,
                 ::AbstractBifurcationPoint,
                 ζr::AbstractVector,
                 orbitguess_a,
                 period;
                 orbit = identity,
                 k...)
    N = length(ζr)
    _, m, Ntst = size(coll)
    n_unknows = N * n_mesh_pts(m, Ntst) # careful, we need to do that here instead of length(coll)

    # update the problem
    new_coll = setproperties(coll; N, prob_vf,
                section = SectionCollocation(zeros(n_unknows), zeros(N, Ntst * m)),
                cache = POCollCache(eltype(coll), Ntst, N, m)
                )

    ϕ0 = generate_solution(new_coll, t -> orbit(2pi * t / period + pi), period)
    updatesection!(new_coll, ϕ0, nothing)

    # append period at the end of the initial guess
    orbitguess = generate_solution(new_coll, t -> orbit(2pi * t / period), period)

    return new_coll, orbitguess
end

##########################
# problem wrappers
@inline is_symmetric(wrap::PeriodicOrbitFunctionalColl) = is_symmetric(get_discretization(wrap))
@inline has_adjoint(::PeriodicOrbitFunctionalColl) = false # it is in problems.jl

# for recording the solution in a branch
function save_solution(wrap::PeriodicOrbitFunctionalColl, x, pars)
    coll = get_discretization(wrap)
    return __save_po_solution_coll(coll::Collocation, x, pars)
end

function __save_po_solution_coll(coll::Collocation, x, pars)
    if meshadapt(coll) # mildly type unstable but Union{T1, T2} handles it
        return POSavedSolutionAndState(copy(get_times(coll)),
                x,
                copy(getmesh(coll.mesh_cache)),
                _copy(coll.section.ϕ),
                )
    else
        return x
    end
end

####
function _generate_jacobian(coll::Collocation, ::FullSparseInplace, orbitguess, pars; k...)
    _J = po_analytical_jacobian_sparse(coll, orbitguess, pars)
    indx = get_blocks(coll, _J)
    return (FullSparseInplace(), _J, indx)
end

function _generate_jacobian(coll::Collocation, ::DenseAnalyticalInplace, orbitguess, pars; Jcoll_matrix = nothing, k...)
    _Jcoll_matrix = isnothing(Jcoll_matrix) ? po_analytical_jacobian(coll, orbitguess, pars) : Jcoll_matrix
    return (DenseAnalyticalInplace(), _Jcoll_matrix)
end
####

function _jacobian_po(wrap::PeriodicOrbitFunctionalColl, J::Tuple{DenseAnalyticalInplace, Tj}, x, p) where {Tj}
    _Jcoll_matrix = J[2]
    coll = get_discretization(wrap)
    po_analytical_jacobian!(_Jcoll_matrix, coll, x, p)
    return _Jcoll_matrix
end

function _jacobian_po(wrap::PeriodicOrbitFunctionalColl, ::DenseAnalytical, x, p)
    coll = get_discretization(wrap)
    return po_analytical_jacobian(coll, x, p)
end

function _jacobian_po(wrap::PeriodicOrbitFunctionalColl, ::FullSparse, x, p)
    coll = get_discretization(wrap)
    return po_analytical_jacobian_sparse(coll, x, p)
end

function _jacobian_po(wrap::PeriodicOrbitFunctionalColl, J::Tuple{FullSparseInplace, Tj, Tind}, x, p) where {Tj, Tind}
    _J = J[2]
    indx = J[3]
    coll = get_discretization(wrap)
    jacobian_poocoll_sparse_indx!(coll, _J, x, p, indx)
    return _J
end
#━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
const DocStringJacobianPOColl = """
- `jacobian` Specify the choice of the linear algorithm, which must belong to `$_pocoll_jacobian_types`. This is used to select a way of inverting the jacobian dG
    - For `AutoDiffDense()`. The jacobian is formed as a dense Matrix. You can use a direct solver or an iterative one using `options`. The jacobian is formed inplace.
    - For `DenseAnalytical()` Same as for `AutoDiffDense` but the jacobian is formed using a mix of AD and analytical formula.
"""

function _newton_po_from_disc(coll::Collocation,
                        orbitguess,
                        options::NewtonPar;
                        defOp::Union{Nothing, DeflationOperator} = nothing,
                        kwargs...)
    jac = _generate_jacobian(coll, coll.jacobian, orbitguess, getparams(coll))

    if options.linsolver isa COPLS
        @reset options.linsolver = COPLS(coll)
    end

    prob = PeriodicOrbitFunctionalColl(coll, jac, orbitguess, nothing, nothing)

    if isnothing(defOp)
        return solve(prob, Newton(), options; kwargs...)
    else
        return solve(prob, defOp, options; kwargs...)
    end
end

"""
$(TYPEDSIGNATURES)

This is the Newton solver for computing a periodic orbit using orthogonal collocation method.
Note that the linear solver has to be appropriately set up in `options`.

# Arguments

Similar to [`newton`](@ref) except that `coll` is a [`Collocation`](@ref).

- `coll` a discretization of type `<: Collocation` encoding the collocation functional G.
- `orbitguess` a guess for the periodic orbit.
- `options` same as for the regular [`newton`](@ref) method.

# Optional argument
$DocStringJacobianPOColl
""" # TODO: this is an abomination! coll is a discretization method, not a problem
newton(coll::Collocation,
            orbitguess,
            options::NewtonPar;
            kwargs...) = _newton_po_from_disc(coll, orbitguess, options; defOp = nothing, kwargs...)

"""
    $(TYPEDSIGNATURES)

This function is similar to `newton(::Collocation, orbitguess, options; kwargs...)` except that it uses deflation in order to find periodic orbits different from the ones stored in `defOp`. We refer to the mentioned method for a full description of the arguments. The current method can be used in the vicinity of a Hopf bifurcation to prevent the Newton-Krylov algorithm from converging to the equilibrium point.
"""# TODO: this is an abomination! coll is a discretization method, not a problem
function newton(coll::Collocation,
                orbitguess,
                defOp::DeflationOperator,
                options::NewtonPar;
                kwargs...)
    _newton_po_from_disc(coll, orbitguess, options; defOp, kwargs...)
end

# Prepare the linear solver and the jacobian for the collocation continuation.
# In the COPBLS case, the bordered solver and the jacobian storage have to be
# (re)built for the current orbit guess. For any other bordered linear solver,
# only the jacobian is generated and the solver is left untouched.
function _update_solver_copbls(coll::Collocation, orbitguess,
                               options::NewtonPar, eigsolver, δ, linear_algo;
                               Nbls = length(coll) + 2, # +1 for phase condition and +1 for PALC
                               cache_dim::Int = 1,
                               build_jacobian::Bool = true)
    if options.linsolver isa COPLS
        options = @reset options.linsolver = COPLS(coll)
    end

    if linear_algo isa COPBLS
        par = getparams(coll)
        _Jcoll = po_analytical_jacobian(coll, orbitguess, par)
        cache = COPCACHE(coll, Val(cache_dim))
        linear_algo = COPBLS(;
                        cache,
                        solver = nothing,
                        J = similar(_Jcoll, Nbls, Nbls)
                        )
        jacPO = nothing
        if build_jacobian
            jacPO = _generate_jacobian(coll, coll.jacobian, orbitguess, par;
                            δ,
                            Jcoll_matrix = @view linear_algo.J[begin:end-1, begin:end-1]
                            )
        end

        linear_algo.J .= 0
        if eigsolver isa FloquetColl
            eigsolver = @reset eigsolver.cache = COPCACHE(coll, Val(0))
        end
        return linear_algo, jacPO, options, eigsolver
    end
    jacPO = build_jacobian ? _generate_jacobian(coll, coll.jacobian, orbitguess, getparams(coll); δ) : nothing
    return linear_algo, jacPO, options, eigsolver
end

"""
$(TYPEDSIGNATURES)

This is the continuation method for computing a periodic orbit using an orthogonal collocation method.

# Arguments

Similar to [`continuation`](@ref) except that `prob` is a [`Collocation`](@ref). By default, it prints the period of the periodic orbit.

# Keywords arguments
- `eigsolver` specify an eigen solver for the computation of the Floquet exponents, defaults to `FloquetColl`
""" # TODO This is a bit of a hack. It should be a Functional not a discretization like Collocation
function continuation(coll::Collocation,
                    orbitguess,
                    alg::AbstractContinuationAlgorithm,
                    contParams::ContinuationPar,
                    linear_algo::AbstractBorderedLinearSolver;
                    δ = convert(VI.scalartype(orbitguess), getdelta(coll)),
                    eigsolver = FloquetColl(),
                    record_from_solution = nothing,
                    plot_solution = nothing,
                    kwargs...)
    options = get_newton_options(contParams)
    linear_algo, jacPO, options, eigsolver = _update_solver_copbls(coll, orbitguess, options, eigsolver, δ, linear_algo)

    # we have to change the Bordered linear solver to cope with our type FloquetWrapper
    # alg = update(alg, contParams, linear_algo)

    contParams = @set contParams.newton_options.linsolver = options.linsolver
    if compute_eigenelements(contParams)
        contParams = @set contParams.newton_options.eigsolver = eigsolver
    end

    # this is to remove this part from the arguments passed to continuation
    _plotsol = modify_po_plot(coll, getparams(coll.prob_vf), getlens(coll.prob_vf); plot_solution)
    record_po = RecordForPeriodicOrbits(record_from_solution, BifurcationKit.record_from_solution(coll.prob_vf))
    wrap_coll = PeriodicOrbitFunctionalColl(coll, jacPO, orbitguess, _plotsol, record_po)

    return continuation(wrap_coll, alg,
                      contParams;
                      kwargs...,
                      kind = PeriodicOrbitCont(),
                      linear_algo
                      )
end

# this function updates the section during the continuation run
@views function updatesection!(coll::Collocation,
                                x::AbstractVector,
                                par) # (2 allocations: 96 bytes)
    @debug "[collocation] update section"
    # update the "normals"
    coll.section.ϕ .= x[eachindex(coll.section.ϕ)]
    # update ∂ϕ
    ϕ = coll.section.ϕ
    L, ∂L = get_Ls(coll.mesh_cache)
    n, m, Ntst = size(coll)
    ϕm = get_time_slices(ϕ, n, m, Ntst) # (2 allocations: 96 bytes)
    pϕ = get_tmp(coll.cache.∂gj, ϕm) # zeros(𝒯, n, m)
    rg = axes(ϕm, 2)[UnitRange(1, m+1)] # (j-1)*m
    @inbounds for j in 1:Ntst
        LA.mul!(pϕ, ϕm[:, rg], ∂L)
        coll.section.∂ϕ[:, (j-1)*m .+ (1:m)] .= pϕ
        rg = rg .+ m
    end

    # update ∇phase
    ω = coll.mesh_cache.gauss_weight
    rg = 1:n
    coll.cache.∇phase .= 0
    @inbounds for j = 1:Ntst
        for k₁ = 1:m+1
            for l = 1:m
                coll.cache.∇phase[rg] .+= (L[k₁, l] * ω[l]) .* coll.section.∂ϕ[:, (j-1)*m + l]
            end
            if k₁ < m + 1
                rg = rg .+ n
            end
        end
    end
    return true
end
#━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# interpolation method
(sol::POInterpolation{ <: Collocation})(t0) = __interpolate_posolution(sol.pb,
                                                                t0,
                                                                getx(sol),
                                                                getperiod(getprob(sol), getx(sol), nothing)
                                                                )

function __interpolate_posolution(coll::Collocation, t0, x::AbstractVector, period)
    xm = get_time_slices(coll, x)
    __interpolate_posolution(coll, t0, xm, period)
end

@views function __interpolate_posolution(coll::Collocation, t0, xm::AbstractMatrix, period)
    n, m, Ntst = size(coll)
    t = mod(t0, period) / period
    mesh = getmesh(coll)
    index_t = searchsortedfirst(mesh, t) - 1
    if index_t <= 0
        return xm[:, 1]
    elseif index_t > Ntst
        return xm[:, end]
    end
    if !(mesh[index_t] <= t <= mesh[index_t+1])
        error("Please open an issue on the website of BifurcationKit.jl")
    end
    σ = σj(t, mesh, index_t)
    σs = get_mesh_coll(coll)
    out = zeros(typeof(t), n)
    rg = (1:m+1) .+ (index_t - 1) * m
    for l in 1:m+1
        out .+= xm[:, rg[l]] .* lagrange(l, σ, σs)
    end
    out
end
#━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# mesh adaptation method
"""
$(TYPEDSIGNATURES)

Perform mesh adaptation of the periodic orbit problem. If the adaptation is successful, the solution `x` is modified inplace and the mesh stored in `coll` is updated.

Return a `NamedTuple` with fields:
- `success::Bool`: whether the mesh adaptation succeeded.
- `newτsT`: the new time mesh scaled by the period (i.e. the mesh values in `[0, T]`); the fraction-of-period mesh is `newmesh` in [`_compute_error!`](@ref). It is `nothing` if the mesh is not updated (e.g. when `Ntst < 2` or the monitor function is too small).
- `ϕ`: the monitor function used for the equipartition.
- `sol`: the interpolated solution on the new mesh.

See page 367 of [1] and also [2].

References:
[1] Ascher, Uri M., Robert M. M. Mattheij, and Robert D. Russell. Numerical Solution of Boundary Value Problems for Ordinary Differential Equations. Society for Industrial and Applied Mathematics, 1995. https://doi.org/10.1137/1.9781611971231.

[2] R. D. Russell and J. Christiansen, “Adaptive Mesh Selection Strategies for Solving Boundary Value Problems,” SIAM Journal on Numerical Analysis 15, no. 1 (February 1978): 59–80, https://doi.org/10.1137/0715004. 
"""
function compute_error!(coll::Collocation, x::AbstractVector; kw...)
    period = getperiod(coll, x, nothing)
    # get solution, we copy x because it is overwritten at the end of this function
    sol = POInterpolation(deepcopy(coll), copy(x))
    (;success, newτsT, ϕ) = _compute_error!(coll, sol, x, period; kw...)
    # update solution
    newsol = generate_solution(coll, sol, period)
    x .= newsol
    return (;success, newτsT, ϕ, sol)
end

"""
$(TYPEDSIGNATURES)

Core routine of [`compute_error!`](@ref). It computes the monitor function `ϕ` from the jumps of the `m`-th derivative (where `m = ncol`) of the collocation polynomial `sol` at the mid-points of the mesh, and then builds a new equipartitioned mesh `newmesh`. When the adaptation succeeds, the mesh of `coll` is updated inplace via `update_mesh!`.

# Arguments
- `coll`: the collocation problem.
- `sol`: the interpolated solution of degree `m`.
- `::AbstractVector{𝒯}`: the solution vector `x`.
- `period`: the period of the periodic orbit.

# Keywords
- `normE = norminf`: norm used to measure the jumps of the derivatives.
- `verbosity::Bool = false`: if `true`, print information about the new mesh.
- `K = 𝒯(Inf)`: bound on the ratio `max(ϕ)/min(ϕ)`, used to clamp the monitor function. This corresponds to the field `K` of the `Collocation` struct.

# Returns
A `NamedTuple` with fields:
- `success::Bool`: whether the mesh adaptation succeeded.
- `newmesh`: the new mesh (as time fractions), `nothing` if the mesh is not updated.
- `newτsT`: the new mesh scaled by the period, `nothing` if the mesh is not updated.
- `ϕ`: the monitor function.
"""
function _compute_error!(coll::Collocation, sol, ::AbstractVector{𝒯}, period;
                        normE = norminf,
                        verbosity::Bool = false,
                        K = 𝒯(Inf)
                        ) where 𝒯
    _, m, Ntst = size(coll) # recall that m = ncol
    # we need to estimate yᵐ⁺¹ where y is the true periodic orbit.
    # sol is the piecewise polynomial approximation of y.
    # However, sol is of degree m, hence ∂(sol, m+1) = 0
    # we thus estimate yᵐ⁺¹ using ∂(sol, m)
    dmsol = ∂(sol, Val(m))
    # we find the values of vm := ∂m(x) at the mid points
    τsT = getmesh(coll) .* period
    vm = [ dmsol( (τsT[i] + τsT[i+1]) / 2 ) for i = 1:Ntst ]
    ############
    # Approx. IA
    # this is the function s^{(k)} in the above paper [2] on page 63 (eq. (2.13))
    # we want to estimate sk = s^{(m+1)} which is 0 by definition, pol of degree m
    if any(diff(τsT) .<= 0)
        @error "[Mesh-adaptation]. The mesh is non monotonic!\nPlease report the error to the website of BifurcationKit.jl"
        return (success = false, newτsT = τsT, newmesh = nothing, ϕ = τsT)
    end
    if Ntst < 2
        @warn "[Mesh-adaptation]. Ntst = $Ntst < 2, mesh adaptation is skipped."
        return (success = true, newτsT = nothing, newmesh = nothing, ϕ = τsT)
    end
    # s^{(k)} is built from the jumps Δv_{i±1/2} = v_{i±1/2} - v_{i-1/2} of the m-th
    # derivative, which estimate the (m+1)-th derivative of the exact solution.
    sk = zeros(𝒯, Ntst)
    sk[1] = 2normE(vm[2] - vm[1]) / (τsT[3] - τsT[1])
    for i in 2:Ntst-1
        sk[i] = normE(vm[i+1] - vm[i])   / (τsT[i+2] - τsT[i]) +
                normE(vm[i]   - vm[i-1]) / (τsT[i+1] - τsT[i-1])
    end
    sk[Ntst] = 2normE(vm[Ntst] - vm[Ntst-1]) / (τsT[Ntst+1] - τsT[Ntst-1])
    ############
    # monitor function
    ϕ = sk.^(1/(m+1))
    # if the monitor function is too small, don't do anything
    if maximum(ϕ) < convert(𝒯, 1e-7)
        return (;success = true, newτsT = nothing, newmesh = nothing, ϕ)
    end
    ϕ = max.(ϕ, maximum(ϕ) / K)
    if length(ϕ) != Ntst
        error("Error. Please open an issue of the website of BifurcationKit.jl")
    end
    # compute θ = ∫ϕ but also all intermediate values
    # these intermediate values are useful because the integral is piecewise linear
    # and equipartition is analytical
    # there are ntst values for the integrals, one for (0, mesh[2]), (mesh[2], mesh[3])...
    θs = zeros(𝒯, Ntst); θs[1] = ϕ[1] * (τsT[2] - τsT[1])
    for i = 2:Ntst
        θs[i] = θs[i-1] + ϕ[i] * (τsT[i+1] - τsT[i])
    end
    pushfirst!(θs, zero(𝒯)) # θs = vcat(0, θs)
    θ = θs[end]
    ############
    # compute new mesh from equipartition
    newτsT = zero(τsT); newτsT[end] = 1
    c = θ / Ntst
    for i in 1:Ntst-1
        θeq = i * c
        # we have that θeq ∈ (θs[ind-1], θs[ind])
        ind = searchsortedfirst(θs, θeq)
        if !(2 <= ind <= Ntst+1)
            error("Error with 1 < $ind <= $(Ntst+1). Please open an issue on the website of BifurcationKit.jl")
        end
        α = (θs[ind] - θs[ind-1]) / (τsT[ind] - τsT[ind-1])
        newτsT[i+1] = τsT[ind-1] + (θeq - θs[ind-1]) / α
        if !(newτsT[i+1] > newτsT[i])
            error("Error. Please open an issue on the website of BifurcationKit.jl")
        end
    end
    newmesh = newτsT ./ period
    newmesh[end] = 1

    if verbosity
        h = maximum(diff(newmesh))
        printstyled(color = :magenta,
          "   ┌─ Mesh adaptation, new mesh hᵢ = time steps",
        "\n   ├─── min(hᵢ)       = ", minimum(diff(newmesh)),
        "\n   ├─── h = max(hᵢ)   = ", h,
        "\n   ├─── K = max(h/hᵢ) = ", maximum(h ./ diff(newmesh)),
        "\n   ├─── min(ϕ)        = ", minimum(ϕ),
        "\n   ├─── max(ϕ)        = ", maximum(ϕ),
        "\n   └─── θ             = ", θ,
        "\n")
    end
    ############
    # modify meshes
    update_mesh!(coll, newmesh)
    return (; success = true, newmesh, newτsT, ϕ)
end
#━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
"""
Internal function to perform mesh adaptation of Collocation problem.
This can be technical when doing mesh adaptation during NS/PD/Fold continuation as the state space of state is not
necessarily an AbstractVector. In this case, one can pass the hack update_pred = false
"""
function update_po_coll!(coll::Collocation, po, params, iter, state::ContState, update_pred = true)
    update_section_every_step = coll.update_section_every_step
    step = state.step
    has_mesh_been_updated = false
    period = getperiod(coll, po, nothing)

    # mesh adaptation
    # Carefull, state may be updated!
    if converged(state) &&
            meshadapt(coll) &&
            in_bisection(state) == false &&
            mod_counter(step, update_section_every_step) &&
            step > 2
        @debug "[Collocation] update mesh"
        has_mesh_been_updated = true
        # we keep a copy of the tangent and of the old mesh so that the tangent
        # can be re-interpolated onto the new mesh after the adaptation.
        coll_old = deepcopy(coll)
        # this resamples po (= state.z.u) onto the new mesh inplace
        adapt = compute_error!(coll, po;
                    verbosity = coll.verbose_mesh_adapt,
                    K = coll.K,
                    )
        if ~adapt.success # stop continuation if mesh adaptation fails
            # don't worry: in this case, coll was not touched.
            return false
        end
    end

    if converged(state) && 
            mod_counter(step, update_section_every_step) && 
            in_bisection(state) == false
        @debug "[collocation] update section"
        updatesection!(coll, po, params)
    end

    if has_mesh_been_updated &&
            update_pred && 
            state.τ.u isa AbstractVector
        # we keep a copy of the tangent and of the old mesh so that the tangent
        # can be re-interpolated onto the new mesh after the adaptation.
        # we re-interpolate the tangent onto the new mesh and update the predictor
        # without recomputing the tangent (which would mix different meshes)
        @debug "[collocation] update predictor"
        τu = _copy(state.τ.u)
        τinterp = t -> __interpolate_posolution(coll_old, t, τu, period)
        # τinterp = POInterpolation(coll_old, )
        τnew = generate_solution(coll, τinterp, period)
        τnew[end] = τu[end] # restore the period component of the tangent
        state.τ.u .= τnew
        update_predictor!(state, iter)
    end
    return true
end

function update!(wrap::PeriodicOrbitFunctionalColl, iter, state)
    coll = get_discretization(wrap)
    return update_po_coll!(coll, getx(state), getparams(iter, state), iter, state)
end

function restore_problem!(wrap::PeriodicOrbitFunctionalColl, x::POSavedSolutionAndState, pars)
    coll = get_discretization(wrap)
    meshadapt(coll) && update_mesh!(coll, x._mesh)
    updatesection!(coll, x.ϕ, nothing)
    return true
end

function restore_problem!(wrap::PeriodicOrbitFunctionalColl, po::AbstractVector, pars)
    coll = get_discretization(wrap)
    updatesection!(coll, po, pars)
    return true
end
#━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
"""
$(TYPEDSIGNATURES)

This function extracts the indices of the blocks composing the matrix J which is a M x M Block matrix where each block N x N has the same sparsity.
"""
function get_blocks(coll::Collocation, Jac::SPA.SparseMatrixCSC)
    N, m, Ntst = size(coll)
    blocks = N * ones(Int64, n_mesh_pts(m, Ntst) + 1); blocks[end] = 1
    n_blocks = length(blocks)
    I, J, K = SPA.findnz(Jac)
    out = [Vector{Int}() for i in 1:n_blocks, j in 1:n_blocks];
    for k in eachindex(I)
        i, j = div(I[k]-1, N), div(J[k]-1, N)
        push!(out[1+i, 1+j], k)
    end
    out
end
