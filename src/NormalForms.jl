function _get_target_eigenvectors_nd_from_eigensolver(L, λs_target::AbstractVector, eigsolver::AbstractEigenSolver; nev = 3, verbose = false)
    𝒯 = VI.scalartype(λs_target)
    # same as function below but for a list of eigenvalues
    # we compute the eigen-elements of L
    σ, ev, cv, = eigsolver(L, nev)
    ~cv && @warn "eigen solver did not converge"
    verbose && Base.display(σ)
    # vectors to hold eigen-elements of L
    σs = Vector{𝒯}()
    # This is a horrible hack to get the type of the eigenvectors
    ζs = Vector{typeof(geteigenvector(eigsolver, ev, 1))}()

    for (idvp, λ) in pairs(λs_target)
        I = argmin(abs.(σ .- λ))
        abs(real(σ[I])) > 1e-2 && @warn "Did not converge to the requested eigenvalues. We found $(real(σ[I])) !≈ 0. This might not lead to precise normal form computation. You can perhaps increase the argument `nev`."
        verbose && println("──▶ VP[$idvp] paired with VP★[$I]")
        ζ = geteigenvector(eigsolver, ev, I)
        push!(ζs, _copy(ζ))
        push!(σs, σ[I])
        # we modify σ so that it is not used twice
        σ[I] = 1e9 # typemax(𝒯) does not work for complex numbers here
    end
    return ζs, σs
end

"""
$(TYPEDSIGNATURES)

Return a right eigenvector for an eigenvalue closest to `λtarget`. `nev` indicates how many eigenvalues must be computed by the eigensolver. Indeed, for iterative solvers, it may be needed to compute more than one eigenvalue.
"""
function _get_target_eigenvector_from_eigensolver(L, λtarget::Number, eigsolver::AbstractEigenSolver; nev = 3, verbose = false)
    λ, ev, cv, = eigsolver(L, nev)
    ~cv && @warn "Eigen Solver did not converge"
    I = argmin(abs.(λ .- λtarget))
    verbose && (println("┌──  right eigenvalues = "); display(λ))
    verbose && println( "├──  target eigenvalue = ", λtarget, 
                      "\n└── closest eigenvalue = ", λ[I])
    abs(real(λ[I])) > 1e-2 && @warn "The bifurcating eigenvalue is not that close to Re = 0. We found $(real(λ[I])) !≈ 0.  You can perhaps increase the argument `nev`.\nλtarget = $λtarget was passed.\n The eigenvalues are $λ"
    ζ = geteigenvector(eigsolver, ev, I)
    return copy(ζ), λ[I]
end

"""
$(TYPEDSIGNATURES)

Compute a basis of the kernel of `L` (resp. its adjoint `L★`) by solving the bordered linear systems
```
┌       ┐┌  ┐   ┌   ┐
│ L   A ││v │ = │ 0 │
│ Bᵀ  0 ││σ │   │ eⱼ│
└       ┘└  ┘   └   ┘
```
for `j = 1,...,N`, where `eⱼ` is the `j`-th vector of the canonical basis of ℝᴺ (the `j`-th column of the identity `I_N`), and where the columns of `A` (`as`) and `B` (`bs`) are random vectors. The `j`-th column of the returned `ζs` (resp. `ζ★s`) is thus a vector spanning the kernel of `L` (resp. `L★`), the bases are then biorthogonalized in `get_normal_formNd`.
"""
function __get_nd_basis_from_bls(bls_block, bls_block_adjoint, L, L★, x0, 𝒯, N::Int) # TODO: use factorizisation!!!
    as = ntuple(_ -> _randn(x0), N)
    bs = ntuple(_ -> _randn(x0), N)
    cs = zeros(𝒯, N, N)
    zero_vec = VI.zerovector(bs[1])
    ζs = Vector{typeof(zero_vec)}(undef, N)
    for jj in 1:N
        rhsb = zeros(𝒯, N); rhsb[jj] = one(𝒯)
        v, _, cv, it = solve_bls_block(bls_block, L, as, bs, cs, zero_vec, rhsb)
        ~cv && @debug "[Normal Form Nd (basis)] linear solver did not converge. it = $it"
        ζs[jj] = v
    end
    ζ★s = Vector{typeof(zero_vec)}(undef, N)
    for jj in 1:N
        rhsb = zeros(𝒯, N); rhsb[jj] = one(𝒯)
        w, _, cv, it = solve_bls_block(bls_block_adjoint, L★, bs, as, cs, zero_vec, rhsb)
        ~cv && @debug "[Normal Form Nd (basis adjoint)] linear solver did not converge. it = $it"
        ζ★s[jj] = w
    end
    return (; ζs, ζ★s)
end

# Compute the right (resp. left) null vector of the 1d kernel of `L` (resp. `L★`)
# using a bordered linear system, see `__compute_bordered_vectors_fold`.
function _get_kernel_basis_1d_from_bls(L, L★, bls, bls_adjoint, x0, 𝒯, scaleζ; verbose = false)
    verbose && println("──▶ Compute the kernel basis using a bordered linear system")
    a = _randn(x0); VI.scale!(a, 1 / scaleζ(a))
    b = _randn(x0); VI.scale!(b, 1 / scaleζ(b))
    (; v, w) = __compute_bordered_vectors_fold(bls, bls_adjoint, L, L★, a, b, VI.zerovector(a), 𝒯)
    return real(v), real(w)
end

"""Compute the right/left eigenvectors of the 1d kernel of `L` (resp. `L★`) with
bordered systems. The vectors are returned unscaled."""
function _get_kernel_pair_from_bls(L, L★, bls, bls_adjoint, a, b, z, 𝒯)
    q0, _, cv, it = bls(L, a, b, zero(𝒯), z, one(𝒯))
    ~cv && @debug "[Jordan chain] right eigenvector solve did not converge. it = $it"
    p1, _, cv, it = bls_adjoint(L★, b, a, zero(𝒯), z, one(𝒯))
    ~cv && @debug "[Jordan chain] left eigenvector solve did not converge. it = $it"
    return (; q0, p1)
end

"""Compute the generalized right/left eigenvectors on top of the kernel pair `(q0, p1)`.
The vectors are returned unscaled."""
function _get_generalized_pair_from_bls(L, L★, bls, bls_adjoint, q0, p1, 𝒯)
    q1, _, cv, it = bls(L, p1, q0, zero(𝒯), q0, zero(𝒯))
    ~cv && @debug "[Jordan chain] right Jordan vector solve did not converge. it = $it"
    p0, _, cv, it = bls_adjoint(L★, q0, p1, zero(𝒯), p1, zero(𝒯))
    ~cv && @debug "[Jordan chain] left Jordan vector solve did not converge. it = $it"
    return (; q1, p0)
end

"""Compute the right (resp. left) kernel basis `(ζ, ζ★)` of the 1d bifurcation point using
the eigensolver, together with the left eigenvalue `λ★`. `ζ` and `ζ_ad` are optional
user provided bases for the right / left kernel of `L`, they are recomputed if `nothing`"""
function _get_kernel_basis_1d_from_eigensolver(prob, br, bifpt, L, λ, scaleζ, eigsolver, nev, verbose, 𝒯eigvec, x0, parbif;
                                               ζ = nothing, ζ_ad = nothing, ind_ev = bifpt.ind_ev)
    # corresponding eigenvector, it must be real
    if isnothing(ζ) # do we have a basis for the kernel?
        if ~haseigenvector(br)
            # we recompute the eigen-elements if there were not saved during the computation of the branch
            nev_required = max(nev, ind_ev + 2)
            verbose && @info "Eigen-elements not saved in the branch. Recomputing $nev_required of them..."
            _λ, _ev, _ = eigsolver(L, nev_required)
            if ~(_λ[ind_ev] ≈ λ)
                error("We did not find the correct eigenvalue $λ. We found $(_λ)")
            end
            ζ = convert(𝒯eigvec, real(geteigenvector(eigsolver, _ev, ind_ev)))
        else
            ζ = convert(𝒯eigvec, real(geteigenvector(eigsolver, br.eig[bifpt.idx].eigenvecs, ind_ev)))
        end
    end
    ζ = VI.scale!!(ζ, 1 / scaleζ(ζ))

    # extract eigen-elements for adjoint(L), needed to build spectral projector
    if isnothing(ζ_ad)
        if is_symmetric(prob)
            λ★ = br.eig[bifpt.idx].eigenvals[ind_ev]
            ζ★ = _copy(ζ)
        else
            L★ = has_adjoint(prob) ? jacobian_adjoint(prob, x0, parbif) : adjoint(L)
            ζ★, λ★ = _get_target_eigenvector_from_eigensolver(L★, conj(λ), eigsolver; nev, verbose)
        end
    else
        λ★ = conj(λ)
        ζ★ = _copy(ζ_ad)
    end
    return ζ, ζ★, λ★
end

"""
$(TYPEDSIGNATURES)

Bi-orthogonalise the two sets of vectors.

# Optional argument
- `_dot = VectorInterface.inner` specify your own dot product.
"""
function biorthogonalise(ζs, ζ★s, verbose::Bool; _dot = VI.inner)
    # change only the ζ★s to have bi-orthogonal left/right eigenvectors
    # we could use the projector P=A(AᵀA)⁻¹Aᵀ
    # we use Gram-Schmidt algorithm instead
    if length(ζs) != length(ζ★s)
        error("The Gram matrix is not square!")
    end
    G = [ _dot(ζ, ζ★) for ζ in ζs, ζ★ in ζ★s]
    @debug "[biorthogonalise] Initial Gram matrix" G
    if abs(LA.det(G)) <= 1e-14
        error("The Gram matrix is not invertible! det(G) = $(LA.det(G)), G = \n$G $(display(G)).\n You can perhaps increase the argument `nev`.")
    end

    # save those in case the first algo fails
    _ζs = deepcopy(ζs)
    _ζ★s = deepcopy(ζ★s)

    # first algo
    Q = LA.pinv(G)
    ζ★s = Q' * ζ★s

    G = [ _dot(ζ, ζ★) for ζ in ζs, ζ★ in ζ★s]
    @debug "[biorthogonalise] algo 1: " G

    # we switch to another algo if the above fails
    if norminf(G - LA.I) >= 1e-5
        @warn "Gram matrix not equal to identity. Switching to LU algorithm.\n This modifies the basis of right eigenvectors!"
        println("G (det = $(LA.det(G))) = "); display(G)
        G = [ _dot(ζ, ζ★) for ζ in _ζs, ζ★ in _ζ★s]
        _F = LA.lu(G; check = true)
        display(inv(_F.L) * inv(_F.P) * G * inv(_F.U))
        ζs = inv(_F.L) * inv(_F.P) * _ζs
        ζ★s = inv(_F.U)' * _ζ★s
    end

    # test the bi-orthogonalization
    G = [ _dot(ζ, ζ★) for ζ in ζs, ζ★ in ζ★s]
    verbose && (printstyled(color=:green, "──▶ Gram matrix = \n"); Base.display(G))
    if ~(norminf(G - LA.I) < 1e-5)
        error("Failure in bi-orthogonalisation of the right / left eigenvectors.\nThe left eigenvectors do not form a basis.\nYou may want to increase `nev`, G = \n $(display(G))")
    end
    return ζs, ζ★s
end
#━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
"""
$(TYPEDSIGNATURES)

Compute the reduced equation / normal form of the bifurcation point located at `br.specialpoint[ind_bif]`.

# Arguments
- `prob::AbstractBifurcationProblem`
- `br` result from a call to [`continuation`](@ref)
- `ind_bif` index of the bifurcation point in `br.specialpoint`

# Optional arguments
- `nev` number of eigenvalues used to compute the spectral projection. This number has to be adjusted when used with iterative methods.
- `verbose` whether to display information
- `ζs` list of vectors spanning the kernel of the jacobian at the bifurcation point. Useful for enforcing the kernel basis used for the normal form.
- `lens::Lens` specify which parameter to take the partial derivative ∂pF
- `scaleζ` function to normalize the kernel basis. Indeed, the kernel vectors are normalized using `norm`, the normal form coefficients can be super small and can imped its analysis. Using `scaleζ = norminf` can help sometimes.
- `autodiff = true` whether to use ForwardDiff for the differentiations. Only used for the codim 2 normal forms (e.g. Bogdanov-Takens (BT), Zero-Hopf (ZH), Hopf-Hopf (HH) points).
- `detailed = Val(true)` whether to compute only a simplified normal form when only basic information is required. This can be useful is cases the computation is "long", for example for a Bogdanov-Takens point. When `Val(false)`, a simplified normal form is returned and some coefficients may not be computed: depending on the bifurcation type, `nf` can be `nothing` or contain only the leading coefficients.
- `bls = MatrixBLS()` specify bordered linear solver. Needed to compute the reduced equation Taylor expansion of Branch/BT points. Indeed, it is required to solve `L⋅u = rhs` where `L` is the jacobian at the bifurcation point, `L` is thus singular and we rely on a bordered linear solver to solve this system.
- `bls_block = bls` specify bordered linear solver when the border has dimension > 1 (1 for `bls`). (see `bls` option above).
- `start_with_eigen = Val(true)` whether to compute the basis of the kernel (the eigenvectors) using the eigensolver (`Val(true)`) or using a bordered linear system (`Val(false)`). The latter can be more robust for large scale problems where the eigensolver fails. It requires `bls`, `bls_adjoint` and possibly `bls_block` to be provided.

# Available method(s)

You can directly call 

    get_normal_form(br, ind_bif ; kwargs...)

which is a shortcut for `get_normal_form(getprob(br), br, ind_bif ; kwargs...)`.

For a `Branch` holding several branches (for example the result of [`multicontinuation`](@ref) from an Nd bifurcation point), select one branch with `br[k]` (or `getbranches(br)[k]`) before computing the normal form.

Once the normal form `nf` has been computed, you can call `predictor(nf, δp)` to obtain an estimate of the bifurcating branch.

# References

[1] Golubitsky, Martin, and David G Schaeffer. Singularities and Groups in Bifurcation Theory. Springer-Verlag, 1985. http://books.google.com/books?id=rrg-AQAAIAAJ.

[2] Kielhöfer, Hansjörg. Bifurcation Theory: An Introduction with Applications to PDEs. Applied Mathematical Sciences 156. Springer, 2003. https://doi.org/10.1007/978-1-4614-0502-3.
"""
function get_normal_form(prob::AbstractBifurcationProblem,
                         br::AbstractBranchResult,
                         id_bif::Int;
                         kwargs...
                        )
    bifpt = br.specialpoint[id_bif]

    if (bifpt.type in (:endpoint,)) || ~(bifpt.type in (:hopf, :cusp, :bt, :gh, :zh, :hh, :bp, :nd, :fold))
        error("Normal form for $(bifpt.type) not implemented.")
    end

    if bifpt.type == :hopf
        return hopf_normal_form(prob, br, id_bif; kwargs...)
    elseif bifpt.type == :cusp
        return cusp_normal_form(prob, br, id_bif; kwargs...)
    elseif bifpt.type == :bt
        return bogdanov_takens_normal_form(prob, br, id_bif; kwargs...)
    elseif bifpt.type == :gh
        return bautin_normal_form(prob, br, id_bif; kwargs...)
    elseif bifpt.type == :zh
        return zero_hopf_normal_form(prob, br, id_bif; kwargs...)
    elseif bifpt.type == :hh
        return hopf_hopf_normal_form(prob, br, id_bif; kwargs...)
    elseif abs(bifpt.δ[1]) == 1 || bifpt.type == :fold # simple branch point
        return get_normal_form1d(prob, br, id_bif; kwargs...)
    end
    return get_normal_formNd(prob, br, id_bif; kwargs...)
end

@inline E(x, ζ, ζ★) = VI.add(x, ζ, -VI.inner(x, ζ★), VI.One())

"""
$(TYPEDSIGNATURES)

Compute the reduced equation based on [1] page 295 and [2].

# Optional arguments
- `detailed::Val{Bool} = Val(true)` whether to compute the reduced equation coefficients.
  With `Val(false)`, only the kernel basis is computed, `nf = nothing` and `ζ★ = 0`.

# References

[1] Golubitsky, Martin, and David G Schaeffer. Singularities and Groups in Bifurcation Theory. Springer-Verlag, 1985, VI.1.d page 295.

[2] Kielhöfer, Hansjörg. Bifurcation Theory: An Introduction with Applications to PDEs. Applied Mathematical Sciences 156. Springer, 2003. doi:10.1007/978-1-4614-0502-3.
"""
function get_normal_form1d(prob::AbstractBifurcationProblem,
                    br::AbstractBranchResult,
                    ind_bif::Int;
                    Teigvec::Type{𝒯eigvec} = _getvectortype(br),
                    nev::Int = length(eigenvalsfrombif(br, ind_bif)),
                    verbose::Bool = false,
                    lens = getlens(br),
                    tol_fold = 1e-3,
                    scaleζ = LA.norm,

                    ζ::Tevecs = nothing,
                    ζ_ad::Tevecs_ad = nothing,

                    bls = MatrixBLS(),
                    bls_adjoint = bls,
                    detailed::Val{detailed_type} = Val(true),
                    start_with_eigen::Val{start_with_eigen_type} = Val(true),
                    ) where {𝒯eigvec, Tevecs, Tevecs_ad, start_with_eigen_type, detailed_type}
    bifpt = br.specialpoint[ind_bif]
    τ = bifpt.τ 
    plens = get_lens_symbol(lens)
    if bifpt.type ∉ (:bp, :fold)
        error("The provided index does not refer to a Branch Point with 1d kernel. The type of the bifurcation is $(bifpt.type). The bifurcation point is $bifpt.")
    end
    if ~(kernel_dimension(bifpt) <= 1)
        error("We only provide normal form computation for simple bifurcation points e.g. when the kernel of the jacobian is 1d. Here, the dimension of the kernel is $(kernel_dimension(bifpt)).")
    end

    verbose && println("━"^53*"\n┌─ Normal form computation for 1d kernel")
    verbose && println("├─ analyse bifurcation at p = ", bifpt.param)

    options = get_newton_options(br)

    p = bifpt.param
    # parameter for vector field
    parbif = set(getparams(br), lens, p)
    # we put the problem back to the state it was
    restore_problem!(prob, bifpt.x, parbif)
    # we need this conversion when running on GPU and loading the branch from the disk
    x0 = convert(𝒯eigvec, saved_solution(bifpt.x))
    𝒯 = VI.scalartype(x0)

    L = jacobian(prob, x0, parbif)

    # "zero" eigenvalue at bifurcation point, it must be real
    λ = real(br.eig[bifpt.idx].eigenvals[bifpt.ind_ev])
    if abs(λ) > 1e-5
        @debug "The zero eigenvalue is not that small λ = $(λ)\nThis can alter the computation of the normal form.\nYou can either refine the point using `newton` or use a more precise bisection by increasing `n_inversion`"
    end
    verbose && println("├─ smallest eigenvalue at bifurcation = ", λ)

    if start_with_eigen_type
        ζ, ζ★, λ★ = _get_kernel_basis_1d_from_eigensolver(prob, br, bifpt, L, λ, scaleζ, geteigensolver(options), nev, verbose, 𝒯eigvec, x0, parbif; ζ, ζ_ad)
    else
        # compute the (right / left) basis vectors of the kernel using a bordered linear system
        L★ = has_adjoint(prob) ? jacobian_adjoint(prob, x0, parbif) : adjoint(L)
        ζ, ζ★ = _get_kernel_basis_1d_from_bls(L, L★, bls, bls_adjoint, x0, 𝒯, scaleζ; verbose)
        ζ = convert(𝒯eigvec, ζ)
        λ★ = conj(λ)
    end

    if ~detailed_type
        return BranchPoint(;x0, τ = bifpt.τ, p = bifpt.param,
                  params = parbif, 
                  lens,
                  ζ,
                  ζ★ = zero(ζ),
                  nf = nothing,
                  type = Symbol("?")
        )
    end

    ζ★ = convert(𝒯eigvec, real(ζ★))

    if ~(abs(VI.inner(ζ, ζ★)) > 1e-10)
        error("We got ζ⋅ζ★ = $((VI.inner(ζ, ζ★))).\nThis dot product should not be zero.\nPerhaps, you can increase `nev` which is currently $nev.")
    end
    ζ★ = VI.scale!!(ζ★, 1 / VI.inner(ζ, ζ★))
    ζ★ = convert(𝒯eigvec, real(ζ★))

    # differentials and projector on Range(L), there are real valued
    R2(dx1, dx2)      = d2F(prob, x0, parbif, dx1, dx2)
    R3(dx1, dx2, dx3) = d3F(prob, x0, parbif, dx1, dx2, dx3)

    verbose && println("┌── Normal form:   a01⋅δ$plens + a02⋅δ$(plens)²/2 + b11⋅x⋅δ$plens + b20⋅x²/2 + b30⋅x³/6")

    # we compute the reduced equation: a⋅(p - pbif) + x⋅(b1⋅(p - pbif) + b2⋅x/2 + b3⋅x^2/6)
    # coefficient of p
    r01 = R01(prob, x0, parbif)
    r02 = R02(prob, x0, parbif)

    a01 = VI.inner(r01, ζ★)
    verbose && println("├─── a01   = ", a01)

    # coefficient of p, Golub. Schaeffer Vol 1 page 33, eq 3.22 (b)
    # -L⋅Ψ01 = r
    Ψ01, _, cv, it  = bls(L, ζ★, ζ, zero(𝒯), E(-r01, ζ, ζ★), zero(𝒯))
    ~cv && @debug "[Normal form Ψ01] Linear solver for J did not converge. it = $it"

    # coefficient of x*p
    r11 = R11(prob, x0, parbif, ζ)
    b11 = VI.inner(r11 .+ R2(ζ, Ψ01), ζ★)

    # coefficient of p² (see markdown)
    R11Ψ = R11(prob, x0, parbif, Ψ01)
    a2v =  r02 .+ 2 .* R11Ψ .+ R2(Ψ01, Ψ01)
    a02 = VI.inner(a2v, ζ★)
    verbose && println("├─── a02   = ", a02)
    verbose && println("├─── b11   = ", b11)

    # coefficient of x^2
    b2v = R2(ζ, ζ)
    b20 = VI.inner(b2v, ζ★)
    verbose && println("├─── b20/2 = ", b20/2)

    # coefficient of x^3, recall b2v = R2(ζ, ζ), Golub. Schaeffer Vol 1 page 33, eq 3.22 (a)
    Ψ20, _, cv, it  = bls(L, ζ★, ζ, zero(𝒯), E(-b2v, ζ, ζ★), zero(𝒯))
    ~cv && @debug "[Normal form Ψ20] Linear solver for J did not converge. it = $it"
    b3v = R3(ζ, ζ, ζ) .+ 3 .* R2(ζ, Ψ20)
    b30 = VI.inner(b3v, ζ★)
    verbose && println("└─── b30/6 = ", b30/6)

    bp = (x0, τ, p, parbif, lens, ζ, ζ★, (;a01, a02, b11, b20, b30, Ψ01, Ψ20), :NA)
    if max(abs(a01), abs(b11)) > 1e-10
        if abs(a01) < tol_fold
            return 100abs(b20/2) < abs(b30/6) ? Pitchfork(bp[begin:end-1]...) : Transcritical(bp...) #!!! TYPE UNSTABLE
        else
            return Fold(bp...)
        end
    else
        typebp = abs(a02) < tol_fold ? :NonQuadraticParameter : :NA
        @reset bp[end] = typebp
        return BranchPoint(bp...)
    end
    # we should never hit this
    return nothing
end

get_normal_form1d(br::Branch{Tkind, Tprob, <: ContResult}, ind_bif::Int; kwargs...) where {Tkind, Tprob} = get_normal_form1d(getprob(br), get_contresult(br), ind_bif; kwargs...)
get_normal_form1d(::Branch{Tkind, Tprob, <: Vector{ <: ContResult}}, ::Int; kwargs...) where {Tkind, Tprob} =
    throw(ArgumentError("This `Branch` holds several branches (`Vector{ContResult}`). Select one with `br[k]` (or `getbranches(br)[k]`) before computing the normal form."))
get_normal_form1d(br::ContResult, ind_bif::Int; kwargs...) = get_normal_form1d(getprob(br), br, ind_bif; kwargs...)

function _trivial_predictor(bp, ds; verbose = false, ampfactor::𝒯 = 1) where {𝒯 <: Number}
    return EquilibriumPredictor(bp.x0,
                                bp.x0 .+ ampfactor .* real.(bp.ζ),
                                bp.p + ds,
                                ampfactor,
                                nothing)
end

"""
$(TYPEDSIGNATURES)

Compute predictions for solution branches near a Transcritical bifurcation point.

This function predicts points on both the trivial and bifurcated branches near a Transcritical
bifurcation based on the normal form coefficients.

# Arguments
- `bp::Transcritical`: Transcritical bifurcation point.
- `ds`: Parameter distance from the bifurcation point. Can be positive or negative. The new parameter value will be `p = bp.p + ds`.

# Keyword Arguments
- `verbose = false`: Display prediction information.
- `ampfactor = 1`: Multiplicative factor for the amplitude prediction.

# Returns
An [`EquilibriumPredictor`](@ref) with the following fields:
- `x0`: predicted point on the trivial solution branch
- `x1`: predicted point on the bifurcated branch (forward direction)
- `xm1`: predicted point on the bifurcated branch (backward direction)
- `pnew`: new parameter value `bp.p + ds`
- `pm1`: backward parameter value `bp.p - ds`
- `dsfactor`: factor applied to `ds`
- `δp`: parameter increment (`pnew - bp.p`)
- `amp`: amplitude of the bifurcated solution (from normal form, uncorrected)
- `p0`: original bifurcation parameter value

# Details
The predictor solves the normal form equation `b1 * ds + b2 * amp / 2 = 0` to determine
the amplitude of the bifurcated branch. The function handles two cases depending on
whether the tangent vector aligns with the critical eigenvector.
"""
function predictor(bp::Union{Transcritical, TranscriticalMap}, 
                    ds::𝒯; 
                    verbose = false, 
                    ampfactor = one(𝒯)) where {𝒯}
    # This is the predictor for the transcritical bifurcation.
    # After computing the normal form, we have an issue.
    # We need to determine if the already computed branch corresponds to the solution x = 0 of the normal form.
    # This leads to the two cases below.
    nf = bp.nf
    τ = bp.τ
    (; b11, b20, Ψ01) = nf
    pnew = bp.p + ds
    # we solve b11 * ds + b20 * amp / 2 = 0
    amp = -2ds * b11 / b20 * ampfactor
    dsfactor = one(𝒯)
    Tx0 = typeof(bp.x0)
    # we enforce ::Tx0 because for StaticArrays, xm1 could be SizedArray as Ψ01 is a view(SArray)

    # x0  next point on the branch
    # x1  next point on the bifurcated branch
    # xm1 previous point on bifurcated branch
    if norm(τ.u) > 0 && abs(LA.dot(bp.ζ, τ.u[eachindex(bp.ζ)])) >= 0.9 * norm(τ.u)
        @debug "Constant predictor in Transcritical"
        x1  = @. bp.x0 + ds * Ψ01 # Golub. Schaeffer Vol 1 page 33, eq 3.22 (b)
        xm1 = bp.x0
        x0  = @. bp.x0 + ds/τ.p * τ.u
    else
        x0  = bp.x0
        x1  = @. bp.x0 + amp * real(bp.ζ) - ds * Ψ01
        xm1 = @. bp.x0 - amp * real(bp.ζ) + ds * Ψ01
    end

    if amp == 0
        amp = convert(𝒯, abs(ds))
        @warn "Singular normal form (`amp = 0`)!! Defaulting to `amp = $amp`."
    end

    verbose && println("──▶ Prediction from Normal form, δp = $(pnew - bp.p), amp = $amp")
    return EquilibriumPredictor(convert(Tx0, x0),
                                convert(Tx0, x1),
                                pnew,
                                amp,
                                (; xm1 = convert(Tx0, xm1), pm1 = bp.p - ds, dsfactor, δp = pnew - bp.p, p0 = bp.p))
end

"""
$(TYPEDSIGNATURES)

This function provides prediction for the zeros of the Pitchfork bifurcation point.

# Arguments
- `bp::Pitchfork` bifurcation point.
- `ds` at with distance relative to the bifurcation point do you want the prediction. Based on the criticality of the Pitchfork, its sign is enforced no matter what you pass. Basically the parameter is `bp.p + abs(ds) * dsfactor` where `dsfactor = ±1` depending on the criticality.

# Optional arguments
- `verbose` display information.
- `ampfactor = 1` factor multiplying prediction.

# Returned values
An [`EquilibriumPredictor`](@ref) with the following fields:
- `x0` trivial solution (which bifurcates)
- `x1` non trivial guess
- `pnew` new parameter value
- `dsfactor` factor which has been multiplied to `abs(ds)` in order to select the correct side of the bifurcation point where the bifurcated branch exists.
- `amp` non trivial zero of the normal form
"""
function predictor(bp::Union{Pitchfork, PitchforkMap}, 
                    ds::𝒯; 
                    verbose = false, 
                    ampfactor = one(𝒯)) where 𝒯
    nf = bp.nf
    (; b11, b30) = nf

    # we need to find the type, supercritical or subcritical
    dsfactor = b11 * b30 < 0 ? 𝒯(1) : 𝒯(-1)
    if true
        # we solve b11 * ds + b30 * amp^2 / 6 = 0
        amp = ampfactor * sqrt(-6abs(ds) * dsfactor * b11 / b30)
        pnew = bp.p + abs(ds) * dsfactor
    # else
    #     # we solve b11 * ds + b30 * amp^2 / 6 = 0
    #     amp = ampfactor * abs(ds)
    #     pnew = bp.p + dsfactor * ds^2 * abs(b30/b11/6)
    end
    if amp == 0
        amp = convert(𝒯, abs(ds))
        @warn "Singular normal form (`amp = 0`)!! Defaulting to `amp = $amp`."
    end
    verbose && println("──▶ Prediction from Normal form, δp = $(pnew - bp.p), amp = $amp")
    x1 = bp.x0 .+ amp .* real.(bp.ζ)
    return EquilibriumPredictor(bp.x0, x1, pnew, amp, (; dsfactor, δp = pnew - bp.p))
end

function predictor(bp::Fold, ::𝒯; verbose = false, ampfactor = one(𝒯)) where 𝒯
    @debug "It seems the point is a Saddle-Node bifurcation.\nThe normal form is a01⋅δμ + b11⋅x⋅δμ + b20⋅x² + b30⋅x³\n with coefficients \n a01 = $(bp.nf.a01), b11 = $(bp.nf.b11), b20 = $(bp.nf.b20), b30 = $(bp.nf.b30)."
    return EmptyPredictor()
end

predictor(br::BranchPoint, args...; k...) = _predictor(br::BranchPoint, args...; k...)
predictor(br::BranchPoint{Tv, Tτ, T, Tpar, Tlens, Tevl, Tevr, Nothing}, args...; k...) where {Tv, Tτ, T, Tpar, Tlens, Tevl, Tevr} = _trivial_predictor(br, args...; k...)

function _predictor(bp::AbstractSimpleBranchPoint, 
                    ds::𝒯; 
                    verbose = false, 
                    ampfactor = one(𝒯)) where {𝒯}
    nf = bp.nf
    τ = bp.τ
    (;a01, a02, b11, b20, b30) = nf
    pnew = bp.p + ds

    ads = abs(ds)
    dsfactor = one(𝒯)
    g(x,p) = (a01 + a02*p/2)*p + (b11*p + b20*x/2 + b30*x^2/6)*x
    Θ = LinRange(0, 2pi, 10_000_000)
    solutions = Vector{𝒯}[]
    θ = Θ[end-1]
    pred_val = g(ads*cos(θ), ads*sin(θ))
    for θ in Θ
        s,c = sincos(θ)
        val = g(ads*c, ads*s)
        if val * pred_val < 0
            push!(solutions, [ads*c, ads*s, θ])
        end
        pred_val = val
    end
    dotps = [VI.inner(τ.u, bp.ζ) * sol[1] + sol[2] * τ.p for sol in solutions]
    I = argmin(abs.(dotps))
    pnew = bp.p + solutions[I][2]
    x1 = bp.x0 .+ solutions[I][1] .* real.(bp.ζ)

    return EquilibriumPredictor(bp.x0, x1, pnew, one(𝒯), (; dsfactor, δp = pnew - bp.p))
end
#━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Base.@kwdef struct NdBPNormalForm{T}
    a01::Array{T, 1}
    a02::Array{T, 1}
    b11::Array{T, 2}
    b20::Array{T, 3}
    b30::Array{T, 4}
end

function (bp::NdBranchPoint)(::Val{:reducedForm}, x::AbstractVector, p::𝒯) where 𝒯
    # dimension of the kernel
    N = length(bp.ζ)
    if N != length(x)
        error("N = $N and length(x) = $(length(x)) should match!")
    end
    out = zero(x .* p)
    nf = bp.nf
    factor = one(𝒯)

    @inbounds for ii in 1:N
        factor = one(𝒯)
        # coefficient p
        out[ii] = p .* (nf.a01[ii] + 0p .* nf.a02[ii] / 2)
        for jj in 1:N
            # coefficient x*p
            out[ii] += p * nf.b11[ii, jj] * x[jj]
            for kk in 1:N
                # coefficients of x^2
                # nf.b20[ii,:,:] is symmetric hence `factor`
                factor = 1//2
                out[ii] += nf.b20[ii, jj, kk] * x[jj] * x[kk] * factor

                for ll in 1:N
                    # coefficients of x^3
                    # nf.b30[ii,:,:,:] is symmetric hence `factor`
                    factor = 1//6
                    out[ii] += nf.b30[ii, jj, kk, ll] * x[jj] * x[kk]  * x[ll] * factor
                end
            end
        end
    end
    return out
end

function (bp::NdBranchPoint)(x::AbstractVector, δp::Real)
    out = bp.x0 .+ x[begin] .* bp.ζ[begin]
    for ii in eachindex(x)[2:end] # TODO start at 2 or begin+1 ??
        out .+= x[ii] .* bp.ζ[ii]
    end
    return out
end

"""
$(TYPEDSIGNATURES)

Print the normal form `bp` with a nice string.
"""
function _get_string(bp::NdBranchPoint, plens = :p; tol = 1e-6, digits = 4)
    nf = bp.nf
    N = length(nf.a01)
    out = ["" for _ in 1:N]

    for ii = 1:N
        if abs(nf.a01[ii]) > tol
            out[ii] *= "$(round(nf.a01[ii]; digits))⋅$plens"
        end
        if abs(nf.a02[ii]) > tol
            out[ii] *= " + $(round(nf.a02[ii]/2; digits))⋅$(plens)²"
        end
        for jj in 1:N
            coeff = round(nf.b11[ii, jj]; digits)
            sp = coeff > 0 ? " + " : " - "
            if abs(coeff) > tol
                out[ii] *= sp * "$(abs(coeff)) * x$jj⋅$plens"
            end
        end

        for jj in 1:N
            for kk in jj:N
                coeff = round(nf.b20[ii,jj,kk] / 2; digits)
                if abs(coeff) > tol
                    if jj == kk
                        out[ii] *= " + $coeff⋅x$(jj)²"
                    else
                        out[ii] *= " + $(round(2coeff; digits))⋅x$jj⋅x$kk"
                    end
                end
            end
        end

        for jj in 1:N
            for kk in jj:N
                for ll in kk:N
                    coeff = round(nf.b30[ii,jj,kk,ll] / 6; digits)
                    sp = coeff > 0 ? " + " : " - "
                    coeff = abs(coeff)
                    if abs(coeff) > tol
                        if jj == kk == ll
                            out[ii] *= sp * "$coeff⋅x$(jj)³"
                        elseif (jj==kk && jj != ll)
                            out[ii] *= sp * "$(round(3coeff; digits))⋅x$(jj)²⋅x$ll"
                        elseif (jj==ll && jj != kk)
                            out[ii] *= sp * "$(round(3coeff; digits))⋅x$(jj)²⋅x$kk"
                        elseif (kk==ll && kk != jj)
                            out[ii] *= sp * "$(round(3coeff; digits))⋅x$(kk)²⋅x$jj"
                        elseif jj < kk < ll
                            out[ii] *= sp * "$(round(6coeff; digits))⋅x$jj⋅x$kk⋅x$ll"
                        end
                    end
                end
            end
        end
    end
    return out
end

function E_nd(x, ζs, ζ★s)
    out = _copy(x)
    for ii in eachindex(ζs)
        out .= out .- VI.inner(x, ζ★s[ii]) .* ζs[ii]
    end
    return out
end

"""
$(TYPEDSIGNATURES)

Compute the reduced equation / normal form for a bifurcation point whose jacobian has a kernel of dimension `N > 1`.

# Arguments
- `prob::AbstractBifurcationProblem`
- `br` result from a call to [`continuation`](@ref)
- `id_bif` index of the bifurcation point in `br.specialpoint`

# Optional arguments
- `detailed::Val{Bool} = Val(true)` whether to compute the normal form coefficients.
  With `Val(false)`, only the biorthogonal kernel basis `ζs`, `ζ★s` is computed and `nf = nothing`.
"""
function get_normal_formNd(prob::AbstractBifurcationProblem,
                            br::AbstractBranchResult,
                            id_bif::Int;
                            Teigvec::Type{𝒯eigvec} = _getvectortype(br),
                            nev::Int = length(eigenvalsfrombif(br, id_bif)),
                            verbose::Bool = false,
                            lens = getlens(br),
                            tol_fold = 1e-3,

                            ζs::Tevecs = nothing, #TODO : unused
                            ζs_ad::Tevecs_ad = nothing,

                            bls_block = MatrixBLS(),
                            bls_block_adjoint = bls_block,

                            start_with_eigen::Val{start_with_eigen_type} = Val(true),
                            detailed::Val{detailed_type} = Val(true),

                            scaleζ = LA.norm
                            ) where {𝒯eigvec, Tevecs, Tevecs_ad, start_with_eigen_type, detailed_type}
    bifpt = br.specialpoint[id_bif]
    τ = bifpt.τ
    prob_vf = prob

    # kernel dimension:
    N::Int = kernel_dimension(bifpt)

    # in case nev = 0 (number of unstable eigenvalues), we increase nev to avoid bug
    nev = max(2N, nev)
    verbose && println("━"^53*"\n──▶ Normal form Computation for a $N-d kernel")
    verbose && println("──▶ analyse bifurcation at p = ", bifpt.param)

    options = get_newton_options(br)

    if ~(bifpt.x isa 𝒯eigvec)
        @error "The type of the equilibrium $(typeof(bifpt.x)) does not match the one of the eigenvectors $(𝒯eigvec).\nYou can keep your choice by using the option `𝒯eigvec` in `get_normal_form` to specify the type of the equilibrum."
    end
    # parameter for vector field
    p = bifpt.param
    parbif = setparam(br, p)
    # we put the problem back to the state it was
    restore_problem!(prob, bifpt.x, parbif)
    # we need this conversion when running on GPU and loading the branch from the disk
    x0 = convert(𝒯eigvec, saved_solution(bifpt.x))
    𝒯 = VI.scalartype(x0)

    L = jacobian(prob_vf, x0, parbif)
    # we invert L repeatedly, so we try to factorize it
    L_fact = L isa AbstractMatrix ? LA.factorize(L) : L # TODO: is it really useful for bordered solvers?

    # "zero" eigenvalues at bifurcation point
    rightEv = br.eig[bifpt.idx].eigenvals
    indev = br.specialpoint[id_bif].ind_ev
    λs = rightEv[indev-N+1:indev]
    verbose && println("──▶ smallest eigenvalues at bifurcation = ", real.(λs))

    if start_with_eigen_type
        # and corresponding eigenvectors
        if Tevecs == Nothing # do we have a basis for the kernel?
            if haseigenvector(br) == false # are the eigenvector saved in the branch?
                @info "No eigenvector recorded, computing them on the fly..."
                # we recompute the eigen-elements if there were not saved during the computation of the branch
                _λ, _ev, _ = geteigensolver(options)(L, max(nev, max(nev, length(rightEv))))
                verbose && (println("──▶ (λs, λs (recomputed)) = "); display(hcat(rightEv, _λ[eachindex(rightEv)])))
                if norm(_λ[eachindex(rightEv)] - rightEv, Inf) > getcontparams(br).tol_stability
                    @warn "We did not find the correct eigenvalues (see 1st col).\nWe found the eigenvalues displayed in the second column:\n $(display(hcat(rightEv, _λ[eachindex(rightEv)]))).\n Difference between the eigenvalues:" display(_λ[eachindex(rightEv)] - rightEv)
                end
                ζs = convert(Vector{𝒯eigvec}, [_copy(geteigenvector(geteigensolver(options), _ev, ii)) for ii in indev-N+1:indev])
            else
                ζs = convert(Vector{𝒯eigvec}, [_copy(geteigenvector(geteigensolver(options), br.eig[bifpt.idx].eigenvecs, ii)) for ii in indev-N+1:indev])
            end
        end

        # it is OK to re-scale at this stage as the basis ζs is not touched anymore, we
        # only adjust ζ★s
        for ζ in ζs; ζ ./= scaleζ(ζ); end

        # extract eigen-elements for transpose(L), needed to build spectral projector
        if Tevecs_ad != Nothing # left eigenvectors are provided by the user
            λ★s = copy(λs)
            ζ★s = _copy.(ζs_ad)
        else
            if is_symmetric(prob)
                λ★s = copy(λs)
                ζ★s = _copy.(ζs)
            else
                L★ = is_symmetric(prob_vf) ? L : (has_adjoint(prob_vf) ? jacobian_adjoint(prob_vf, x0, parbif) : transpose(L))
                ζ★s, λ★s = _get_target_eigenvectors_nd_from_eigensolver(L★, conj.(λs), geteigensolver(options); nev, verbose)
            end
        end
    else
        # compute the basis of the kernel (right / left) using bordered linear systems
        verbose && println("──▶ Compute the kernel basis using a bordered linear system")
        L★ = is_symmetric(prob_vf) ? L : (has_adjoint(prob_vf) ? jacobian_adjoint(prob_vf, x0, parbif) : transpose(L))
        (; ζs, ζ★s) = __get_nd_basis_from_bls(bls_block, bls_block_adjoint, L, L★, x0, 𝒯, N)
        for ζ in ζs; ζ ./= scaleζ(ζ); end
        λ★s = copy(λs)
    end
    ζ★s::Vector{𝒯eigvec} = real.(ζ★s); λ★s = real.(λ★s) # to enforce type stable code
    ζs::Vector{𝒯eigvec}  = real.(ζs);   λs = real.(λs)
    verbose && println("──▶ VP  = ", λs, "\n──▶ VP★ = ", λ★s)

    ζs, ζ★s = biorthogonalise(ζs, ζ★s, verbose)

    if ~detailed_type
        return NdBranchPoint(x0,
                        τ,
                        p,
                        parbif,
                        lens,
                        ζs,
                        ζ★s,
                        nothing, 
                        :none)
    end

    # these differentials should as is work as we are using real valued vectors
    R2(dx1, dx2) = d2F(prob_vf, x0, parbif, dx1, dx2)
    R3(dx1, dx2, dx3) = d3F(prob_vf, x0, parbif, dx1, dx2, dx3)

    # bordered linear solver, it should be multiple and not just 2
    as = (ζ★s[1], ζ★s[2])
    bs = (ζs[1], ζs[2])
    cs = zeros(𝒯, 2, 2)
    # ls = options.linsolver
    # bls(z) = (ls(L, z)[1], 0, true,1) 
    bls(z) = solve_bls_block(bls_block, L, as, bs, cs, z, zeros(𝒯, 2))

    # eigenvector eltype
    𝒯vec = VI.scalartype(ζs[1])

    # coefficients of p
    ∂gᵢ∂p = Vector{𝒯vec}(undef, N)
    r01 = R01(prob, x0, parbif)
    r02 = R02(prob, x0, parbif)
   
    for ii in eachindex(ζ★s)
        ∂gᵢ∂p[ii] = VI.inner(r01, ζ★s[ii])
    end
    verbose && printstyled(color=:green, "──▶ a01 (∂/∂p) = ", ∂gᵢ∂p, "\n")

    # coefficients of x*p and p^2
    ∂²gᵢ∂xⱼ∂pₖ = zeros(𝒯vec, N, N)
    ∂²gᵢ∂p² = zeros(𝒯vec, N)
    for jj in eachindex(ζs)
        r11 = R11(prob, x0, parbif, ζs[jj])
        Ψ01, _, cv, it  = bls(-E_nd(r01, ζs, ζ★s))
        ~cv && @debug "[Normal form Nd Ψ01] linear solver did not converge"
        tmp = r11 .+ R2(ζs[jj], Ψ01)
        for ii in 1:N
            ∂²gᵢ∂xⱼ∂pₖ[ii, jj] = VI.inner(tmp, ζ★s[ii])
        end

        # coefficient of p²
        R11Ψ = R11(prob, x0, parbif, Ψ01)
        a2v = r02 .+ 2 .* R11Ψ .+ R2(Ψ01, Ψ01)
        ∂²gᵢ∂p²[jj] = VI.inner(a2v, ζ★s[jj])
    end
    verbose && (printstyled(color=:green, "\n──▶ a02 (∂²/∂p²)  = \n"); Base.display( ∂²gᵢ∂p² ))
    verbose && (printstyled(color=:green, "\n──▶ b11 (∂²/∂x∂p) = \n"); Base.display( ∂²gᵢ∂xⱼ∂pₖ ))

    # coefficients of x^2
    ∂²gᵢ∂xⱼ∂xₖ = zeros(𝒯vec, N, N, N)
    for jj in 1:N, kk in 1:N
        if kk >= jj
            b2v = R2(ζs[jj], ζs[kk])
            for ii in 1:N
                ∂²gᵢ∂xⱼ∂xₖ[ii, jj, kk] = VI.inner(b2v, ζ★s[ii])
                ∂²gᵢ∂xⱼ∂xₖ[ii, kk, jj] = ∂²gᵢ∂xⱼ∂xₖ[ii, jj, kk]
            end
        end
    end

    if verbose
        printstyled(color=:green, "\n──▶ b20 (∂²/∂x²) = \n")
        for ii in 1:N
            printstyled(color=:blue, "──▶ component $ii\n")
            Base.display( ∂²gᵢ∂xⱼ∂xₖ[ii,:,:] ./ 2)
        end
    end

    # coefficient of x^3
    ∂³gᵢ∂xⱼ∂xₖk∂xₗ = zeros(𝒯vec, N, N, N, N)
    for jj in 1:N, kk in 1:N, ll in 1:N
        if jj==kk==ll || jj==kk || jj<kk<ll
            b3v = R3(ζs[jj], ζs[kk], ζs[ll])

            b2 = E_nd(R2(ζs[ll], ζs[kk]), ζs, ζ★s)
            wst, _, flag, it  = bls(b2)
            ~flag && @debug "[Normal Form Nd (wst)] linear solver did not converge"
            b3v .-= R2(ζs[jj], wst)

            b2 = E_nd(R2(ζs[ll], ζs[jj]), ζs, ζ★s)
            wst, _, flag, it  = bls(b2)
            ~flag && @debug "[Normal Form Nd (wst)] linear solver did not converge"
            b3v .-= R2(ζs[kk], wst)

            b2 = E_nd(R2(ζs[kk], ζs[jj]), ζs, ζ★s)
            wst, _, flag, it  = bls(b2)
            ~flag && @debug "[Normal Form Nd (wst)] linear solver did not converge"
            b3v .-= R2(ζs[ll], wst)

            for ii in 1:N
                c = VI.inner(b3v, ζ★s[ii])
                for I in [
                        (jj, kk, ll),
                        (jj, ll, kk),
                        (kk, jj, ll),
                        (kk, ll, jj),
                        (ll, jj, kk),
                        (ll, kk, jj)
                        ]
                    ∂³gᵢ∂xⱼ∂xₖk∂xₗ[ii, I...] = c
                end
            end
        end
    end
    if verbose
        printstyled(color=:green, "\n──▶ b30 (∂³/∂x³) = \n")
        for ii in 1:N
            printstyled(color=:blue, "──▶ component $ii\n")
            Base.display( ∂³gᵢ∂xⱼ∂xₖk∂xₗ[ii, :, :, :] ./ 6 )
        end
    end

    bp_type = max(norminf(∂gᵢ∂p), norminf(∂²gᵢ∂p²), norminf(∂²gᵢ∂xⱼ∂pₖ)) < tol_fold ? :NonQuadraticParameter :  Symbol("$N-d")   
    return NdBranchPoint(x0,
                         τ,
                         p,
                         parbif,
                         lens,
                         ζs,
                         ζ★s,
                         NdBPNormalForm{𝒯vec}(;a01 = ∂gᵢ∂p,
                                    a02 = ∂²gᵢ∂p²,
                                    b11 = ∂²gᵢ∂xⱼ∂pₖ,
                                    b20 = ∂²gᵢ∂xⱼ∂xₖ,
                                    b30 = ∂³gᵢ∂xⱼ∂xₖk∂xₗ ), 
                         bp_type)
end

get_normal_form(br::AbstractBranchResult, id_bif::Int; kwargs...) = get_normal_form(getprob(br), br, id_bif; kwargs...)
get_normal_form(br::Branch{Tkind, Tprob, <: Vector{ <: ContResult}}, id_bif::Int; kwargs...) where {Tkind, Tprob} =
    throw(ArgumentError("This `Branch` holds several branches (`Vector{ContResult}`). Select one with `br[k]` (or `getbranches(br)[k]`) before computing the normal form."))

# find the zeros of the normal form (reduced equation) on one side of the bifurcation point,
# using deflated newton on the vertices of the hypercube `igs`
function _get_roots_from_red_eqn(bp, _ds, n, 𝒯;
                                 deflation_Op, igs, amp_igs, ampfactor,
                                 nbfailures, optn, normN, perturb, J,
                                 callback = cbMaxNorm(1e100))
    # we need one deflation operator per side of the bifurcation point, careful for aliasing
    deflationOp = deepcopy(deflation_Op)
    prob = BifurcationProblem((z, p) -> perturb(bp(Val(:reducedForm), z, _ds)),
                                (rand(𝒯, n) .- 𝒯(1//2)),
                                nothing)
    if ~isnothing(J)
        @reset prob.VF.J = J
    end

    failures = 0
    u0 = getu0(prob)
    for ci in igs
        if norm(ci) > 0
            u0 .= [ci...] * amp_igs
            outdef1 = solve(prob, deflationOp, optn, Val(:autodiff); normN, callback)
            if converged(outdef1)
                push!(deflationOp, ampfactor .* outdef1.u)
            else
                failures += 1
            end
        end
    end

    failures = 0
    # we allow for nbfailures of nonlinear deflation
    while failures < nbfailures
        outdef1 = solve(prob, deflationOp, optn, Val(:autodiff); normN, callback)
        if converged(outdef1)
            push!(deflationOp, ampfactor .* outdef1.u)
        else
            failures += 1
        end
        u0 .= outdef1.u .+ 𝒯(1//10) .* (rand(𝒯, n) .- 𝒯(1//2))
    end

    return deflationOp.roots
end


"""
$(TYPEDSIGNATURES)

This function provides prediction for what the zeros of the reduced equation / normal form should be for the parameter value `δp`. The algorithm for finding these zeros is based on deflated newton. The initial guesses are the vertices of the hypercube (below `igs`). The method then tries to find zeros of the reduced equation using uniformly distributed guesses.

## Optional arguments
- `verbose` verbose mode
- `ampfactor` amplitude factor applied to each found zero
- `deflation_Op` deflation operator used in the deflated newton
- `nbfailures` number of failures before giving up deflation process
- `perturb` perturb function used in Deflated newton
- `J` jacobian of the reduced equation. It is evaluated with automatic differentiation otherwise.
- `normN` norm used for newton.
- `igs` vector of initial guesses. If not passed, these are the vertices of the hypercube ie {-1,0,1}^n.
- `amp_igs` amplitude factor applied to each initial guess in `igs`
"""
function predictor(bp::NdBranchPoint, δp::𝒯;
                    verbose::Bool = false,
                    ampfactor = one(𝒯),

                    deflation_Op = DeflationOperator(2, 𝒯(1//10), [zeros(𝒯, length(bp.ζ))]; 

                    autodiff = true),
                    nbfailures = 50,
                    maxiter = 100,
                    J = nothing,

                    igs = nothing,
                    amp_igs = 1,
                    normN = norminf,
                    perturb = identity,
                    optn::NewtonPar = NewtonPar(;max_iterations = maxiter, verbose)
                    ) where 𝒯

    # kernel dimension
    n = length(bp.ζ)

    # initial guesses for newton
    if isnothing(igs)
        igs = Iterators.product((-one(𝒯):convert(𝒯, 1//2):one(𝒯) for _= 1:n)...)
    end
    callback = cbMaxNorm(1e100)

    rootsNFm = _get_roots_from_red_eqn(bp, -abs(δp), n, 𝒯; deflation_Op, igs, amp_igs, ampfactor, nbfailures, optn, normN, perturb, J, callback)
    rootsNFp = _get_roots_from_red_eqn(bp, abs(δp), n, 𝒯; deflation_Op, igs, amp_igs, ampfactor, nbfailures, optn, normN, perturb, J, callback)
    println("\n──▶ BS from Non simple branch point")
    printstyled(color=:green, "──▶ we find $(length(rootsNFm)) (resp. $(length(rootsNFp))) roots before (resp. after) the bifurcation point counting the trivial solution (reduced equation).\n    These need to be transformed as solutions of the full functional.\n")
    return (before = rootsNFm, after = rootsNFp)
end
#━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
@with_kw struct HopfNormalForm{𝒯, 𝒯a, 𝒯b}
    a::𝒯 = missing
    b::𝒯 = missing
    Ψ001::𝒯a = missing
    Ψ110::𝒯b = missing
    Ψ200::𝒯b = missing
end

"""
$(TYPEDSIGNATURES)

Compute the Hopf normal form.

# Arguments
- `prob::AbstractBifurcationProblem` bifurcation problem
- `pt::Hopf` Hopf bifurcation point
- `ls` linear solver

# Optional arguments
- `verbose` bool to print information
- `L` jacobian
"""
function __hopf_normal_form(prob::AbstractBifurcationProblem, 
                            pt::Hopf, 
                            ls::AbstractLinearSolver; 
                            verbose::Bool = false,
                            L = nothing,
                            Mass = IdentityOperator())
    (;x0, p, lens, ω, ζ, ζ★) = pt
    parbif = set(pt.params, lens, p)
    cζ = conj(ζ)

    if ~(dot_with_mass(ζ★, Mass, ζ) ≈ 1)
        ζ★ ./= _normalize_for_hopf(ζ★, Mass, ζ)
    end

    # jacobian at the bifurcation point
    # do not recompute it if passed
    if isnothing(L)
        L = jacobian(prob, x0, parbif)
    end

    # we use ---Maps to be able to call on complex valued arrays
    R2 = BilinearMap( (dx1, dx2)      -> d2F(prob, x0, parbif, dx1, dx2) ./2)
    R3 = TrilinearMap((dx1, dx2, dx3) -> d3F(prob, x0, parbif, dx1, dx2, dx3) ./6 )
    r01 = R01(prob, x0, parbif)

    # −L⋅Ψ001 = R01 #AD
    Ψ001, cv, it = ls(L, -r01)
    ~cv && @debug "[Hopf Ψ001] Linear solver for J did not converge. it = $it"

    # a = ⟨R11(ζ) + 2R20(ζ, Ψ001), ζ∗⟩
    av = R11(prob, x0, parbif, ζ) .+ 2 .* R2(ζ, Ψ001)
    a = VI.inner(av, ζ★)

    # (2iω⋅Mass − L)⋅Ψ200 = R20(ζ, ζ)
    R20 = R2(ζ, ζ)
    so = ShiftedOperator(J = MassAndJacobian(Mass, L), a₀ = Complex(0, 2ω), a₁ = -1)
    Ψ200, cv, it = ls(so, R20)
    ~cv && @debug "[Hopf Ψ200] Linear solver for J did not converge. it = $it"

    # −L⋅Ψ110 = 2R20(ζ, cζ)
    R20 = 2 .* R2(ζ, cζ)
    Ψ110, cv, it = ls(L, -R20)
    ~cv && @debug "[Hopf Ψ110] Linear solver for J did not converge. it = $it"

    # b = ⟨2R20(ζ, Ψ110) + 2R20(cζ, Ψ200) + 3R30(ζ, ζ, cζ), ζ∗⟩)
    bv = 2 .* R2(ζ, Ψ110) .+ 2 .* R2(cζ, Ψ200) .+ 3 .* R3(ζ, ζ, cζ)
    b = VI.inner(bv, ζ★)

    verbose && println((;a, b))
    @reset pt.nf = HopfNormalForm(;a, b, Ψ110, Ψ001, Ψ200)
    if real(b) < 0
        pt.type = :SuperCritical
    elseif real(b) > 0
        pt.type = :SubCritical
    else
        pt.type = :Singular
    end
    verbose && printstyled(color = :red,"──▶ Hopf bifurcation point is: ", pt.type, "\n")
    return pt
end

"""
$(TYPEDSIGNATURES)

Compute the Hopf normal form.

# Arguments
- `prob::AbstractBifurcationProblem` bifurcation problem
- `br` branch result from a call to [`continuation`](@ref)
- `ind_hopf` index of the bifurcation point in `br`

# Optional arguments
- `nev::Int` number of eigenvalues to compute to estimate the spectral projector
- `verbose::Bool` bool to print information
- `lens` parameter axis
- `detailed::Val{Bool} = Val(true)` compute a simplified normal form or not
- `Teigvec` vector type of the eigenvectors
- `start_with_eigen = Val(true)` start with the eigen basis from the eigensolver. In case `Val(false)` is pased, the eigenbasis is computed using a bordered linear system.
- `scaleζ = norm` norm to normalise the eigenvectors

# Available method

Once the normal form `hopfnf` has been computed, you can call `predictor(hopfnf, ds)` to obtain an estimate of the bifurcating periodic orbit, note that this predictor is second order accurate.
"""
function hopf_normal_form(prob::AbstractBifurcationProblem,
                          br::AbstractBranchResult,
                          ind_hopf::Int;
                          Teigvec::Type{𝒯eigvec} = _getvectortype(br),
                          nev::Int = length(eigenvalsfrombif(br, ind_hopf)),
                          verbose::Bool = false,
                          lens = getlens(br),
                          detailed::Val{detailed_type} = Val(true),
                          start_with_eigen::Val{start_with_eigen_type} = Val(true),
                          scaleζ = LA.norm,
                          bls = MatrixBLS(),
                          bls_adjoint = bls) where {detailed_type, 𝒯eigvec, start_with_eigen_type}
    if ~(br.specialpoint[ind_hopf].type == :hopf)
        error("The provided index does not refer to a Hopf Point")
    end

    verbose && println("━"^53*"\n──▶ Hopf normal form computation")
    options = get_newton_options(br)

    # bifurcation point
    bifpt = br.specialpoint[ind_hopf]

    # parameter for vector field
    p = bifpt.param
    parbif = setparam(br, p)
    # we put the problem back to the state it was
    restore_problem!(prob, bifpt.x, parbif)
    # we need this conversion when running on GPU and loading the branch from the disk
    x0 = convert(𝒯eigvec, saved_solution(bifpt.x))

    eig_data = br.eig[bifpt.idx]

    # eigenvalue
    λ = eig_data.eigenvals[bifpt.ind_ev]
    ω = imag(λ)
    if ω < 0 # important for a positive period in the predictor
        ω = abs(ω); λ = conj(λ)
    end
    L = jacobian(prob, x0, parbif)

    # right eigenvector
    ζ = if haseigenvector(br) 
            _copy(geteigenvector(geteigensolver(options), eig_data.eigenvecs, bifpt.ind_ev))
        else
            if start_with_eigen_type
                # we recompute the eigen-elements if there were not saved during the computation of the branch
                _get_target_eigenvector_from_eigensolver(L, λ, geteigensolver(options); nev, verbose)[1]
            else
                nothing
            end
    end

    if ~isnothing(ζ)
        VI.scale!(ζ, 1 / scaleζ(ζ))
    end

    if ~detailed_type
        return Hopf(x0, bifpt.τ, bifpt.param,
                  ω,
                  parbif, lens,
                  ζ, zero(ζ),
                  HopfNormalForm(),
                Symbol("?")
        )
    end

    if is_mass_matrix_constant(prob) == false
        error("Non constant mass matrix not taken into account!")
    end

    Mass = getmassmatrix(prob, x0, parbif) # mass matrix (DAE) handling
    Mass★ = has_massmatrix_adjoint(prob) ? getmassmatrix_adjoint(prob, x0, parbif) : adjoint(Mass)
    if ~(Mass isa IdentityOperator)
        if start_with_eigen_type
            error("hopf_normal_form with `start_with_eigen = Val(true)` is not supported for a problem with a mass matrix (DAE): " *
                  "the eigen-computation would ignore `M`. Please pass `start_with_eigen = Val(false)` so that the (right/left) " *
                  "eigenvectors are computed with a bordered linear system on the pencil `(J - iωM)`.")
        end
    end

    # left eigen-elements
    L★ = has_adjoint(prob) ? jacobian_adjoint(prob, x0, parbif) : adjoint(L)
    if start_with_eigen_type
        ζ★, λ★ = _get_target_eigenvector_from_eigensolver(L★, conj(λ), geteigensolver(options); nev, verbose)
    else
        _tmp_vector_complex =  VI.scale(_copy(x0), one(Complex{VI.scalartype(x0)}))
        a = _randn(_tmp_vector_complex); VI.scale!(a, 1 / scaleζ(a))
        b = _randn(_tmp_vector_complex); VI.scale!(b, 1 / scaleζ(b))
        (; v, w) = __compute_bordered_vectors_hopf(bls, bls_adjoint, Mass, Mass★, L, L★, ω, a, b, VI.zerovector(a))
        ζ = v; ζ★ = w
        λ★ = conj(λ)
        VI.scale!(ζ, 1 / scaleζ(ζ))
    end

    # check that λ★ ≈ conj(λ)
    abs(λ + λ★) > 1e-2 && @debug "[Hopf normal form] We did not find the left eigenvalue for the Hopf point to be very close to the imaginary part:\nλ  ≈ $λ,\nλ★ ≈ $λ★\nYou can perhaps increase the number of computed eigenvalues, the current number is nev = $nev"

    # normalise left eigenvector
    ζ★ ./= _normalize_for_hopf(ζ★, Mass, ζ)
    if ~(dot_with_mass(ζ★, Mass, ζ) ≈ 1)
        error("Error of precision in normalization, got: $(dot_with_mass(ζ★, Mass, ζ)) ≈ 1")
    end

    hopfpt = Hopf(x0, bifpt.τ, bifpt.param,
                  ω,
                  parbif, lens,
                  ζ, ζ★,
                  HopfNormalForm(a = missing,
                                 b = missing,
                               Ψ110 = missing,
                               Ψ001 = missing,
                               Ψ200 = missing
                        ),
                Symbol("?")
        )
    return __hopf_normal_form(prob, hopfpt, options.linsolver ; verbose, L, Mass)
end

"""
$(TYPEDSIGNATURES)

This function provides prediction for the periodic orbits branching off the Hopf bifurcation point. If the hopf normal form does not contain the `a, b` coefficients, then a guess if formed with the eigenvector and `ampfactor`. In case it does, a second order predictor is computed.

# Arguments
- `bp::Hopf` bifurcation point
- `ds` at with distance relative to the bifurcation point do you want the prediction. Can be negative. Basically the new parameter is `p = bp.p + ds`.

# Optional arguments
- `verbose` display information
- `ampfactor = 1` factor multiplied to the amplitude of the periodic orbit.

# Returned values
- `t -> orbit(t)` 2π periodic function guess for the bifurcated orbit.
- `amp` amplitude of the guess of the bifurcated periodic orbits.
- `ω` frequency of the periodic orbit (corrected with normal form coefficients)
- `period` of the periodic orbit (corrected with normal form coefficients)
- `p` new parameter value
- `dsfactor` factor which has been multiplied to `abs(ds)` in order to select the correct side of the bifurcation point where the bifurcated branch exists.
"""
function predictor(hp::Hopf, ds; ampfactor = 1)
    𝒯 = VI.scalartype(hp.x0)
    # get the normal form
    nf = hp.nf
    amp::𝒯 = ω::𝒯 = pnew::𝒯 = 0
    if ~ismissing(nf.a) && ~ismissing(nf.b)
        (;a, b) = nf

        if abs(real(b)) < 1e-10
            @error "The Lyapunov coefficient is nearly zero:\nb = $b.\nThe Hopf predictor may be unreliable."
        end

        # we need to find the type, supercritical or subcritical
        dsfactor = real(a) * real(b) < 0 ? 1 : -1
        dsnew::𝒯 = abs(ds) * dsfactor
        pnew = hp.p + dsnew

        # we solve a * ds + b * amp^2 = 0
        amp = ampfactor * sqrt(-dsnew * real(a) / real(b))

        # correction to Hopf Frequency
        ω = hp.ω + (imag(a) - imag(b) * real(a) / real(b)) * ds
        Ψ001 = nf.Ψ001
        Ψ110 = nf.Ψ110
        Ψ200 = nf.Ψ200
    else
        amp = ampfactor
        ω = hp.ω
        pnew = hp.p + ds
        Ψ001 = zero(hp.x0) # must be real
        Ψ110 = zero(hp.ζ)
        Ψ200 = zero(hp.ζ)
        dsfactor = 1
    end
    A(t) = amp * cis(t)

    if abs(ω - hp.ω) / abs(ω) > abs(ds)
        @warn "Very stiff bifurcation. Second order predictor gives ω = $ω compared to hopf frequency $(hp.ω)"
    end

    # make the predictor type-stable
    orbit = let Ψ001=Ψ001, Ψ110=Ψ110, Ψ200=Ψ200
        t -> hp.x0 .+ 
                    2 .* real.(hp.ζ .* A(t)) .+
                    ds .* Ψ001 .+
                    abs2(A(t)) .* real.(Ψ110) .+
                    2 .* real.(A(t)^2 .* Ψ200)
    end

    return (;
            orbit = orbit ,
            Ψ001,
            amp = 2amp,
            ω = ω,
            period = abs(2pi / ω),
            p = pnew,
            dsfactor)
end
#━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
"""
$(TYPEDSIGNATURES)

Computation of the period doubling normal form for maps based on the following articles.

The `BifurcationProblem` must represent xₙ₊₁ = F(xₙ, pars).

## References
[1] James. “Centre Manifold Reduction for Quasilinear Discrete Systems.” Journal of Nonlinear Science 13, no. 1 (February 2003): 27–63. https://doi.org/10.1007/s00332-002-0525-x.

[2] Kuznetsov, Yuri A. Elements of Applied Bifurcation Theory. Vol. 112. Applied Mathematical Sciences. Cham: Springer International Publishing, 2023. https://doi.org/10.1007/978-3-031-22007-4. on page 202
"""
function period_doubling_normal_form(prob::AbstractBifurcationProblem,
                                     pt::PeriodDoubling, 
                                     ls::AbstractLinearSolver;
                                     detailed::Val{detailed_type} = Val(true),
                                     verbose::Bool = false) where {detailed_type}
    if ~detailed_type; return pt; end

    (;x0, p, lens) = pt
    parbif = set(pt.params, lens, p)
    ζ = pt.ζ |> real
    ζ★ = pt.ζ★ |> real

    abs(VI.inner(ζ, ζ)  - 1) > 1e-5 && @warn "[PD-NF] eigenvector for multiplier -1 not normalized, dot = $(VI.inner(ζ, ζ))"
    abs(VI.inner(ζ★, ζ) - 1) > 1e-5 && @warn "[PD-NF] adjoint eigenvector for multiplier -1 not normalized, dot = $(VI.inner(ζ★, ζ))"

    # jacobian at the bifurcation point
    J = jacobian(prob, x0, parbif)
    so = ShiftedOperator(;J, a₀ = -1)

    # we use BilinearMap to be able to call on complex valued arrays
    R2 = BilinearMap( (dx1, dx2)      -> d2F(prob, x0, parbif, dx1, dx2) )
    R3 = TrilinearMap((dx1, dx2, dx3) -> d3F(prob, x0, parbif, dx1, dx2, dx3)  )
    E(x) = x .- VI.inner(ζ★, x) .* ζ

    # coefficient of x*p
    r01 = R01(prob, x0, parbif)
    r11 = R11(prob, x0, parbif, ζ)

    # (I − L)⋅Ψ01 = R01
    # no need for bordered linear solver since L has eigenvalue -1 (I-L is invertible) 
    # and 0 (for PRM; 1 is not a VP of dΠ)
    # Also, (I − L)⋅Ψ01 = E(R01) makes the PD normal form phase dependent it seems, so let's not do it.
    Ψ01, cv, it = ls(so, VI.scale(r01, -1))
    ~cv && @debug "[PD Ψ01] Linear solver for J did not converge. it = $it"
    a = VI.inner(ζ★, r11 .+ R2(ζ, Ψ01))
    verbose && println("──▶ Normal form:   x⋅(-1+ a⋅δμ + b₃⋅x²)")
    verbose && println("──▶ a  = ", a)

    # coefficient of x^3
    # b = < ζ★, 3R2(h20, ζ) + R3(ζ, ζ, ζ) >
    # (I - L)⋅h20 = B(ζ, ζ)
    h2v = R2(ζ, ζ)
    h20, cv, it = ls(so, h2v) # h20 = (L - I) \ h2v
    ~cv && @debug "[PD h20] Linear solver for J did not converge. it = $it"
    b3v = R3(ζ, ζ, ζ) .- 3 .* R2(ζ, h20)
    b = VI.inner(ζ★, b3v) / 6
    verbose && println("──▶ b₃ = ", b)

    nf = (a = a, b3 = b)
    # the second iterate of the normal for is x → -x - 2b₃⋅x³
    if real(b) > 0
        type = :SuperCritical
    elseif real(b) < 0
        type = :SubCritical
    else
        type = :Singular
    end
    verbose && printstyled(color = :red,"──▶ Period-doubling bifurcation point is: ", type, "\n")
    return setproperties(pt; nf, type)
end

function predictor(pd::PeriodDoubling, δp; verbose::Bool = false, ampfactor = 1 )
    # the normal form is f(x) = x*(c*x^2 + ∂p - 1)
    # we find f²(x) = (∂p - 1)^2*x + (c*(∂p - 1)^3 + (∂p - 1)*c)*x^3
    #               = (1-2∂p)x - 2cx^3 + h.o.t.
    # the predictor is sqrt(-c*(∂p^3 - 3*∂p^2 + 4*∂p - 2)*∂p*(∂p - 2))/(c*(∂p^3 - 3*∂p^2 + 4*∂p - 2))
    c = pd.nf.b3
    ∂p = pd.nf.a * δp
    if c * ∂p > 0
        ∂p *= -1
        δp *= -1
    end
    x1 = abs(sqrt(-c*(∂p^3 - 3*∂p^2 + 4*∂p - 2)*∂p*(∂p - 2))/(c*(∂p^3 - 3*∂p^2 + 4*∂p - 2)))
    return (;x0 = zero(x1), x1, δp)
end
#━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
"""
$(TYPEDSIGNATURES)

Compute the Neimark-Sacker normal form.

# Arguments
- `prob::AbstractBifurcationProblem` bifurcation problem
- `pt::NeimarkSacker` Neimark-Sacker bifurcation point
- `ls` linear solver

# Optional arguments
- `verbose` bool to print information
"""
function neimark_sacker_normal_form(prob::AbstractBifurcationProblem, 
                            pt::NeimarkSacker,
                            ls::AbstractLinearSolver;
                            detailed::Val{detailed_type} = Val(true),
                            verbose::Bool = false) where {detailed_type}
    if ~detailed_type; return pt; end

    (;x0, p, lens, ω, ζ, ζ★) = pt
    parbif = set(pt.params, lens, p)
    cζ = conj.(pt.ζ)

    # jacobian at the bifurcation point
    J = jacobian(prob, x0, parbif)

    # we use ---Maps to be able to call on complex valued arrays
    R11m = LinearMap(  dx             -> R11(prob, x0, parbif, dx))
    R2 = BilinearMap( (dx1, dx2)      -> d2F(prob, x0, parbif, dx1, dx2) )
    R3 = TrilinearMap((dx1, dx2, dx3) -> d3F(prob, x0, parbif, dx1, dx2, dx3) )

    a = nothing

    # (I−L)⋅Ψ001 = R001
    # no need for bordered linear solver
    R001 = R01(prob, x0, parbif)
    Ψ001, cv, it = ls(ShiftedOperator(;J, a₁ = -1), VI.scale(R001, -1))
    ~cv && @debug "[NS Ψ001] Linear solver for J did not converge. it = $it"

    # a = ⟨R11(ζ) + 2R20(ζ,Ψ001), ζ★⟩
    av = R11m(ζ)
    av .+= 2 .* R2(ζ, Ψ001)
    a = VI.inner(ζ★, av) * cis(-ω)
    verbose && println("──▶ a  = ", a)

    # (exp(2iω) − L)⋅Ψ200 = R20(ζ, ζ)
    R20 = R2(ζ, ζ)
    Ψ200, cv, it = ls(ShiftedOperator(;J, a₀ = cis(2ω), a₁ = -1), R20)
    ~cv && @debug "[NS Ψ200] Linear solver for J did not converge. it = $it"
    # @assert Ψ200 ≈ (exp(Complex(0, 2ω))*I - L) \ R20

    # (I − L)⋅Ψ110 = 2R20(ζ, cζ)
    R20 = 2 .* R2(ζ, cζ)
    Ψ110, cv, it = ls(ShiftedOperator(;J, a₀ = -1), -R20)
    ~cv && @debug "[NS Ψ110] Linear solver for J did not converge. it = $it"

    # b = ⟨2R20(ζ, Ψ110) + 2R20(cζ, Ψ200) + 3R30(ζ, ζ, cζ), ζ∗⟩)
    bv = 2 .* R2(ζ, Ψ110) .+ 2 .* R2(cζ, Ψ200) .+ 3 .* R3(ζ, ζ, cζ)
    b = VI.inner(ζ★, bv) * cis(-ω) / 2
    b /= 6

    # return coefficients of the normal form
    verbose && println((a = a, b = b))
    @reset pt.nf = (a = a, b = b)
    if real(b) < 0
        pt.type = :SuperCritical
    elseif real(b) > 0
        pt.type = :SubCritical
    else
        pt.type = :Singular
    end
    verbose && printstyled(color = :red, "──▶ Neimark-Sacker bifurcation point is: ", pt.type, "\n")
    return pt
end

"""
$(TYPEDSIGNATURES)

Compute the Neimark-Sacker normal form.

# Arguments
- `prob::AbstractBifurcationProblem` bifurcation problem
- `br` branch result from a call to [`continuation`](@ref)
- `ind_ns` index of the bifurcation point in `br`

# Optional arguments
- `nev` number of eigenvalues to compute to estimate the spectral projector (defaults to `length(eigenvalsfrombif(br, ind_ns))`)
- `verbose` bool to print information
- `detailed = true` compute the coefficient a in the normal form
- `Teigvec` vector type of the eigenvectors
- `scaleζ = norm` norm to normalise the eigenvectors

"""
function neimark_sacker_normal_form(prob::AbstractBifurcationProblem,
                    br::AbstractBranchResult,
                    ind_ns::Int;
                    nev::Int = length(eigenvalsfrombif(br, ind_ns)),
                    verbose::Bool = false,
                    lens = getlens(br),
                    Teigvec::Type = _getvectortype(br),
                    detailed = true,
                    scaleζ = LA.norm)

    verbose && println("━"^53*"\n──▶ Neimark-Sacker normal form computation")

    options = get_newton_options(br)

    # bifurcation point
    bifpt = br.specialpoint[ind_ns]

    # parameter for vector field
    p = bifpt.param
    parbif = set(getparams(br), lens, p)
    # we put the problem back to the state it was
    restore_problem!(prob, bifpt.x, parbif)
    # we need this conversion when running on GPU and loading the branch from the disk
    x0 = convert(Teigvec, saved_solution(bifpt.x))

    eigRes = br.eig

    # eigenvalue
    λ = eigRes[bifpt.idx].eigenvals[bifpt.ind_ev]
    ω = imag(λ)
    L = jacobian(getprob(br), x0, parbif)

    # right eigenvector
    if haseigenvector(br) == false
        # we recompute the eigen-elements if there were not saved during the computation of the branch
        _λ, _ev, _ = geteigensolver(options)(L, bifpt.ind_ev + 2)
        if ~(_λ[bifpt.ind_ev] ≈ λ)
            error("We did not find the correct eigenvalue $λ. We found $(_λ).\nIf you use aBS, pass a higher `nev` (number of eigenvalues) to be computed. Currently it is `nev` = $nev")
        end
        ζ = geteigenvector(geteigensolver(options), _ev, bifpt.ind_ev)
    else
        ζ = copy(geteigenvector(geteigensolver(options), br.eig[bifpt.idx].eigenvecs, bifpt.ind_ev))
    end
    ζ ./= scaleζ(ζ)

    # left eigen-elements
    L★ = has_adjoint(prob) ? jacobian_adjoint(prob, x0, parbif) : adjoint(L)
    ζ★, λ★ = _get_target_eigenvector_from_eigensolver(L★, conj(λ), geteigensolver(options); nev, verbose)

    # check that λ★ ≈ conj(λ)
    abs(λ + λ★) > 1e-2 && @warn "We did not find the left eigenvalue for the Neimark-Sacker point to be very close to the imaginary part:\nλ ≈ $λ,\nλ★ ≈ $λ★?\n You can perhaps increase the (argument) number of computed eigenvalues, the number is `nev` = $nev."

    # normalise left eigenvector
    ζ★ ./= LA.dot(ζ, ζ★)
    if ~(LA.dot(ζ, ζ★) ≈ 1)
        error("Error of precision in normalization.")
    end

    nspt = NeimarkSacker(x0, bifpt.τ, bifpt.param,
        ω,
        parbif, lens,
        ζ, ζ★,
        (a = zero(Complex{VI.scalartype(x0)}), b = zero(Complex{VI.scalartype(x0)}) ),
        :SuperCritical
    )
    return neimark_sacker_normal_form(prob, nspt, options.linsolver ; verbose, detailed)
end
#━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
"""
$(TYPEDSIGNATURES)

Compute a normal form based on Golubitsky, Martin, David G Schaeffer, and Ian Stewart. Singularities and Groups in Bifurcation Theory. New York: Springer-Verlag, 1985, VI.1.d page 295.

# Note
We could have copied the implementation of `get_normal_form1d` but we would have to redefine the jacobian which, for shooting problems, might sound a bit hacky. Nevertheless, it amounts to applying the same result to G(x) ≡ F(x) - x. Hence, we only chnage the linear solvers below.
"""
function get_normal_form1d_maps(prob::AbstractBifurcationProblem,
                    bp::BranchPointMap,
                    ls::AbstractLinearSolver;
                    verbose = false,
                    tol_fold = 1e-3,
                    scaleζ = LA.norm)

    verbose && println("━"^53*"\n┌─ Normal form Computation for 1d kernel")
    verbose && println("├─ analyse bifurcation at p = ", bp.p)

    (;x0, p, lens) = bp
    parbif = bp.params
    ζ = bp.ζ |> real
    ζ★ = bp.ζ★ |> real

    abs(LA.dot(ζ, ζ)  - 1) > 1e-5 && @warn "eigenvector for multiplier 1 not normalized, dot = $(LA.dot(ζ, ζ))"
    abs(LA.dot(ζ★, ζ) - 1) > 1e-5 && @warn "adjoint eigenvector for multiplier 1 not normalized, dot = $(LA.dot(ζ★, ζ))"

    # jacobian at bifurcation point
    J = jacobian(prob, x0, parbif)
    so = ShiftedOperator(;J, a₀ = -1)

    if abs(LA.dot(ζ, ζ★)) <= 1e-10
        error("We got ζ⋅ζ★ = $((LA.dot(ζ, ζ★))). This dot product should not be zero")
    end
    ζ★ ./= LA.dot(ζ, ζ★)

    # differentials and projector on Range(L), there are real valued
    R2(dx1, dx2)      = d2F(prob, x0, parbif, dx1, dx2)
    R3(dx1, dx2, dx3) = d3F(prob, x0, parbif, dx1, dx2, dx3)
    E(x) = x .- LA.dot(x, ζ★) .* ζ

    # we compute the reduced equation: 
    #         x + a⋅(p - pbif) + x⋅(b1⋅(p - pbif) + b2⋅x/2 + b3⋅x^2/6)

    # coefficient of p
    r01 = R01(prob, x0, parbif)
    a01 = LA.dot(r01, ζ★)

    Ψ01, cv, it = ls(so, E(r01))
    ~cv && @debug "[Normal form Ψ01] Linear solver for J did not converge. it = $it"

    verbose && println("┌── Normal form:   a01⋅δμ + b11⋅x⋅δμ + b20⋅x²/2 + b30⋅x³/6")
    verbose && println("├─── a01    = ", a01)

    # coefficient of x*p
    r11 = R11(prob, x0, parbif, ζ)
    b11 = LA.dot(r11 .- R2(ζ, Ψ01), ζ★)
    verbose && println("├─── b11   = ", b11)

    # coefficient of x^2
    b2v = R2(ζ, ζ)
    b20 = LA.dot(b2v, ζ★)
    verbose && println("├─── b20/2 = ", b20/2)

    # coefficient of x^3, recall b2v = R2(ζ, ζ)
    wst, cv, it = ls(so, E(b2v)) # Golub. Schaeffer Vol 1 page 33, eq 3.22
    ~cv && @debug "[Normal form wst] Linear solver for J did not converge. it = $it"
    b3v = R3(ζ, ζ, ζ) .- 3 .* R2(ζ, wst)
    b30 = LA.dot(b3v, ζ★)
    verbose && println("└─── b30/6 = ", b30/6)

    bp_args = (x0, bp.τ, p, parbif, lens, ζ, ζ★, (; a01, a02 = missing, b11, b20, b30, Ψ01, wst), :NA)
    if abs(a01) < tol_fold #MAKES IT TYPE UNSTABLE
        return 100abs(b20/2) < abs(b30/6) ? PitchforkMap(bp_args[begin:end-1]...) : TranscriticalMap(bp_args...)
    else
        return Fold(bp_args...)
    end
end

#━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
"""
$(TYPEDSIGNATURES)

[Internal] Compute the right/left eigenvectors `(ζ0, ζ★0)` and the generalized
eigenvectors `(ζ1, ζ★1)` of the jacobian `J` associated with the (double, defective)
real eigenvalue `λ`. The vectors satisfy

J⋅ζ0 = λ⋅ζ0,   J⋅ζ1 = λ⋅ζ1 + ζ0 (up to a multiple of ζ0),   ⟨ζ★0, ζ0⟩ = 0

using bordered systems solved with `bls` and `bls_adjoint`. `x0` is used to
allocate the work vectors with the correct container type. For a matrix-free
jacobian `J`, provide the adjoint operator `Jᵗ`.
"""
function _get_jordan_block2(J, x0, λ::𝒯,
                                      bls::AbstractBorderedLinearSolver = MatrixBLS(),
                                      bls_adjoint::AbstractBorderedLinearSolver = bls,
                                      Jᵗ = nothing) where {𝒯 <: Number}
    z = VI.zerovector(x0, 𝒯)

    a = _randn(z); VI.scale!(a, 1 / LA.norm(a))
    b = _randn(z); VI.scale!(b, 1 / LA.norm(b))

    Jᵗ = isnothing(Jᵗ) ? adjoint(J) : Jᵗ

    L = ShiftedOperator(; J, a₀ = -λ, a₁ = one(𝒯))
    L★ = ShiftedOperator(; J = Jᵗ, a₀ = -λ, a₁ = one(𝒯))

    (; q0, p1) = _get_kernel_pair_from_bls(L, L★, bls, bls_adjoint, a, b, z, 𝒯)
    ζ0 = real(q0)
    VI.scale!(ζ0, 1 / LA.norm(ζ0))
    w0 = real(p1)
    VI.scale!(w0, 1 / LA.norm(w0))

    (; q1, p0) = _get_generalized_pair_from_bls(L, L★, bls, bls_adjoint, ζ0, w0, 𝒯)
    ζ1 = real(q1)
    ζ1 .-= LA.dot(ζ0, ζ1) .* ζ0
    ζ★1 = real(p0)

    μ = LA.dot(ζ0, ζ★1)
    abs(μ) < 1e-10 && error("We found ⟨ζ0, ζ★1⟩ = $μ ≈ 0. The eigenvector extraction from the bordered system failed.")
    ζ★0 = VI.scale(w0, 1 / μ)
    ζ★1 = (ζ★1 .- LA.dot(ζ★1, ζ1) .* ζ★0) ./ μ
    return ζ0, ζ1, ζ★0, ζ★1
end

"""
$(TYPEDSIGNATURES)

[Internal] Compute a complex pair of (right/left) eigenvectors of the jacobian
`J` for the eigenvalue closest to the (complex) target `λtarget` based on an eigensolver.
"""
function _get_target_eigenvectors_from_eigensolver_maps(J, λtarget::Number;
                                      eigsolver = DefaultEig(),
                                      nev = 3,
                                      Jᵗ = nothing,
                                      ζ = nothing)
    𝒯 = typeof(λtarget)
    Jᵗ = isnothing(Jᵗ) ? adjoint(J) : Jᵗ

    L  = ShiftedOperator(; J, a₀ = -λtarget, a₁ = one(𝒯))
    L★ = ShiftedOperator(; J = Jᵗ, a₀ = -conj(λtarget), a₁ = one(𝒯))

    if isnothing(ζ)
        ζ, _ = _get_target_eigenvector_from_eigensolver(L, zero(λtarget), eigsolver; nev)
    end
    ζ ./= LA.norm(ζ)

    ζ★, _ = _get_target_eigenvector_from_eigensolver(L★, zero(λtarget), eigsolver; nev)
    ζ★ ./= VI.inner(ζ, ζ★)

    return ζ, ζ★
end
#━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
"""
$(TYPEDSIGNATURES)

Compute the normal form coefficients for the strong resonance 1:1 of a map.
The `AbstractBifurcationProblem` must represent xₙ₊₁ = F(xₙ, pars). `J` is the jacobian at
the bifurcation point `(x0, parbif)` and has a double (defective) eigenvalue 1.

The normal form reads

ξ → ξ + η,  η → η + β⋅η + a⋅ξ² + b⋅ξ⋅η

# Arguments
- `prob::AbstractBifurcationProblem` bifurcation problem (the map)
- `x0` fixed point at the bifurcation
- `parbif` parameters at the bifurcation
- `J` jacobian of the map at `(x0, parbif)`

# Optional arguments
- `verbose` bool to print information
- `bls = MatrixBLS()` bordered linear solver used to compute the Jordan chain
- `bls_adjoint = bls` bordered linear solver for the adjoint Jordan chain
"""
function R1_normal_form(prob::AbstractBifurcationProblem, x0, parbif, J; verbose = false, bls = MatrixBLS(), bls_adjoint = bls)
    return first(_r1_jordan_and_nf(prob, x0, parbif, J; verbose, bls, bls_adjoint))
end

"""
[Internal] Compute the Jordan chains of the jacobian `J` at the 1:1 resonance, the corresponding normal form `R1` and the quadratic data `(a, b, B00, B01)` (with `B00 = d²F[ζ0,ζ0]`, `B01 = d²F[ζ0,ζ1]`) in a single evaluation of the second order derivatives. Used to avoid recomputing `B00`/`B01` when the unfolding coefficients are needed (see `_r1_unfolding_coefficients`).
"""
function _r1_jordan_and_nf(prob::AbstractBifurcationProblem, x0, parbif, J; verbose = false, bls = MatrixBLS(), bls_adjoint = bls)
    Jᵗ = has_adjoint(prob) ? jacobian_adjoint(prob, x0, parbif) : adjoint(J)
    ζ0, ζ1, ζ★0, ζ★1 = _get_jordan_block2(J, x0, one(VI.scalartype(x0)), bls, bls_adjoint, Jᵗ)
    r1 = R1_normal_form(prob, x0, parbif, ζ0, ζ1, ζ★0, ζ★1; verbose)
    data = _r1_normal_form_data(prob, x0, parbif, ζ0, ζ1, ζ★0, ζ★1)
    return r1, data
end

function R1_normal_form(prob::AbstractBifurcationProblem, x0, parbif, ζ0, ζ1, ζ★0, ζ★1; verbose = false)
    abs(VI.inner(ζ★0, ζ0)) > 1e-8 && @warn "⟨ζ★0, ζ0⟩ = $(VI.inner(ζ★0, ζ0)) is not close to 0, the eigenvectors do not form a Jordan chain basis."
    (; a, b) = _r1_normal_form_data(prob, x0, parbif, ζ0, ζ1, ζ★0, ζ★1)
    verbose && println("──▶ Normal form:  x → x + y,  y → y + β⋅x + a⋅x² + b⋅x⋅y")
    verbose && println("──▶ a  = ", a, "\n──▶ b  = ", b)
    return R1(; x0, params = parbif, lens = getlens(prob), ζ = (ζ0, ζ1), ζ★ = (ζ★0, ζ★1), nf = (; a, b), type = :R1)
end

"""
[Internal] Quadratic data of the 1:1 resonance of a map: the bilinear images
`B00 = d²F[ζ0,ζ0]`, `B01 = d²F[ζ0,ζ1]` and the normal form coefficients `a`, `b`
(see [10.1137/030601508]).
"""
function _r1_normal_form_data(prob::AbstractBifurcationProblem, x0, parbif, ζ0, ζ1, ζ★0, ζ★1)
    R2 = BilinearMap((dx1, dx2) -> d2F(prob, x0, parbif, dx1, dx2))
    B00 = R2(ζ0, ζ0)
    B01 = R2(ζ0, ζ1)
    a = VI.inner(ζ★0, B00) / 2
    b = VI.inner(ζ★0, B01) + VI.inner(ζ★1, B00)
    return (; a, b, B00, B01)
end
#━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
"""
$(TYPEDSIGNATURES)

Compute the normal form coefficients for the strong resonance 1:2 of a map.
The `AbstractBifurcationProblem` must represent xₙ₊₁ = F(xₙ, pars). `J` is the jacobian at
the bifurcation point `(x0, parbif)` and has a double (defective) eigenvalue -1.

The normal form reads

ξ → -ξ + η,  η → -η + c⋅ξ³ + d⋅ξ²⋅η.

# Arguments
- `prob::AbstractBifurcationProblem` bifurcation problem (the map)
- `x0` fixed point at the bifurcation
- `parbif` parameters at the bifurcation
- `J` jacobian of the map at `(x0, parbif)`
- `ls` linear solver

# Optional arguments
- `verbose` bool to print information
- `bls = MatrixBLS()` bordered linear solver used to compute the Jordan chain
- `bls_adjoint = bls` bordered linear solver for the adjoint Jordan chain
"""
function R2_normal_form(prob::AbstractBifurcationProblem, x0, parbif, J, ls::AbstractLinearSolver; verbose = false, bls = MatrixBLS(), bls_adjoint = bls)
    Jᵗ = has_adjoint(prob) ? jacobian_adjoint(prob, x0, parbif) : adjoint(J)
    ζ0, ζ1, ζ★0, ζ★1 = _get_jordan_block2(J, x0, -one(VI.scalartype(x0)), bls, bls_adjoint, Jᵗ)
    return R2_normal_form(prob, x0, parbif, J, ζ0, ζ1, ζ★0, ζ★1, ls; verbose)
end

function R2_normal_form(prob::AbstractBifurcationProblem, x0, parbif, J, ζ0, ζ1, ζ★0, ζ★1, ls::AbstractLinearSolver; verbose = false)
    abs(VI.inner(ζ★0, ζ0)) > 1e-8 && @warn "⟨ζ★0, ζ0⟩ = $(VI.inner(ζ★0, ζ0)) is not close to 0, the eigenvectors do not form a Jordan chain basis"
    R20 = BilinearMap((dx1, dx2) -> d2F(prob, x0, parbif, dx1, dx2))
    R30 = TrilinearMap((dx1, dx2, dx3) -> d3F(prob, x0, parbif, dx1, dx2, dx3))
    so = ShiftedOperator(;J, a₀ = 1, a₁ = -1) # (I - A)

    # Numerical Normal Forms for Codim 2 Bifurcations of Fixed Points with at Most Two Critical Eigenvalues, 10.1137/030601508
    # h20 = (I-A)⁻¹B(q0,q0)
    h20, cv, it = ls(so, R20(ζ0, ζ0))
    ~cv && @debug "[R2 h20] Linear solver for J did not converge. it = $it"
    # h11 = (I-A)⁻¹(B(q0,q1)+h20)
    h11, cv, it = ls(so, R20(ζ0, ζ1) .+ h20)
    ~cv && @debug "[R2 h11] Linear solver for J did not converge. it = $it"

    # h30 = C(q0,q0,q0)+3B(q0,h20)
    h30 = R30(ζ0, ζ0, ζ0) .+ 3 .* R20(ζ0, h20)
    # h21 = C(q0,q0,q1)+B(q1,h20)+2B(q0,h11)
    h21 = R30(ζ0, ζ0, ζ1) .+ R20(ζ1, h20) .+ 2 .* R20(ζ0, h11)

    c = VI.inner(ζ★0, h30) / 6
    d = (VI.inner(ζ★0, h21) + VI.inner(ζ★1, h30)) / 2
    verbose && println("──▶ Normal form:  x → -x + y,  y → -y + c⋅x³ + d⋅x²⋅y")
    verbose && println("──▶ c = ", c)
    verbose && println("──▶ d = ", d)
    return R2(; x0, params = parbif, lens = getlens(prob), ζ = (ζ0, ζ1), ζ★ = (ζ★0, ζ★1), nf = (; C = 4c, D = -2d - 6c, c, d), type = :R2)
end

"""
[Internal] Local bifurcation structures near
a strong 1:2 resonance of a map.

Map coefficients: c, d
Normal form flow coefficients: C = 4c, D = -2d - 6c

Reference:
Govaerts et al. (2007), Section 3.1.5. doi:10.1137/060653858
"""
function _r2_classification(c, d; tol = 1e-8)
    C = 4c
    D = -2d - 6c
    hasPO2 = abs(C) > tol
    hasNS2 = C < -tol
    branches = Symbol[:PD1, :NS1]
    hasPO2 && push!(branches, :PO2)
    hasNS2 && push!(branches, :NS2)
    boundaries = (;
        C0 = abs(C) <= tol,
        D0 = abs(D) <= tol
    )
    return (;
        hasPO2, hasNS2, branches = Tuple(branches), boundaries, degenerate = any(values(boundaries))
    )
end
#━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
"""
$(TYPEDSIGNATURES)

Compute the normal form coefficients for the strong resonance 1:3 of a map.
The `AbstractBifurcationProblem` must represent xₙ₊₁ = F(xₙ, pars). `J` is the jacobian at
the bifurcation point `(x0, parbif)` and has the complex eigenvalue `exp(2iπ/3)`.

The normal form reads

ξ → exp(2iπ/3)⋅ξ + b⋅ξ̄² + c⋅ξ|ξ|²

# Arguments
- `prob::AbstractBifurcationProblem` bifurcation problem (the map)
- `x0` fixed point at the bifurcation
- `parbif` parameters at the bifurcation
- `J` jacobian of the map at `(x0, parbif)`
- `ls` linear solver

# Optional arguments
- `verbose` bool to print information
- `bls = MatrixBLS()` bordered linear solver, used to solve a bordered system with the singular jacobian
- `eigsolver = DefaultEig()` eigensolver used to compute the critical eigenpair
- `nev = 3` number of eigenvalues requested from `eigsolver`
"""
function R3_normal_form(prob::AbstractBifurcationProblem, x0, parbif, J, ls::AbstractLinearSolver; verbose = false, bls = MatrixBLS(), eigsolver = DefaultEig(), nev = 3)
    Jᵗ = has_adjoint(prob) ? jacobian_adjoint(prob, x0, parbif) : adjoint(J)
    ζ, ζ★ = _get_target_eigenvectors_from_eigensolver_maps(J, exp(im * convert(VI.scalartype(x0), 2π / 3)); eigsolver, nev, Jᵗ)
    return R3_normal_form(prob, x0, parbif, J, ζ, ζ★, ls; verbose, bls)
end

function R3_normal_form(prob::AbstractBifurcationProblem, x0, parbif, J, ζ, ζ★, ls::AbstractLinearSolver; verbose = false, bls = MatrixBLS())
    cζ = conj.(ζ)
    R20 = BilinearMap((dx1, dx2) -> d2F(prob, x0, parbif, dx1, dx2))
    R30 = TrilinearMap((dx1, dx2, dx3) -> d3F(prob, x0, parbif, dx1, dx2, dx3))
    so = ShiftedOperator(;J, a₀ = 1, a₁ = -1) # (I - A)

    # Numerical Normal Forms for Codim 2 Bifurcations of Fixed Points with at Most Two Critical Eigenvalues, 10.1137/030601508
    μ = VI.inner(ζ★, apply(J, ζ))
    # h02 = B(conj(q),conj(q))
    h02 = R20(cζ, cζ)
    b = VI.inner(ζ★, h02) / 2
    # h02 = [A-μI q; pᵀ 0]⁻¹[2bq - B(q̄,q̄); 0]
    h02, _, cv, it = bls(ShiftedOperator(;J, a₀ = -μ, a₁ = 1), ζ, ζ★, zero(μ), 2b .* ζ .- h02, zero(μ))
    ~cv && @debug "[R3 h02] Bordered linear solver did not converge. it = $it"
    # h11 = (I-A)⁻¹B(q,q̄)
    h11, cv, it = ls(so, R20(ζ, cζ))
    ~cv && @debug "[R3 h11] Linear solver for J did not converge. it = $it"
    # h21 = C(q,q,q̄)+B(q̄,conj(h02))+2B(q,h11)
    h21 = R30(ζ, ζ, cζ) .+ R20(cζ, conj.(h02)) .+ 2 .* R20(ζ, h11)
    c = VI.inner(ζ★, h21) / 2
    verbose && println("──▶ Normal form:  x → exp(2iπ/3)⋅x + b⋅x̄² + c⋅x|x|²")
    verbose && println("──▶ b = ", b)
    verbose && println("──▶ c = ", c)
    return R3(; x0, params = parbif, lens = getlens(prob), ζ, ζ★, nf = (; b, c), type = :R3)
end

"""
[Internal] Local structures near a strong 1:3 resonance
of a map with normal form

    z -> λ*z + b*conj(z)^2 + c*z*abs(z)^2

References:
- Kuznetsov and Meijer (2005), Section 4.6,
  Eqs. (4.13)-(4.15), doi:10.1137/030601508.
- Govaerts et al. (2007), Section 3.1.6,
  Eqs. (3.8)-(3.10), doi:10.1137/060653858.
"""
function _r3_classification(b, c::𝒯; tol = convert(𝒯, 1e-8)) where 𝒯
    λ = cis(2π / 3)
    C1 = 3 * (conj(λ) * c - abs2(b))
    boundaries = (;
        B0 = abs(b) <= tol,
        C10 = abs(real(C1)) <= tol
    )
    hasPO3 = !boundaries.B0
    branches = Symbol[:NS1]
    if hasPO3
        push!(branches, :PO3, :NeutralSaddle3)
    end
    return (; C1, hasPO3, hasNeutralSaddle3 = hasPO3, hasNS3 = false, hasLPC3 = false, stableInvariantCurve = real(C1) < -tol, branches = Tuple(branches), boundaries, degenerate = any(values(boundaries))
    )
end
#━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
"""
$(TYPEDSIGNATURES)

Compute the normal form coefficients for the strong resonance 1:4 of a map.
The `AbstractBifurcationProblem` must represent xₙ₊₁ = F(xₙ, pars). `J` is the jacobian at
the bifurcation point `(x0, parbif)` and has the complex eigenvalue `exp(iπ/2)`.

The normal form reads

ξ → i⋅ξ + c⋅ξ|ξ|² + d⋅ξ̄³

# Arguments
- `prob::AbstractBifurcationProblem` bifurcation problem (the map)
- `x0` fixed point at the bifurcation
- `parbif` parameters at the bifurcation
- `J` jacobian of the map at `(x0, parbif)`
- `ls` linear solver

# Optional arguments
- `verbose` bool to print information
- `eigsolver = DefaultEig()` eigensolver used to compute the critical eigenpair
- `nev = 3` number of eigenvalues requested from `eigsolver`
"""
function R4_normal_form(prob::AbstractBifurcationProblem, x0, parbif, J, ls::AbstractLinearSolver; verbose = false, eigsolver = DefaultEig(), nev = 3)
    Jᵗ = has_adjoint(prob) ? jacobian_adjoint(prob, x0, parbif) : adjoint(J)
    ζ, ζ★ = _get_target_eigenvectors_from_eigensolver_maps(J, im * one(VI.scalartype(x0)); eigsolver, nev, Jᵗ)
    return R4_normal_form(prob, x0, parbif, J, ζ, ζ★, ls; verbose)
end

function R4_normal_form(prob::AbstractBifurcationProblem, x0, parbif, J, ζ, ζ★, ls::AbstractLinearSolver; verbose = false)
    cζ = conj(ζ)
    R2 = BilinearMap((dx1, dx2) -> d2F(prob, x0, parbif, dx1, dx2))
    R3 = TrilinearMap((dx1, dx2, dx3) -> d3F(prob, x0, parbif, dx1, dx2, dx3))

    # Numerical Normal Forms for Codim 2 Bifurcations of Fixed Points with at Most Two Critical Eigenvalues, 10.1137/030601508
    # h20 = -(A+I)⁻¹B(q,q)
    h20, cv, it = ls(ShiftedOperator(;J, a₀ = 1, a₁ = 1), -R2(ζ, ζ))
    ~cv && @debug "[R4 h20] Linear solver for J did not converge. it = $it"
    # h11 = (I-A)⁻¹B(q,q̄)
    h11, cv, it = ls(ShiftedOperator(;J, a₀ = 1, a₁ = -1), R2(ζ, cζ))
    ~cv && @debug "[R4 h11] Linear solver for J did not converge. it = $it"
    # h21 = C(q,q,q̄)+B(q̄,h20)+2B(q,h11)
    h21 = R3(ζ, ζ, cζ) .+ R2(cζ, h20) .+ 2 .* R2(ζ, h11)
    # h03 = C(q̄,q̄,q̄)+3B(q̄,conj(h20))
    h03 = R3(cζ, cζ, cζ) .+ 3 .* R2(cζ, conj.(h20))
    c = VI.inner(ζ★, h21) / 2
    d = VI.inner(ζ★, h03) / 6
    verbose && println("──▶ Normal form:  x → i⋅x + c⋅x|x|² + d⋅x̄³")
    verbose && println("──▶ c = ", c)
    verbose && println("──▶ d = ", d)
    return R4(; x0, params = parbif, lens = getlens(prob), ζ, ζ★, nf = (; c, d), type = :R4)
end

"""
[Internal] Local bifurcation structures emanating from
a strong 1:4 resonance of a map:
z → (i + β)z + c z²conj(z) +d conj(z)³
A0 = -im * c / abs(d) = a + im*b
See Numerical Methods for Two-Parameter Local Bifurcation Analysis of Maps. 0.1137/060653858
"""
function _r4_classification(a, b; tol = 1e-8)
    Δ = a^2 + b^2 - 1
    # Saddle-node of period-4 cycles
    hasSNPO4 = Δ > tol
    # Neimark-Sacker of period-4 cycles
    D = abs(a) < 1 ? abs(b) * sqrt(1 - a^2) - 1 - a^2 : -Inf
    hasNS4 = D > tol
    branches = Symbol[]
    if hasSNPO4
        push!(branches, :FoldPO4₁, :FoldPO4₂ )
    end
    if hasNS4
        push!(branches, :NS4)
    end
    # Number of neutral saddles of period-4 cycles
    nNeutralSaddle4 = 0
    if abs(a) < 1 - tol
        for σ in (-1, 1)
            detJ = σ * b * sqrt(1 - a^2) - 1 - a^2
            nNeutralSaddle4 += detJ < -tol
        end
    end

    # Boundaries of the generic scenarios
    degenerate = abs(Δ) <= tol || abs(abs(a) - 1) <= tol || abs(D) <= tol

    return (; Δ, D, hasSNPO4, hasNS4, nSNPO4 = hasSNPO4 ? 2 : 0, nNeutralSaddle4, branches = Tuple(branches), degenerate)
end
#━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
"""
$(TYPEDSIGNATURES)

Compute the normal form coefficient for the generalized period doubling (GPD) of a
map. The `AbstractBifurcationProblem` must
represent xₙ₊₁ = F(xₙ, pars). `J` is the jacobian at the bifurcation point
`(x0, parbif)` and has a simple eigenvalue -1.

The normal form reads

ξ → -ξ + b⋅ξ³ + c⋅ξ⁵

where `b` is the standard period doubling coefficient and `c` is the coefficient
of the degenerate (generalized) period doubling normal form. At a GPD point, one has
`b ≈ 0`.

# Arguments
- `prob::AbstractBifurcationProblem` bifurcation problem (the map)
- `x0` fixed point at the bifurcation
- `parbif` parameters at the bifurcation
- `J` jacobian of the map at `(x0, parbif)`
- `ls` linear solver

# Optional arguments
- `verbose` bool to print information
- `bls = MatrixBLS()` bordered linear solver, used to solve a bordered system with the singular jacobian
- `eigsolver = DefaultEig()` eigensolver used to compute the critical eigenpair
- `nev = 3` number of eigenvalues requested from `eigsolver`
"""
function GPD_normal_form(prob::AbstractBifurcationProblem, x0, parbif, J, ls::AbstractLinearSolver; verbose = false, bls = MatrixBLS(), eigsolver = DefaultEig(), nev = 3)
    Jᵗ = has_adjoint(prob) ? jacobian_adjoint(prob, x0, parbif) : adjoint(J)
    ζ, ζ★ = _get_target_eigenvectors_from_eigensolver_maps(J, -one(VI.scalartype(x0)); eigsolver, nev, Jᵗ)
    ζ = real(ζ); ζ★ = real(ζ★)
    return GPD_normal_form(prob, x0, parbif, J, ζ, ζ★, ls; verbose, bls)
end

function GPD_normal_form(prob::AbstractBifurcationProblem, x0, parbif, J, ζ, ζ★, ls::AbstractLinearSolver; verbose = false, bls = MatrixBLS())
    R2(dx1, dx2) = d2F(prob, x0, parbif, dx1, dx2)
    R3(dx1, dx2, dx3) = d3F(prob, x0, parbif, dx1, dx2, dx3)
    R4(dx1, dx2, dx3, dx4) = R40(prob, x0, parbif, dx1, dx2, dx3, dx4)
    R5(dx1, dx2, dx3, dx4, dx5) = R50(prob, x0, parbif, dx1, dx2, dx3, dx4, dx5)
    so = ShiftedOperator(;J, a₀ = 1, a₁ = -1) # (I - A)

    # Numerical Normal Forms for Codim 2 Bifurcations of Fixed Points with at Most Two Critical Eigenvalues, 10.1137/030601508
    # h2 = (I-A)⁻¹B(q,q)
    h2, cv, it = ls(so, R2(ζ, ζ))
    ~cv && @debug "[GPD h2] Linear solver for J did not converge. it = $it"

    # third order terms: b3v = C(q,q,q)+3B(q,h2)
    b3v = R3(ζ, ζ, ζ) .+ 3 .* R2(ζ, h2)
    b = VI.inner(ζ★, b3v) / 6
    # h3 = [A+I q; pᵀ 0]⁻¹[6bq - b3v; 0]
    h3, _, cv, it = bls(ShiftedOperator(;J, a₀ = 1, a₁ = 1), ζ, ζ★, 0, 6b .* ζ .- b3v, 0)
    ~cv && @debug "[GPD h3] Bordered linear solver did not converge. it = $it"

    # fourth order terms: h4v = D(q,q,q,q)+6C(q,q,h2)+4B(q,h3)+3B(h2,h2)
    h4v = R4(ζ, ζ, ζ, ζ) .+ 6 .* R3(ζ, ζ, h2) .+ 4 .* R2(ζ, h3) .+ 3 .* R2(h2, h2)
    # h4 = (I-A)⁻¹h4v
    # The 24b*h2 term vanishes at the exact GPD point.
    h4, cv, it = ls(so, h4v .+ 24b .* h2)
    ~cv && @debug "[GPD h4] Linear solver for J did not converge. it = $it"

    # fifth order terms
    c5v = R5(ζ, ζ, ζ, ζ, ζ) .+ 10 .* R4(ζ, ζ, ζ, h2) .+ 15 .* R3(h2, h2, ζ) .+ 10 .* R3(ζ, ζ, h3) .+ 10 .* R2(h2, h3) .+ 5 .* R2(ζ, h4)
    c = VI.inner(ζ★, c5v) / 120
    verbose && println("──▶ Normal form:  x → -x + b⋅x³ + c⋅x⁵")
    verbose && println("──▶ b = ", b)
    verbose && println("──▶ c = ", c)
    return GPD(; x0, params = parbif, lens = getlens(prob), ζ, ζ★, nf = (; b, c), type = :GPD)
end
#━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
"""
$(TYPEDSIGNATURES)

[Internal] Compute the complex pair of (right/left) eigenvectors of the jacobian
`J` associated with the eigenvalues closest to the unit circle among those with a
nonzero imaginary part, normalized with `LA.norm(ζ) = 1` and `VI.inner(ζ, ζ★) = 1`.
For a matrix-free `J`, provide an iterative `eigsolver` and the adjoint operator
`Jᵗ`, or pass the target multiplier `λtarget`.
"""
function _get_ns_eigenvectors_map(J;
                                  eigsolver = DefaultEig(),
                                  nev = 6,
                                  Jᵗ = nothing,
                                  λtarget = nothing)
    if isnothing(λtarget)
        λs, evs, cv, _ = eigsolver(J, nev)
        ~cv && @warn "The eigensolver did not converge while computing the Neimark-Sacker pair."
        inds = findall(v -> abs(imag(v)) > 1e-3, λs)
        isempty(inds) && error("No complex eigenvalue found. The jacobian does not have a Neimark-Sacker eigenpair.")
        i = inds[argmin(abs.(abs.(λs[inds]) .- 1))]
        λtarget = λs[i]
        ζ = geteigenvector(eigsolver, evs, i)
        if imag(λtarget) < 0
            λtarget = conj(λtarget)
            ζ = conj.(ζ)
        end
        return _get_target_eigenvectors_from_eigensolver_maps(J, λtarget; eigsolver, nev, Jᵗ, ζ)
    end
    return _get_target_eigenvectors_from_eigensolver_maps(J, λtarget; eigsolver, nev, Jᵗ)
end
#━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
"""
$(TYPEDSIGNATURES)

[Internal] Frequencies `θ1 < θ2` and multipliers `λ1, λ2` (with positive imaginary part)
of the two complex conjugate pairs of `J` closest to the unit circle. Used by the double
Neimark-Sacker normal form.
"""
function _nsns_spectrum_from_eigen(J)
    λs = Complex.(LA.eigvals(J))
    inds = findall(λ -> imag(λ) > 1e-6, λs)
    length(inds) >= 2 || error("Could not find two complex eigenpairs for the NS-NS normal form.")
    inds = inds[sortperm(abs.(abs.(λs[inds]) .- 1))]
    λ1 = λs[inds[1]]
    λ2 = nothing
    for ii in @view inds[2:end]
        if abs(λs[ii] - conj(λ1)) > 1e-6
            λ2 = λs[ii]
            break
        end
    end
    isnothing(λ2) && error("Could not find two distinct complex conjugate pairs for the NS-NS normal form.")
    if abs(angle(λ1)) > abs(angle(λ2))
        λ1, λ2 = λ2, λ1
    end
    θ1, θ2 = abs(angle(λ1)), abs(angle(λ2))
    return (; λ1, λ2, θ1, θ2)
end
#━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
"""
$(TYPEDSIGNATURES)

Compute the normal form coefficients for the fold-period-doubling (FoldPD, LPPD)
bifurcation of a map.
The `AbstractBifurcationProblem` must represent xₙ₊₁ = F(xₙ, pars). `J` is the jacobian at
the bifurcation point `(x0, parbif)` and has the simple eigenvalues `1` and `-1`.

The normal form reads

x → μ₁ + (1+μ₂)⋅x + a/2⋅x² + b/2⋅y² + c/6⋅x³ + d/2⋅x⋅y²,
y → -y + x⋅y.

# Arguments
- `prob::AbstractBifurcationProblem` bifurcation problem (the map)
- `x0` fixed point at the bifurcation
- `parbif` parameters at the bifurcation
- `J` jacobian of the map at `(x0, parbif)`

# Optional arguments
- `verbose` bool to print information
- `bls = MatrixBLS()` bordered linear solver
- `eigsolver = DefaultEig()` eigensolver used to compute the critical eigenpairs
- `nev = 3` number of eigenvalues requested from `eigsolver`
"""
function FoldPD_normal_form(prob::AbstractBifurcationProblem, x0, parbif, J; verbose = false, bls = MatrixBLS(), eigsolver = DefaultEig(), nev = 3)
    Jᵗ = has_adjoint(prob) ? jacobian_adjoint(prob, x0, parbif) : adjoint(J)
    ζ0, ζ★0 = _get_target_eigenvectors_from_eigensolver_maps(J, one(VI.scalartype(x0)); eigsolver, nev, Jᵗ)
    ζ0 = real.(ζ0); ζ★0 = real.(ζ★0)
    ζ1, ζ★1 = _get_target_eigenvectors_from_eigensolver_maps(J, -one(VI.scalartype(x0)); eigsolver, nev, Jᵗ)
    ζ1 = real.(ζ1); ζ★1 = real.(ζ★1)
    return FoldPD_normal_form(prob, x0, parbif, J, ζ0, ζ★0, ζ1, ζ★1; verbose, bls)
end

function FoldPD_normal_form(prob::AbstractBifurcationProblem, x0, parbif, J, ζ0, ζ★0, ζ1, ζ★1; verbose = false, bls = MatrixBLS())
    𝒯 = VI.scalartype(ζ0)
    R2(dx1, dx2) = d2F(prob, x0, parbif, dx1, dx2)
    R3(dx1, dx2, dx3) = d3F(prob, x0, parbif, dx1, dx2, dx3)

    # Numerical Normal Forms for Codim 2 Bifurcations of Fixed Points with at Most Two Critical Eigenvalues, 10.1137/030601508
    # second order terms
    r20 = R2(ζ0, ζ0)
    r11 = R2(ζ0, ζ1)
    r02 = R2(ζ1, ζ1)
    a1 = VI.inner(ζ★0, r20)
    e1 = VI.inner(ζ★1, r11)
    b1 = VI.inner(ζ★0, r02)

    # h20 = [I-A q0; p0ᵀ 0]⁻¹[a1⋅q0 - r20; 0]
    h20, _, cv, it = bls(ShiftedOperator(;J, a₀ = one(𝒯), a₁ = -one(𝒯)), ζ0, ζ★0, zero(𝒯), a1 .* ζ0 .- r20, zero(𝒯))
    ~cv && @debug "[FoldPD h20] Bordered linear solver did not converge. it = $it"
    # h11 = [I+A q1; p1ᵀ 0]⁻¹[e1⋅q1 - r11; 0]
    h11, _, cv, it = bls(ShiftedOperator(;J, a₀ = one(𝒯), a₁ = one(𝒯)), ζ1, ζ★1, zero(𝒯), e1 .* ζ1 .- r11, zero(𝒯))
    ~cv && @debug "[FoldPD h11] Bordered linear solver did not converge. it = $it"
    # h02 = [I-A q0; p0ᵀ 0]⁻¹[b1⋅q0 - r02; 0]
    h02, _, cv, it = bls(ShiftedOperator(;J, a₀ = one(𝒯), a₁ = -one(𝒯)), ζ0, ζ★0, zero(𝒯), b1 .* ζ0 .- r02, zero(𝒯))
    ~cv && @debug "[FoldPD h02] Bordered linear solver did not converge. it = $it"

    # third order coefficients
    c1 = VI.inner(ζ★0, R3(ζ0, ζ0, ζ0) .+ 3 .* R2(ζ0, h20))
    c2 = VI.inner(ζ★0, R3(ζ0, ζ1, ζ1) .+ R2(ζ0, h02) .+ 2 .* R2(ζ1, h11))
    c3 = VI.inner(ζ★1, R3(ζ0, ζ0, ζ1) .+ R2(ζ1, h20) .+ 2 .* R2(ζ0, h11))
    c4 = VI.inner(ζ★1, R3(ζ1, ζ1, ζ1) .+ 3 .* R2(ζ1, h02))

    a0 = a1 / e1 / 2
    b0 = b1 * e1 / 2
    c0 = c1 / e1^2 / 6
    d0 = c2 / 2 + (b1 * c3 - c4 * (a1 + e1) / 3) / e1

    verbose && println("──▶ Normal form:  x → μ₁ + (1+μ₂)⋅x + a/2⋅x² + b/2⋅y² + c/6⋅x³ + d/2⋅x⋅y²,  y → -y + x⋅y")
    verbose && println("──▶ (a, b, c, d) = ", (a0, b0, c0, d0))
    return FoldPD(; x0, params = parbif, lens = getlens(prob), ζ = (ζ0, ζ1), ζ★ = (ζ★0, ζ★1), nf = (; a0, b0, c0, d0), type = :FoldPD)
end
#━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
"""
$(TYPEDSIGNATURES)

Compute the normal form coefficients for the fold-Neimark-Sacker (FoldNS, also called
LPNS) bifurcation of a map.
The `AbstractBifurcationProblem` must represent xₙ₊₁ = F(xₙ, pars). `J` is the jacobian at
the bifurcation point `(x0, parbif)` and has the simple eigenvalue `1` and the pair of
complex conjugate eigenvalues `exp(±iθ)` on the unit circle.

# Arguments
- `prob::AbstractBifurcationProblem` bifurcation problem (the map)
- `x0` fixed point at the bifurcation
- `parbif` parameters at the bifurcation
- `J` jacobian of the map at `(x0, parbif)`
- `ls` linear solver

# Optional arguments
- `verbose` bool to print information
- `bls = MatrixBLS()` bordered linear solver
- `eigsolver = DefaultEig()` eigensolver used to compute the critical eigenpairs
- `nev = 6` number of eigenvalues requested from `eigsolver`
- `λtarget = nothing` target Neimark-Sacker multiplier, useful for matrix-free computations
"""
function FoldNS_normal_form(prob::AbstractBifurcationProblem, x0, parbif, J, ls::AbstractLinearSolver; verbose = false, bls = MatrixBLS(), eigsolver = DefaultEig(), nev = 6, λtarget = nothing)
    Jᵗ = has_adjoint(prob) ? jacobian_adjoint(prob, x0, parbif) : adjoint(J)
    ζ1, ζ★1 = _get_target_eigenvectors_from_eigensolver_maps(J, one(VI.scalartype(x0)); eigsolver, nev, Jᵗ)
    ζ1 = real(ζ1); ζ★1 = real(ζ★1)
    ζ, ζ★ = _get_ns_eigenvectors_map(J; eigsolver, nev, Jᵗ, λtarget)
    return FoldNS_normal_form(prob, x0, parbif, J, ζ1, ζ★1, ζ, ζ★, ls; verbose, bls)
end

function FoldNS_normal_form(prob::AbstractBifurcationProblem, x0, parbif, J, ζ1, ζ★1, ζ, ζ★, ls::AbstractLinearSolver; verbose = false, bls = MatrixBLS())
    R2 = BilinearMap((dx1, dx2) -> d2F(prob, x0, parbif, dx1, dx2))
    R3 = TrilinearMap((dx1, dx2, dx3) -> d3F(prob, x0, parbif, dx1, dx2, dx3))

    μ = VI.inner(ζ★, apply(J, ζ))

    # Kuznetsov, Yu.A. & Meijer, H.G.E. [2006], ‘Remarks on interacting Neimark-Sacker bifurcations’, J. Difference Equ. Appl. 12, 1009–1035.
    # second order terms
    cζ = conj(ζ)
    b11 = R2(ζ1, ζ1)
    f200 = VI.inner(ζ★1, b11) / 2

    b10 = R2(ζ1, ζ)
    g110 = VI.inner(ζ★, b10)

    b0c0 = R2(ζ, cζ)
    f011 = VI.inner(ζ★1, b0c0)

    b00 = R2(ζ, ζ)

    # h200 = [A-I q1; p1ᵀ 0]⁻¹[2f200⋅q1 - b11; 0]
    h200, _, cv, it = bls(ShiftedOperator(;J, a₀ = 1, a₁ = -1), ζ1, ζ★1, zero(μ), 2 .* f200 .* ζ1 .- b11, zero(μ))
    ~cv && @debug "[FoldNS h200] Bordered linear solver did not converge. it = $it"
    # h011 = [A-I q1; p1ᵀ 0]⁻¹[f011⋅q1 - b0c0; 0]
    h011, _, cv, it = bls(ShiftedOperator(;J, a₀ = 1, a₁ = -1), ζ1, ζ★1, zero(μ), f011 .* ζ1 .- b0c0, zero(μ))
    ~cv && @debug "[FoldNS h011] Bordered linear solver did not converge. it = $it"
    # h110 = [A-μ⋅I q2; p2ᵀ 0]⁻¹[g110⋅q2 - b10; 0]
    h110, _, cv, it = bls(ShiftedOperator(;J, a₀ = -μ, a₁ = 1), ζ, ζ★, zero(μ), g110 .* ζ .- b10, zero(μ))
    ~cv && @debug "[FoldNS h110] Bordered linear solver did not converge. it = $it"
    # h020 = (μ²⋅I-A)b00
    h020, cv, it = ls(ShiftedOperator(;J, a₀ = μ^2, a₁ = -1), b00)
    ~cv && @debug "[FoldNS h020] Linear solver for J did not converge. it = $it"

    # third order terms
    f300v = R3(ζ1, ζ1, ζ1) .+ 3 .* R2(ζ1, h200)
    f300 = VI.inner(ζ★1, f300v) / 6

    f111v = R3(ζ1, ζ, cζ) .+ 2 .* real(R2(h110, cζ)) .+ R2(ζ1, h011)
    f111 = VI.inner(ζ★1, f111v)

    g210v = R3(ζ1, ζ1, ζ) .+ 2 .* R2(ζ1, h110) .+ R2(ζ, h200)
    g210 = VI.inner(ζ★, g210v) / 2

    g021v = R3(ζ, ζ, cζ) .+ 2 .* R2(cζ, h020) .+ R2(ζ, h011)
    g021 = VI.inner(ζ★, g021v) / 2

    s = sign(f200 * f011)
    a = g110 / f200
    b = (f011 * g210 + g110 * (f111 / 2 + real(conj(μ) * g021)) - f200 * g021) / (f011 * f200^2)
    c = f300 / f200^2

    θ = angle(μ)

    verbose && println("──▶ Normal form:  x → x + β₁ + a⋅x² + b⋅|z|² + c⋅x³,  z → eⁱᶿ⋅z⋅(1 + β₂ + γ⋅x + δ⋅x²)")
    verbose && println("──▶ (s, a, b, c, θ) = ", (s, a, b, c, θ))
    return FoldNS(; x0, params = parbif, lens = getlens(prob), ζ = (ζ1, ζ), ζ★ = (ζ★1, ζ★), nf = (; s, a, b, c, θ), type = :FoldNS)
end
#━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
"""
$(TYPEDSIGNATURES)

Compute the normal form coefficients for the period-doubling / Neimark-Sacker (PDNS)
bifurcation of a map.
The `AbstractBifurcationProblem` must represent xₙ₊₁ = F(xₙ, pars). `J` is the jacobian at
the bifurcation point `(x0, parbif)` and has the simple eigenvalue `-1` and the pair of
complex conjugate eigenvalues `exp(±iθ)` on the unit circle.

The reduced amplitude map reads

x → -x + a⋅x³ + b⋅x⋅|z|²,
z → eⁱᶿ⋅z + c⋅x²⋅z + d⋅z⋅|z|²,

# Arguments
- `prob::AbstractBifurcationProblem` bifurcation problem (the map)
- `x0` fixed point at the bifurcation
- `parbif` parameters at the bifurcation
- `J` jacobian of the map at `(x0, parbif)`
- `ls` linear solver

# Optional arguments
- `verbose` bool to print information
- `eigsolver = DefaultEig()` eigensolver used to compute the critical eigenpairs
- `nev = 6` number of eigenvalues requested from `eigsolver`
- `λtarget = nothing` target Neimark-Sacker multiplier, useful for matrix-free computations
"""
function PDNS_normal_form(prob::AbstractBifurcationProblem, x0, parbif, J, ls::AbstractLinearSolver; verbose = false, eigsolver = DefaultEig(), nev = 6, λtarget = nothing)
    Jᵗ = has_adjoint(prob) ? jacobian_adjoint(prob, x0, parbif) : adjoint(J)
    ζ1, ζ★1 = _get_target_eigenvectors_from_eigensolver_maps(J, -one(VI.scalartype(x0)); eigsolver, nev, Jᵗ)
    ζ1 = real(ζ1); ζ★1 = real(ζ★1)
    ζ, ζ★ = _get_ns_eigenvectors_map(J; eigsolver, nev, Jᵗ, λtarget)
    return PDNS_normal_form(prob, x0, parbif, J, ζ1, ζ★1, ζ, ζ★, ls; verbose)
end

function PDNS_normal_form(prob::AbstractBifurcationProblem, x0, parbif, J, ζ1, ζ★1, ζ, ζ★, ls::AbstractLinearSolver; verbose = false)
    R2 = BilinearMap((dx1, dx2) -> d2F(prob, x0, parbif, dx1, dx2))
    R3 = TrilinearMap((dx1, dx2, dx3) -> d3F(prob, x0, parbif, dx1, dx2, dx3))

    μ = VI.inner(ζ★, apply(J, ζ))
    cζ = conj(ζ)

    # Kuznetsov, Yu.A. & Meijer, H.G.E. [2006], ‘Remarks on interacting Neimark-Sacker bifurcations’, J. Difference Equ. Appl. 12, 1009–1035.
    # second order vectors
    h200, cv, it = ls(ShiftedOperator(;J, a₀ = 1, a₁ = -1), R2(ζ1, ζ1))          # (I-A)⁻¹B(q1,q1)
    ~cv && @debug "[PDNS h200] Linear solver for J did not converge. it = $it"
    h011, cv, it = ls(ShiftedOperator(;J, a₀ = 1, a₁ = -1), R2(ζ, cζ))     # (I-A)⁻¹B(q2,q̄2)
    ~cv && @debug "[PDNS h011] Linear solver for J did not converge. it = $it"
    h020, cv, it = ls(ShiftedOperator(;J, a₀ = μ^2, a₁ = -1), R2(ζ, ζ))         # (μ²⋅I-A)⁻¹B(q2,q2)
    ~cv && @debug "[PDNS h020] Linear solver for J did not converge. it = $it"
    h110, cv, it = ls(ShiftedOperator(;J, a₀ = μ, a₁ = 1), .-R2(ζ1, ζ))         # -(μ⋅I+A)⁻¹B(q1,q2)
    ~cv && @debug "[PDNS h110] Linear solver for J did not converge. it = $it"

    # third order vectors
    f300v = R3(ζ1, ζ1, ζ1) .+ 3 .* R2(ζ1, h200)
    f300 = VI.inner(ζ★1, f300v) / 6

    f111v = R3(ζ1, ζ, cζ) .+ 2 .* real.(R2(h110, ζ)) .+ R2(ζ1, h011)
    f111 = VI.inner(ζ★1, f111v)

    g210v = R3(ζ1, ζ1, ζ) .+ 2 .* R2(ζ1, h110) .+ R2(ζ, h200)
    g210 = VI.inner(ζ★, g210v) / 2

    g021v = R3(ζ, ζ, cζ) .+ 2 .* R2(cζ, h020) .+ R2(ζ, h011)
    g021 = VI.inner(ζ★, g021v) / 2

    a = -f300
    b = -f111
    c = real(conj(μ) * g210)
    d = real(conj(μ) * g021)

    θ = angle(μ)

    verbose && println("──▶ Normal form:  x → -x + a⋅x³ + b⋅x⋅|z|²,  z → eⁱᶿ⋅z + c⋅x²⋅z + d⋅z⋅|z|²")
    verbose && println("──▶ (a, b, c, d, θ) = ", (a, b, c, d, θ))
    return PDNS(; x0, params = parbif, lens = getlens(prob), ζ = (ζ1, ζ), ζ★ = (ζ★1, ζ★), nf = (; a, b, c, d, θ), type = :PDNS)
end
