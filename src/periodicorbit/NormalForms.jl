"""
$(TYPEDSIGNATURES)

Compute the normal form (NF) of bifurcations of periodic orbits. We detail the additional keyword arguments specific to periodic orbits.

# Optional arguments
- `prm = false` compute the normal form using Poincaré return map (PRM). If false, use the Iooss normal form. 
- `nev = length(eigenvalsfrombif(br, id_bif))`,
- `verbose = false`,
- `lens = getlens(br)`,
- `Teigvec = _getvectortype(br)` type of the eigenvectors (can be useful for GPU)
- `scaleζ = norm`, scale the eigenvector
- `autodiff = false` use autodiff or finite differences in some part of the normal form computation
- `detailed = true` whether to compute only a simplified normal form when only basic information is required. This can be useful is cases the computation is long. For a branch point of a periodic orbit, `detailed = Val(false)` only computes the eigenvectors and returns a `BranchPointPO`; the pitchfork/transcritical/fold type cannot be determined without the normal form coefficients.
- `δ = getdelta(wrap)` delta used for derivatives based on finite differences.

# Notes

For collocation, the default method to compute the NF of Period-doubling and Neimark-Sacker bifurcations is Iooss' one [1].

# References

[1] Iooss, "Global Characterization of the Normal Form for a Vector Field near a Closed Orbit.", 1988
"""
function get_normal_form(wrap::AbstractWrapperPeriodicOrbitProblem,
                        br::AbstractResult{ <: PeriodicOrbitCont}, 
                        id_bif::Int;
                        k...)
    bifpt = br.specialpoint[id_bif]
    if bifpt.type == :endpoint
        error("Don't select an end point!")
    end
    if bifpt.type == :pd
        return period_doubling_normal_form(wrap, br, id_bif; k...)
    elseif bifpt.type == :bp
        return branch_normal_form(wrap, br, id_bif; k...)
    elseif bifpt.type == :ns
        return neimark_sacker_normal_form(wrap, br, id_bif; k...)
    end
    error("Normal form for $(bifpt.type) not yet implemented.")
end
#━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
"""
[WIP] Note: the computation of this normal form is not yet fully implemented.
"""
function branch_normal_form(pbwrap,
                            br,
                            ind_bif::Int;
                            Teigvec::Type{𝒯eigvec} = _getvectortype(br),
                            verbose = false,
                            lens = getlens(br),
                            scaleζ = norminf,
                            kwargs_nf...) where {𝒯eigvec}
    # this method is the default one, e.g. for Trapeze
    disc = get_discretization(pbwrap)
    bifpt = br.specialpoint[ind_bif]
    par = setparam(br, bifpt.param)

    # we need this conversion when running on GPU and loading the branch from the disk
    x0 = convert(𝒯eigvec, saved_solution(bifpt.x))
    # we put the problem back to the state it was
    restore_problem!(pbwrap, x0, par)
    period = getperiod(disc, x0, par)

    # let us compute the kernel
    λ = (br.eig[bifpt.idx].eigenvals[bifpt.ind_ev])
    verbose && print("├─ computing nullspace of Periodic orbit problem...")
    ζ = geteigenvector(geteigensolver(br), br.eig[bifpt.idx].eigenvecs, bifpt.ind_ev)
    # we normalize it by the sup norm because it could be too small/big in L2 norm
    ζ ./= scaleζ(ζ)
    verbose && println("Done!")

    # compute the eigenvector for shooting problem, it is of dimension larger than the Poincaré return map.
    floquetsolver = geteigensolver(br)
    ζ_a = floquetsolver(Val(:ExtractEigenVector), pbwrap, x0, setparam(br, bifpt.param), real.(ζ))
    ζs = reduce(vcat, ζ_a)

    # normal form for the Poincaré return map
    nf = BranchPoint(x0, bifpt.τ, bifpt.param, par, lens, nothing, nothing, nothing, :none)
    return BranchPointPO(x0, period, real.(ζs), nothing, nf, disc, true)
end

@views function branch_normal_form(pbwrap::PeriodicOrbitFunctionalSh,
                            br,
                            ind_bif::Int;
                            Teigvec::Type{𝒯eigvec} = _getvectortype(br),
                            nev::Int = length(eigenvalsfrombif(br, ind_bif)),
                            verbose = false,
                            lens = getlens(br),
                            scaleζ = norm,
                            detailed::Val{detailed_type} = Val(true),
                            kwargs_nf...) where {𝒯eigvec, detailed_type}
    verbose && println("━"^53*"\n──▶ Branch point of periodic orbit normal form computation")
    prob_sh = get_discretization(pbwrap)
    bifpt = br.specialpoint[ind_bif]
    pars = setparam(br, bifpt.param)

    # we then put the problem back to the state it was
    restore_problem!(pbwrap, bifpt.x, pars)
    # we need this conversion when running on GPU and loading the branch from the disk
    x0 = convert(𝒯eigvec, saved_solution(bifpt.x))
    period = getperiod(prob_sh, x0, pars)

    # we compute the kernel:
    # it is two-dimensional. One vector is the trivial vector ∂u₀ where
    # u₀ is the periodic orbit. Hence, ζ₀ = F(u₀(0), par)
    po = get_time_slices(prob_sh, x0)
    ζ₀ = vector_field(prob_sh.flow, po[:, 1], pars)
    ζ₀ ./= scaleζ(ζ₀)

    # get the non trivial null vector
    spectrum = br.eig[bifpt.idx].eigenvals
    ind = sortperm(spectrum; by = abs)
    verbose && println("┌─ two smallest eigenvalues are ", real.(spectrum[ind[1:2]]))

    # computing the non trivial null vector
    # get the scalar products
    floquetsolver = geteigensolver(br)
    ζ1 = real(geteigenvector(floquetsolver, br.eig[bifpt.idx].eigenvecs, ind[1]))
    ζ2 = real(geteigenvector(floquetsolver, br.eig[bifpt.idx].eigenvecs, ind[2]))
    ζ1 ./= scaleζ(ζ1)
    ζ2 ./= scaleζ(ζ2)
    # For PoincareShooting, the Floquet eigenvectors are (N-1)-dimensional
    # (projected onto the Poincaré section), so we need to project ζ₀ as well
    _ζ₀ = prob_sh isa PoincareShooting ? R(prob_sh.section, ζ₀, 1) : ζ₀
    _dot_prods = (LA.dot(_ζ₀, ζ1), LA.dot(_ζ₀, ζ2))
    verbose && println("├─ dot products of eigenvectors with F(γ) are  ", _dot_prods)
    ind0 = argmax(x -> abs(abs(x) - 1), _dot_prods)
    ζ = ind0 == 1 ? ζ1 : ζ2
    verbose && println("├─ dot(ζ₀, ζ) is ", LA.dot(_ζ₀, ζ))
    # compute the full eigenvector
    ζ_a = floquetsolver(Val(:ExtractEigenVector), pbwrap, saved_solution(bifpt.x), setparam(br, bifpt.param), ζ)
    ζs = reduce(vcat, ζ_a)
    # normal form for Poincaré map
    bp0 = BranchPoint(x0, bifpt.τ, bifpt.param, pars, getlens(br), nothing, nothing, nothing, :none)
    if ~detailed_type
        ζ★ = nothing
        return BranchPointPO(x0, period, real.(ζs), ζ★, bp0, prob_sh, true)
    end
    # newton parameter
    optn = get_newton_options(br)
    branch_point_normal_form(pbwrap, bp0, (ζ, ζs, ζ₀), optn, bifpt.τ; verbose, nev, kwargs_nf...)
end

function _get_spectral_basis_prm_bp(dΠ::AbstractMatrix, verbose)
    # the spectrum of  M is {1,1,...} (M is the Monodromy matrix)
    # the spectrum of dΠ is {1,0,...}
    ev, ev★ = _get_target_eigenvectors_from_eigensolver_maps(dΠ, one(real(eltype(dΠ))))
    verbose && println("├─── [PRM] eigenvalue closest to 1 is ", LA.dot(ev★, dΠ * ev))
    return (; ev, ev★)
end

function branch_point_normal_form(pbwrap::PeriodicOrbitFunctionalSh{ <: Shooting },
                                    bp0::BranchPoint,
                                    (ζ₁, ζs, ζₚₒ),
                                    optn::NewtonPar,
                                    τ;
                                    nev::Int = 3,
                                    verbose = false,
                                    lens = getlens(pbwrap),
                                    scaleζ = norminf,
                                    detailed::Val{detailed_type} = Val(true),
                                    kwargs_nf...) where {detailed_type}
    # ζₚₒ is the trivial eigenvector ∂ₜu₀(0)=F(u₀(0)) where u₀ is the periodic orbit
    sh = get_discretization(pbwrap)
    pars = bp0.params
    period = getperiod(sh, bp0.x0, pars)
    # compute the Poincaré return map, the section is on the first time slice
    Π = PoincareMap(pbwrap, bp0.x0, pars, optn)
    xₛ =  _copy(get_time_slice(sh, Π.po, 1))

    _nrm = norm(Π(xₛ, pars).u .- xₛ, Inf)
    _nrm > 1e-12 && @warn  "[BP normal form PRM], residual = $_nrm"
    
    dΠ = jacobian(Π, xₛ ,pars) # this is close to the finite differences, hence analytical expression should be good
    (;ev, ev★) = _get_spectral_basis_prm_bp(dΠ, verbose)

    probΠ = BifurcationProblem(
                    (x,p) -> Π(x,p).u,
                    xₛ, pars, lens ;
                    J = (x,p) -> jacobian(Π,x,p),
                    jvp = (x,p,dx) -> apply(jacobian(Π,x,p), dx),
                    d2F = (x,p,h1,h2) -> d2F(Π,x,p,h1,h2).u,
                    d3F = (x,p,h1,h2,h3) -> d3F(Π,x,p,h1,h2,h3).u,
                    # R01 = FiniteDifferences(),
                    R11 = (x,p,h1) -> BifurcationKit.R11(Π,x,p,h1).u,
                    R01 = (x,p) -> BifurcationKit.R01(Π,x,p).u,
    )

    ζ★ = nothing
    if detailed_type
        bp1 = BranchPointMap(xₛ, τ, bp0.p, pars, lens, ev, ev★, nothing, :none)
        bp = get_normal_form1d_maps(probΠ, bp1, optn.linsolver; verbose)
        return BranchPointPO(bp0.x0, period, real.(ζs), ζ★, bp, sh, true)
    end
    return BranchPointPO(bp0.x0, period, real.(ζs), ζ★, nothing, sh, true)
end

function branch_normal_form(pbwrap::PeriodicOrbitFunctionalColl,
                            br,
                            ind_bif::Int;
                            Teigvec::Type{𝒯eigvec} = _getvectortype(br),
                            verbose = false,
                            nev::Int = length(eigenvalsfrombif(br, ind_bif)),
                            prm::Val{prm_type} = Val(false),
                            detailed::Val{detailed_type} = Val(true),
                            kwargs_nf...) where {𝒯eigvec, prm_type, detailed_type}
    @debug "BP-PO normal form for Collocation"
    # first, get the bifurcation point parameters
    verbose && println("━"^53*"\n──▶ Branch point normal form computation")
    bifpt = br.specialpoint[ind_bif]
    par = setparam(br, bifpt.param)

    # we put the problem back to the state it was
    restore_problem!(pbwrap, bifpt.x, par)
    # we need this conversion when running on GPU and loading the branch from the disk
    x0 = convert(𝒯eigvec, saved_solution(bifpt.x)) 

    bp0 = BranchPoint(x0, bifpt.τ, bifpt.param, par, getlens(br), nothing, nothing, nothing, :none)
    if ~prm_type || ~detailed_type
        # method based on Iooss method
        return branch_normal_form_iooss(pbwrap, bp0; detailed, verbose, nev, kwargs_nf...)
    end 
    # method based on Poincaré Return Map (PRM), newton parameter
    return branch_normal_form_prm(pbwrap, bp0, get_newton_options(br); verbose, nev, kwargs_nf...)
end

@views function _get_spectral_basis_iooss_bp(pbwrap::PeriodicOrbitFunctionalColl, bp0::BranchPoint)
    coll = get_discretization(pbwrap)
    𝒯 = eltype(coll)
    pars = bp0.params
    period = getperiod(coll, bp0.x0, pars)
    _rand(n, r = 2) = 𝒯(r) .* (rand(𝒯, n) .- 1//2)
    # we get the nontrivial floquet eigenvector μ = 1
    # We could use Witte, Virginie De. “Computational Analysis of Bifurcations of Periodic Orbits,” n.d.
    # formula (6.9) on page 201
    # but I am not sure that the formula is correct, ie having a Jordan block [0 1; 0 0].
    # We thus find the 2d kernel using Bordering strategy.
    # We need to know which eigenvector is closest to F(u₀)
    u₀ₛ = get_time_slices(coll, bp0.x0) # periodic solution at bifurcation
    Fu₀ₛ = copy(u₀ₛ)
    Fu₀ = vec(Fu₀ₛ)
    for i in axes(u₀ₛ, 2)
        Fu₀ₛ[:, i] .= residual(coll.prob_vf, u₀ₛ[:, i], pars)
    end

    jac = jacobian(pbwrap, bp0.x0, pars)
    # The phase-fixed Jacobian (including the period) has only one critical
    # direction. In contrast, singly bordering J0 leaves a singular system
    # at a semisimple double unit Floquet multiplier.
    if false#jac isa StridedMatrix
        q = LA.svd(jac).Vt[end, :]
    else
        # Refine the simple null direction without densifying a sparse jacobian.
        z = zeros(𝒯, size(jac, 1))
        q, w = randn(𝒯, length(z)), randn(𝒯, length(z))
        for _ in 1:3
            res = __compute_bordered_vectors_fold(MatrixBLS(), MatrixBLS(), jac, jac',
                                                   LA.normalize(w), LA.normalize(q), z, 𝒯)
            q, w = res.v, res.w
        end
    end
    v₀ = Fu₀ ./ norm(Fu₀)
    v₁ = q[begin:end-1] ./ sqrt(∫(coll, q, q, 1))
    J0 = jac[begin:end-1, begin:end-1]
    # Dual solvability functionals: the border columns live in residual
    # coordinates, the gauge rows in state coordinates. The period column
    # already contains -dt*F at the Gauss points and zero boundary rows.
    nj = size(jac, 1)
    Jbd = similar(jac, nj+1, nj+1)
    Jbd[1:nj, 1:nj] .= jac
    Jbd[1:nj-1, end] .= _iooss_rows(coll, _iooss_interp_gauss(coll, v₁))
    Jbd[end, 1:nj-1] .= v₁
    Jbd[nj:end, nj:end] .= 0
    rhs = zeros(𝒯, nj+1, 2); rhs[nj:end, :] .= LA.I(2)
    adjoint_sol = Jbd' \ rhs
    p₀, p₁ = adjoint_sol[1:nj-1, 1], adjoint_sol[1:nj-1, 2]
    return (;v₁, v₀, coll, period, p₀, p₁, u₀ₛ, Fu₀ₛ, Fu₀, J0)
end

function branch_normal_form_prm(pbwrap::PeriodicOrbitFunctionalColl,
                                bp0::BranchPoint,
                                optn::NewtonPar;
                                nev::Int = 3,
                                δ = getdelta(pbwrap),
                                verbose = false,
                                lens = getlens(pbwrap),
                                autodiff = false,
                                scaleζ = norminf,
                                detailed::Val{detailed_type} = Val(true),
                                kwargs_nf...) where {detailed_type}
    @debug "PD normal form collocation, method PRM"
    coll = get_discretization(pbwrap)
    𝒯 = eltype(coll)
    N, m, Ntst = size(coll)
    pars = bp0.params
    period = getperiod(coll, bp0.x0, pars)
    # compute the Poincaré return map, the section is on the first time slice
    Π = PoincareMap(pbwrap, bp0.x0, pars, optn)
    xₛ = bp0.x0[1:N]

    _nrm = norm(Π(xₛ, pars).u .- xₛ, Inf)
    _nrm > 1e-12 && @warn  "[BP normal form PRM], residual = $_nrm"

    dΠ = jacobian(Π, xₛ, pars)
    (;ev, ev★) = _get_spectral_basis_prm_bp(dΠ, verbose)

    probΠ = BifurcationProblem(
            (x,p) -> Π(x,p).u,
            xₛ, pars, lens ;
            J = (x,p) -> jacobian(Π, x, p),
            jvp = (x,p,dx) -> d1F(Π, x, p, dx).u,
            d2F = (x,p,h1,h2)    -> d2F(Π,x,p,h1,h2).u,
            d3F = (x,p,h1,h2,h3) -> d3F(Π,x,p,h1,h2,h3).u,
            R01 = (x,p) -> BifurcationKit.R01(Π,x,p).u,
            R11 = (x,p,h1) -> BifurcationKit.R11(Π,x,p,h1).u,
            R02 = FiniteDifferences(),
            )

    ζ★ = nothing
    bp1 = BranchPointMap(xₛ, nothing, bp0.p, pars, lens, ev, ev★, nothing, :none)
    if detailed_type
        bp = get_normal_form1d_maps(probΠ, bp1, optn.linsolver; verbose)
        (;v₁, v₀, p₀, p₁) = _get_spectral_basis_iooss_bp(pbwrap, bp0)
        return BranchPointPO(bp0.x0, period, (v₀, v₁), (p₀, p₁), bp, coll, true)
    end
    return BranchPointPO(bp0.x0, period, nothing, ζ★, nothing, coll, true)
end

@views function _iooss_interp_gauss(coll, h)
    N, m, Ntst = size(coll)
    hg = zeros(eltype(h), N, m*Ntst)
    hs = reshape(h, N, m*Ntst + 1)
    Lg, _ = get_Ls(coll.mesh_cache)
    rg = UnitRange(1, m+1)
    rg_l = UnitRange(1, m)
    @inbounds for _ in 1:Ntst
        hg[:, rg_l] .= hs[:, rg] * Lg
        rg = rg .+ m
        rg_l = rg_l .+ m
    end
    return hg
end

@views function _iooss_rows(coll, hg)
    N, m, Ntst = size(coll)
    out = zeros(eltype(hg), length(coll))
    # weight each Gauss row by dt_j = (τ_{j+1}-τ_j)/2 so that the sums
    # dot(p, rows(g)) approximate the integrals ∫_0^1 ⟨p(t), g(t)⟩ dt,
    # consistently with the collocation operator J0 = dt * L_cont
    mesh = getmesh(coll)
    dtvec = repeat([(mesh[j+1]-mesh[j])/2 for j in 1:Ntst], inner=m)
    out[begin:begin + N*m*Ntst - 1] .= vec(hg) .* repeat(dtvec, inner=N)
    return out
end

@views function _iooss_solve_bvp(J0, T, v, u0dot, p0, p1, rhs) # TODO: use specific bls
    n = size(J0, 1)
    𝒯 = eltype(J0)
    M = similar(J0, n + 2, n + 2)
    M[1:n, 1:n] .= J0
    M[1:n, n+1] .= v
    M[1:n, n+2] .= u0dot
    M[n+1, 1:n] .= p0
    M[n+2, 1:n] .= p1
    M[n+1:n+2, n+1:n+2] .= 0
    b = vcat(T .* rhs, zero(𝒯), zero(𝒯))
    sol = M \ b
    return sol[1:n]
end

@views function branch_normal_form_iooss(pbwrap::PeriodicOrbitFunctionalColl,
                                    bp0::BranchPoint;
                                    nev::Int = 3,
                                    δ = getdelta(pbwrap),
                                    verbose = false,
                                    lens = getlens(pbwrap),
                                    tol_fold::Real = 1e-3,
                                    detailed::Val{detailed_type} = Val(true),
                                    kwargs_nf...) where {detailed_type}
    @debug "BP normal form collocation, method Iooss"
    # plot(layout = @layout [a;b;c;d])
    # vsol = get_periodic_orbit(coll, bp0.x0,1)
    # plot!(vsol, ylabel = "po", subplot = 1, legend = :topright)
    # vsol = get_periodic_orbit(coll, vcat(vec(q₀./norminf(vec(q₀))),period), 1)
    # plot!(vsol, ylabel = "q₀", subplot = 2, labels = collect(1:4)', legend = :topright)
    # vsol = get_periodic_orbit(coll, vcat(vec(q₁./norminf(vec(q₁))),period), 1)
    # plot!(vsol, linewidth=2, ylabel = "q₁", subplot=3, labels = collect(1:4)', legend = :topright)
    # vsol = get_periodic_orbit(coll, vcat(v₁,period), 1)
    # plot!(vsol, linewidth=2, ylabel = "v₁", subplot=4, labels = collect(1:4)') |> display
    # @assert false
    verbose && println("━"^53*"\n──▶ Branch point normal form computation")

    (;v₁, v₀, coll, period, p₀, p₁, u₀ₛ, Fu₀, J0) = _get_spectral_basis_iooss_bp(pbwrap, bp0)

    if ~detailed_type
        return BranchPointPO(bp0.x0, period, (v₀, v₁), (p₀, p₁), bp0, coll, false)
    end

    N, m, Ntst = size(coll)
    𝒯 = eltype(coll)
    par = bp0.params
    T = period

    VF = coll.prob_vf
    F(u, p) = residual(VF, u, p)
    A(u, p, du) = dF(VF, u, p, du)
    B(u, p, du1, du2) = d2F(VF, u, p, du1, du2)
    r01(u, p) = R01(VF, u, p)
    r11(u, p, du) = R11(VF, u, p, du)

    u0g = _iooss_interp_gauss(coll, vec(u₀ₛ))
    vg = _iooss_interp_gauss(coll, v₁)

    Fu0g = zeros(𝒯, N, m*Ntst)
    F01g = zeros(𝒯, N, m*Ntst)
    F11vg = zeros(𝒯, N, m*Ntst)
    Av = zeros(𝒯, N, m*Ntst)
    Bvv = zeros(𝒯, N, m*Ntst)
    @inbounds for p in axes(u0g, 2)
        up = u0g[:, p]
        vp = vg[:, p]
        Fu0g[:, p] .= F(up, par)
        F01g[:, p] .= r01(up, par)
        F11vg[:, p] .= r11(up, par, vp)
        Av[:, p] .= A(up, par, vp)
        Bvv[:, p] .= B(up, par, vp, vp)
    end

    # physical time null vector u0dot and nontrivial null vector v
    u0dot = Fu₀
    v = v₁

    rows(g) = _iooss_rows(coll, g)

    # matrix of solvability conditions
    Mcoef = [LA.dot(p₀, rows(vg)) LA.dot(p₀, rows(Fu0g));
             LA.dot(p₁, rows(vg)) LA.dot(p₁, rows(Fu0g))]

    # alpha is defined by J0 v = -alpha T F(u0)
    J0v = J0 * v
    den = [LA.dot(p₀, u0dot), LA.dot(p₁, u0dot)]
    num = [LA.dot(p₀, J0v), LA.dot(p₁, J0v)]
    α = -LA.dot(den, num) / (T * LA.dot(den, den))

    vdotg = Av .- α .* Fu0g
    coeff(g) = Mcoef \ [LA.dot(p₀, rows(g)), LA.dot(p₁, rows(g))]

    # equation (5): c01, a01 and h01
    c01, a01 = coeff(F01g)
    rhs5g = F01g .- c01 .* vg .- a01 .* Fu0g
    h01 = _iooss_solve_bvp(J0, T, v, u0dot, p₀, p₁, rows(rhs5g))
    h01g = _iooss_interp_gauss(coll, h01)
    Ah01 = zeros(𝒯, N, m*Ntst)
    for p in axes(Ah01, 2)
        Ah01[:, p] .= A(u0g[:, p], par, h01g[:, p])
    end
    h01dotg = Ah01 .+ F01g .- c01 .* vg .- a01 .* Fu0g

    # equation (7): c2, a20 and h20
    rhs20raw = Bvv .- 2 .* α .* vdotg
    c2, a20 = 0.5 .* coeff(rhs20raw)
    rhs20g = @. Bvv - 2c2 * vg - 2a20 * Fu0g - 2 * α * vdotg
    h20 = _iooss_solve_bvp(J0, T, v, u0dot, p₀, p₁, rows(rhs20g))
    h20g = _iooss_interp_gauss(coll, h20)
    Ah20 = zeros(𝒯, N, m*Ntst)
    for p in axes(Ah20, 2)
        Ah20[:, p] .= A(u0g[:, p], par, h20g[:, p])
    end
    h20dotg = @. Ah20 + Bvv - 2c2 * vg - 2a20 * Fu0g - 2 * α * vdotg

    # equation (6): c11, a11 and h11
    Bh01v = zeros(𝒯, N, m*Ntst)
    for p in axes(Bh01v, 2)
        Bh01v[:, p] .= B(u0g[:, p], par, h01g[:, p], vg[:, p])
    end
    rhs6raw = @. Bh01v + F11vg - c01 * h20g - a01 * vdotg - α * h01dotg
    c11, a11 = coeff(rhs6raw)
    rhs6g = @. rhs6raw - c11 * vg - a11 * Fu0g
    h11 = _iooss_solve_bvp(J0, T, v, u0dot, p₀, p₁, rows(rhs6g))
    h11g = _iooss_interp_gauss(coll, h11)

    # equation (8): c3 and h30
    Bv20 = zeros(𝒯, N, m*Ntst)
    for p in axes(Bv20, 2)
        Bv20[:, p] .= B(u0g[:, p], par, vg[:, p], h20g[:, p])
    end
    rhs8raw = @. 3 * Bv20 - 6c2 * h20g - 6a20 * vdotg - 3 * α * h20dotg
    dv = [LA.dot(p₀, rows(vg)), LA.dot(p₁, rows(vg))]
    c3 = LA.dot(dv, [LA.dot(p₀, rows(rhs8raw)), LA.dot(p₁, rows(rhs8raw))]) /
          (6 * LA.dot(dv, dv))
    rhs8g = @. rhs8raw - 6c3 * vg
    h30 = _iooss_solve_bvp(J0, T, v, u0dot, p₀, p₁, rows(rhs8g))
    h30g = _iooss_interp_gauss(coll, h30)

    verbose && println("├─ a01 = ", a01)
    verbose && println("├─ a11 = ", a11)
    verbose && println("├─ a20 = ", a20)
    verbose && println("└─ c3 = ", c3)

    a02 = missing
    nf = (; a01, a02, a11, a20, α, 
            c01, c11, c2, c3,
            h01, h11, h20, h30, h01g, h11g, h20g, h30g,
            v1 = v₁, v0 = v₀, vdot = vdotg, 
            p0 = p₀, p1 = p₁)

    bp0 = @set bp0.nf = nf
    if max(abs(c01), abs(c11)) > 1e-10
        if abs(c01) < tol_fold
            if 100abs(c2) < abs(c3)
                type_pf = real(c3) < 0 ? :SuperCritical : :SubCritical
                bp0 = @set bp0.type = type_pf
                return PitchforkPO(bp0.x0, period, (v₀, v₁), (p₀, p₁), bp0, coll, false)
            end
            return TranscriticalPO(bp0.x0, period, (v₀, v₁), (p₀, p₁), bp0, coll, false)
        else
            return FoldPO(bp0.x0, period, (v₀, v₁), (p₀, p₁), bp0, coll, false)
        end
    end
    return BranchPointPO(bp0.x0, period, (v₀, v₁), (p₀, p₁), bp0, coll, false)
end
#━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
function period_doubling_normal_form(pbwrap,
                                br,
                                ind_bif::Int;
                                Teigvec::Type{𝒯eigvec} = _getvectortype(br),
                                nev::Int = length(eigenvalsfrombif(br, ind_bif)),
                                verbose = false,
                                lens = getlens(br),
                                scaleζ = norminf,
                                kwargs_nf...) where {𝒯eigvec}
    pb = get_discretization(pbwrap)
    bifpt = br.specialpoint[ind_bif]
    pars = setparam(br, bifpt.param)
    period = getperiod(pb, bifpt.x, pars)

    # let us compute the kernel
    floquetsolver = geteigensolver(br)
    λ = (br.eig[bifpt.idx].eigenvals[bifpt.ind_ev])
    ζ = geteigenvector(floquetsolver, br.eig[bifpt.idx].eigenvecs, bifpt.ind_ev)
    # we normalize it by the sup norm because it could be too small/big in L2 norm
    ζ ./= scaleζ(ζ)
    verbose && println("Done!")

    # compute the full eigenvector
    ζ_a = floquetsolver(Val(:ExtractEigenVector), pbwrap, bifpt.x, setparam(br, bifpt.param), real.(ζ))
    ζs = reduce(vcat, ζ_a)

    # basic normal form structure, empty for now, just a wrapper for the eigenvectors
    nf = PeriodDoubling(bifpt.x, nothing, bifpt.param, pars, getlens(br), nothing, nothing, nothing, :none)
    ζ★ = nothing
    return PeriodDoublingPO(bifpt.x, period, real.(ζs), ζ★, nf, pb, true)
end

function period_doubling_normal_form(pbwrap::PeriodicOrbitFunctionalSh,
                                     br,
                                     ind_bif::Int;
                                     Teigvec::Type{𝒯eigvec} = _getvectortype(br),
                                     nev::Int = length(eigenvalsfrombif(br, ind_bif)),
                                     verbose = false,
                                     lens = getlens(br),
                                     detailed::Val{detailed_type} = Val(true),
                                     scaleζ = norminf,
                                     kwargs_nf...) where {𝒯eigvec, detailed_type}
    verbose && println("━"^53*"\n──▶ Period-doubling normal form computation")
    bifpt = br.specialpoint[ind_bif]
    pars = setparam(br, bifpt.param)

    # we put the problem back to the state it was
    restore_problem!(pbwrap, bifpt.x, pars)
    # we need this conversion when running on GPU and loading the branch from the disk
    x0 = convert(𝒯eigvec, saved_solution(bifpt.x))

    # let us compute the kernel
    verbose && print("├─ computing nullspace of Periodic orbit problem...")
    floquetsolver = geteigensolver(br)
    ζ₋₁ = geteigenvector(floquetsolver, br.eig[bifpt.idx].eigenvecs, bifpt.ind_ev) |> real
    ζ₋₁ = VI.scale!!(ζ₋₁, 1 / scaleζ(ζ₋₁))
    verbose && println("Done!")

    # compute the full eigenvector from ζ₋₁ (which is real)
    ζ_a = floquetsolver(Val(:ExtractEigenVector), pbwrap, x0, setparam(br, bifpt.param), ζ₋₁)
    ζs = x0 isa AbstractVector ? reduce(vcat, ζ_a) : ζ_a # Is po represented by a BorderedArray?

    pd0 = PeriodDoubling(x0, nothing, bifpt.param, pars, lens, nothing, nothing, nothing, :none)
    if ~detailed_type
        sh = get_discretization(pbwrap)
        period = getperiod(sh, pd0.x0, pd0.params)
        ζ★ = nothing
        return PeriodDoublingPO(pd0.x0, period, ζs, ζ★, pd0, sh, true)
    end

    # newton parameter
    optn = get_newton_options(br)
    return period_doubling_normal_form(pbwrap, pd0, (ζ₋₁, ζs), optn; verbose, nev, kwargs_nf...)
end

function period_doubling_normal_form(pbwrap::PeriodicOrbitFunctionalSh{ <: PoincareShooting },
                                pd0::PeriodDoubling,
                                (ζ₋₁, ζs),
                                ::NewtonPar;
                                nev::Int = 3,
                                verbose = false,
                                lens = getlens(pbwrap),
                                kwargs_nf...)
    psh = get_discretization(pbwrap)
    # we put the problem back to the state it was
    restore_problem!(pbwrap, pd0.x0, pd0.params)
    # we need this conversion when running on GPU and loading the branch from the disk
    x0 = saved_solution(pd0.x0)
    period = getperiod(psh, x0, pd0.params)
    ζ★ = nothing
    return PeriodDoublingPO(pd0.x0, period, real.(ζs), ζ★, pd0, psh, true)
end

# We must be able to pass R01 and R11 for Matrix-Free return maps.
function period_doubling_normal_form(pbwrap::PeriodicOrbitFunctionalSh{ <: Shooting },
                                pd0::PeriodDoubling,
                                (ζ₋₁, ζs),
                                optn::NewtonPar;
                                nev::Int = 3,
                                verbose = false,
                                lens = getlens(pbwrap),
                                δ = getdelta(pbwrap),
                                jacobian_Π = nothing,
                                kwargs_nf...)
    sh = get_discretization(pbwrap)
    pars = pd0.params
    period = getperiod(sh, pd0.x0, pars)
    # compute the Poincaré return map, the section is on the first time slice
    Π = PoincareMap(pbwrap, pd0.x0, pars, optn; jacobian = jacobian_Π)
    xₛ = _copy(get_time_slice(sh, Π.po, 1))

    # If M is the monodromy matrix and E := x - <x, e>⋅e with e the eigen
    # vector of M for the eigenvalue 1, then, we find that
    # eigenvector(P) = E ∘ eigenvector(M)
    # E(x) = x .- dot(ζ₁, x) .* ζ₁
    # Also 0 ∈ Σ(dΠ) because Π projects on the section

    _nrm = norminf(Π(xₛ, pars).u - xₛ)
    _nrm > optn.tol && @warn "[PD-NF-PRM] Residual seems large = $_nrm"

    dΠ = jacobian(Π, xₛ, pars)
    if dΠ isa Matrix
        F = LA.eigen(dΠ)
        ind₋₁ = argmin(abs.(F.values .+ 1))
        ev₋₁ = F.vectors[:, ind₋₁]
        F★ = LA.eigen(dΠ')
        ind₋₁★ = argmin(abs.(F★.values .+ 1))
        ev₋₁★ = F★.vectors[:, ind₋₁★]
        @debug "[PD-nf-shooting] vp = " F.values[ev₋₁] F★.values[ev₋₁★]
    else
        eigsolver = EigKrylovKit(;verbose = 2, tol = convert(VI.scalartype(xₛ), 1e-6), x₀ = _copy(xₛ))
        values, evecs, = eigsolver(dΠ, nev)
        @debug "" values
        ind₋₁ = argmin(abs.(values .+ 1))
        ev₋₁ = geteigenvector(eigsolver, evecs, ind₋₁)
        dΠ★ = dx -> d1F_adjoint(Π, xₛ, pars, dx)
        values★, evecs★, = eigsolver(dΠ★, nev)
        ind₋₁★ = argmin(abs.(values★ .+ 1))
        ev₋₁★ = geteigenvector(eigsolver, evecs★, ind₋₁★)
        @debug "[PD-nf-shooting] vp = " values[ind₋₁] values★[ind₋₁★] values
    end

    # normalize eigenvectors
    ev₋₁ ./= sqrt(VI.inner(ev₋₁, ev₋₁))
    ev₋₁★ ./= VI.inner(ev₋₁, ev₋₁★)

    # careful: we used jacobian for dΠ, so let's use the same here.
    jacΠ = jacobian_Π isa MatrixFree ? (x,p)->dx->d1F(Π, x, p, dx).u : (x,p) -> jacobian(Π, x, p)
    probΠ = BifurcationProblem(
            (x,p) -> Π(x,p).u,
            xₛ, pars, lens ;
            J = jacΠ,
            d2F = (x,p,h1,h2)    -> d2F(Π,x,p,h1,h2).u,
            d3F = (x,p,h1,h2,h3) -> d3F(Π,x,p,h1,h2,h3).u,
            R11 = (x,p,h1) -> BifurcationKit.R11(Π,x,p,h1).u,
            R01 = (x,p) -> BifurcationKit.R01(Π,x,p).u,
            )

    pd1 = PeriodDoubling(xₛ, nothing, pd0.p, pars, lens, ev₋₁, ev₋₁★, nothing, :none)
    # normal form computation
    pd = period_doubling_normal_form(probΠ, pd1, optn.linsolver; verbose)
    ζ★ = nothing
    return PeriodDoublingPO(pd0.x0, period, real(ζs), ζ★, pd, sh, true)
end

function period_doubling_normal_form(pbwrap::PeriodicOrbitFunctionalColl,
                                br,
                                ind_bif::Int;
                                Teigvec::Type{𝒯eigvec} = _getvectortype(br),
                                verbose = false,
                                nev::Int = length(eigenvalsfrombif(br, ind_bif)),
                                prm::Val{prm_type} = Val(false),
                                detailed::Val{detailed_type} = Val(true),
                                kwargs_nf...) where {𝒯eigvec, prm_type, detailed_type}
    # first, get the bifurcation point parameters
    verbose && println("━"^53*"\n──▶ Period-Doubling normal form computation")
    bifpt = br.specialpoint[ind_bif]
    par = setparam(br, bifpt.param)

    # we put the problem back to the state it was
    restore_problem!(pbwrap, bifpt.x, par)
    # we need this conversion when running on GPU and loading the branch from the disk
    x0 = convert(𝒯eigvec, saved_solution(bifpt.x))

    pd0 = PeriodDoubling(x0, nothing, bifpt.param, par, getlens(br), nothing, nothing, nothing, :none)
    if ~prm_type
        # method based on Iooss method
        return period_doubling_normal_form_iooss(pbwrap, pd0; detailed, verbose, nev, kwargs_nf...)
    end
    # method based on Poincaré Return Map (PRM)
    # newton parameter
    optn = get_newton_options(br)
    return period_doubling_normal_form_prm(pbwrap, pd0, optn; detailed, verbose, nev, kwargs_nf...)
end

function period_doubling_normal_form_iooss(pbwrap,
                                pd::PeriodDoubling;
                                nev::Int = 3,
                                verbose = false,
                                lens = getlens(pbwrap),
                                detailed::Val{detailed_type} = Val(true),
                                kwargs_nf...) where {detailed_type}
    # based on the article
    # Kuznetsov, Yu. A., W. Govaerts, E. J. Doedel, and A. Dhooge. “Numerical Periodic Normalization for Codim 1 Bifurcations of Limit Cycles.” SIAM Journal on Numerical Analysis https://doi.org/10.1137/040611306.
    # on page 1243
    # there are a lot of mistakes in the above paper, it seems better to look at https://webspace.science.uu.nl/~kouzn101/NBA/LC2.pdf
    # see also Witte, V. De, F. Della Rossa, W. Govaerts, and Yu. A. Kuznetsov. “Numerical Periodic Normalization for Codim 2 Bifurcations of Limit Cycles” SIAM Journal on Applied Dynamical Systems. https://doi.org/10.1137/120874904.
    coll = get_discretization(pbwrap)
    N, m, Ntst = size(coll)
    par = pd.params
    T = getperiod(coll, pd.x0, par)
    lens = getlens(coll)
    𝒯 = eltype(coll)

    VF = coll.prob_vf
    F(u, pars) = residual(VF, u, pars)
    dₚF(u, pars) = R01(VF, u, pars)
    A(u, pars, du) = dF(VF, u, pars, du)
    R11vf(u, pars, du) = R11(VF, u, pars, du)
    B(u, pars, du1, du2)      = d2F(VF, u, pars, du1, du2)
    C(u, pars, du1, du2, du3) = d3F(VF, u, pars, du1, du2, du3)

    _rand(n, r = 2) = 𝒯(r) .* (rand(𝒯, n) .- 1//2)  # centered uniform random variables
    local ∫(u, v) = BifurcationKit.∫(coll, u, v, 1) # define integral with coll parameters
    local ∫_gauss(u, v) = BifurcationKit.∫_gauss(coll, u, v, 1) # integral over Gauss-point arrays

    #########
    # compute v1
    # the problem pbwrap should have been restored here.
    # we first compute the floquet eigenvector for μ = -1
    # we use an extended linear system for this
    jac = jacobian(pbwrap, saved_solution(pd.x0), par)
    J = copy(jac) # we put copy to not alias FloquetWrapper.jacpb
    nj = size(J, 1)
    J[end, :] .= _rand(nj); J[:, end] .= _rand(nj)
    J[end, end] = 0
    # enforce PD boundary condition
    J[end-N:end-1, 1:N] .= LA.I(N)
    J[end-N:end-1, end-N:end-1] .= LA.I(N)

    rhs = zeros(𝒯, nj); rhs[end] = 1;
    k = J  \ rhs; k = k[begin:end-1]; k ./= norm(k) #≈ ker(J)
    l = J' \ rhs; l = l[begin:end-1]; l ./= norm(l)

    # update the borders to have less singular matrix J
    J[end, begin:end-1] .= k
    J[begin:end-1, end] .= l

    # right Floquet eigenvectors
    vr = J \ rhs

    v₁  = @view vr[begin:end-1]
    v₁ ./= sqrt(∫(vr, vr)) # this modifies v₁ by reference

    # if we just want the eigenvectors
    if ~detailed_type
        return PeriodDoublingPO(pd.x0, T, v₁, nothing, (@set pd.nf = (a = 0, b3 = 0)), coll, false)
    end

    #########
    # compute v1★
    J★ = po_analytical_jacobian(coll, saved_solution(pd.x0), par; _transpose = Val(true), ρF = -1)
    J★[end, :] .= _rand(nj)
    J★[:, end] .= _rand(nj)
    J★[end, end] = 0
    # enforce PD boundary condition
    J★[end-N:end-1, 1:N] .= LA.I(N)
    J★[end-N:end-1, end-N:end-1] .= LA.I(N)

    rhs = zeros(𝒯, nj); rhs[end] = 1;
    k = J★  \ rhs; k = k[begin:end-1]; k ./= norm(k) # ≈ ker(J)
    l = J★' \ rhs; l = l[begin:end-1]; l ./= norm(l)

    vl = J★ \ rhs
    v₁★ = @view vl[begin:end-1]
    v₁★ ./= 2∫(vl, vr)

    # convention notation. We use the ₛ to indicates time slices which
    # are of size (N, Ntxt⋅m + 1)
    v₁ₛ  = get_time_slices(coll, vcat(v₁ , 1))
    v₁★ₛ = get_time_slices(coll, vcat(v₁★, 1))

    @assert ∫(v₁★ₛ, v₁ₛ) ≈ 1/2
    @assert ∫(v₁ₛ, v₁ₛ)  ≈ 1

    u₀ₛ = get_time_slices(coll, pd.x0) # periodic solution at bifurcation

    # all the nonlinear terms below are evaluated at the Gauss points
    # (the row layout of the collocation operator J), interpolating the
    # node slices with the Lagrange matrix Lg
    mesh = getmesh(coll)
    Lg, _ = get_Ls(coll.mesh_cache)
    u₀g   = zeros(𝒯, N, m*Ntst) # orbit at the Gauss points
    v₁g   = zero(u₀g) # v₁ at the Gauss points
    v₁★g  = zero(u₀g) # v₁★ at the Gauss points
    rg    = UnitRange(1, m+1); rg_l = UnitRange(1, m)
    @inbounds for _ in 1:Ntst
        u₀g[:, rg_l] .= u₀ₛ[:, rg] * Lg
        v₁g[:, rg_l] .= v₁ₛ[:, rg] * Lg
        v₁★g[:, rg_l] .= v₁★ₛ[:, rg] * Lg
        rg   = rg   .+ m
        rg_l = rg_l .+ m
    end
    Fu₀g = zero(u₀g) # F(u₀)          at the Gauss points
    Ag   = zero(u₀g) # A(u₀, v₁)      at the Gauss points
    Bg   = zero(u₀g) # B(u₀, v₁, v₁)  at the Gauss points
    Cg   = zero(u₀g) # C(u₀, v₁, v₁, v₁) at the Gauss points
    @inbounds for p in axes(Cg, 2)
        Fu₀g[:, p] .= F(u₀g[:, p], par)
        Ag[:, p]   .= A(u₀g[:, p], par, v₁g[:, p])
        Bg[:, p]   .= B(u₀g[:, p], par, v₁g[:, p], v₁g[:, p])
        Cg[:, p]   .= C(u₀g[:, p], par, v₁g[:, p], v₁g[:, p], v₁g[:, p])
    end

    ###################
    # computation of ψ★, recall the BC ψ★(0) = ψ★(1)
    # for this, we generate the linear problem analytically
    # note that we could obtain the same by modifying inplace 
    # the previous linear problem J
    Jψ = po_analytical_jacobian(coll, saved_solution(pd.x0), par; _transpose = Val(true), ρF = -1)
    Jψ[end-N:end-1, 1:N] .= -LA.I(N)
    Jψ[end-N:end-1, end-N:end-1] .= LA.I(N)
    # build the extended linear problem
    Jψ[end, :] .= _rand(nj)
    Jψ[:, end] .= _rand(nj)
    Jψ[end, end] = 0

    # update the borders to have less singular matrix Jψ
    k = Jψ  \ rhs; k = k[begin:end-1]; k ./= norm(k)
    l = Jψ' \ rhs; l = l[begin:end-1]; l ./= norm(l)
    Jψ[end, begin:end-1] .= k
    Jψ[begin:end-1, end] .= l

    ψ₁★ = Jψ \ rhs
    ψ₁★ₛ = get_time_slices(coll, ψ₁★)
    ψ₁★g = zero(u₀g)
    rg    = UnitRange(1, m+1); rg_l = UnitRange(1, m)
    @inbounds for _ in 1:Ntst
        ψ₁★g[:, rg_l] .= ψ₁★ₛ[:, rg] * Lg
        rg   = rg   .+ m
        rg_l = rg_l .+ m
    end
    # scale ψ₁★ so that <ψ₁★, F(u₀)> = 1/2
    qψ = 2∫_gauss(ψ₁★g, Fu₀g)
    ψ₁★ ./= qψ
    ψ₁★g ./= qψ
    @assert ∫_gauss(ψ₁★g, Fu₀g) ≈ 1/2

    # computation of a₁
    a₁ = ∫_gauss(ψ₁★g, Bg)
            # _plot(vcat(vec(ψ₁★ₛ),1), label = "ψ1star")
            # _plot(vcat(vec(@. Bg),1), label = "Bg")
            # return a₁

    ###################
    # computation of h₂
    r₂ = 0 .* ψ₁★ₛ # N x (m*Ntst+1), RHS in the row layout of J (last column = BC)
    @inbounds for j in 1:Ntst
        dt = (mesh[j+1] - mesh[j]) / 2
        @inbounds for p in (j-1)*m+1 : j*m
            r₂[:, p] .= dt .* (Bg[:, p] .- 2a₁ .* Fu₀g[:, p])
        end
    end
    r₂[:, end] .= 0   # BC row
    if abs(∫_gauss(ψ₁★g, Bg) - 2a₁ * ∫_gauss(ψ₁★g, Fu₀g)) > 1e-12
        @warn "[PD-Iooss] The RHS of h₂ should be orthogonal to ψ₁★. We found $(∫_gauss(ψ₁★g, Bg) - 2a₁ * ∫_gauss(ψ₁★g, Fu₀g))"
    end
    border_ψ₁ = ForwardDiff.gradient(x -> ∫( reshape(x, size(ψ₁★ₛ)), ψ₁★ₛ),
                                     zeros(𝒯, length(ψ₁★ₛ))
                                    )
    # we could perhaps save the re-computation of J here and use the previous J
    jac = jacobian(pbwrap, saved_solution(pd.x0), par)
    J = copy(jac)
    J[end-N:end-1, 1:N] .= -LA.I(N)
    J[end-N:end-1, end-N:end-1] .= LA.I(N)
    # add borders
    J[end, begin:end-1] .= border_ψ₁ # integral condition
    J[:, end] .= ψ₁★
    J[end, end] = 0
    h₂ = J \ vcat(vec(r₂), 0)
    h₂ₛ = get_time_slices(coll, h₂)
    if abs(∫( ψ₁★ₛ, h₂ₛ)) > 1e-10
        @warn "[PD-Iooss] The integral ∫(ψ₁★ₛ, h₂ₛ) should be zero. We found $(∫(  ψ₁★ₛ, h₂ₛ ))."
    end
    if abs(h₂[end]) > 1e-10
        @warn "[PD-Iooss] h₂[end] should be zero. We found $(h₂[end])."
    end

    ###################
    # computation of c
    # we need B(t, v₁(t), h₂(t))
    h₂g = zero(u₀g)
    rg    = UnitRange(1, m+1); rg_l = UnitRange(1, m)
    @inbounds for _ in 1:Ntst
        h₂g[:, rg_l] .= h₂ₛ[:, rg] * Lg
        rg   = rg   .+ m
        rg_l = rg_l .+ m
    end
    Bgh₂ = zero(u₀g) # B(u₀, h₂, v₁) at the Gauss points
    @inbounds for p in axes(Bgh₂, 2)
        Bgh₂[:, p] .= B(u₀g[:, p], par, h₂g[:, p], v₁g[:, p])
    end

    IC = ∫_gauss(v₁★g, Cg)
    IB = ∫_gauss(v₁★g, Bgh₂)
    IA = ∫_gauss(v₁★g, Ag)
    c = 1/(3T) * IC + IB - 2a₁/T * IA

    @debug "[PD-Iooss]" IB 2a₁/T * IA

    ###################
    # computation of a₀₁
    ∂Fu₀g = zero(u₀g) # dₚF(u₀) at the Gauss points
    @inbounds for p in axes(∂Fu₀g, 2)
        ∂Fu₀g[:, p] .= dₚF(u₀g[:, p], par)
    end
    a₀₁ = 2∫_gauss(ψ₁★g, ∂Fu₀g)

    ###################
    # computation of h₀₁
    #                     ∂ₜh₀₁ - A(t)h₀₁ = F₀₁(t) - a₀₁⋅∂u₀
    r₀₁ = 0 .* ψ₁★ₛ # N x (m*Ntst+1), RHS in the row layout of J (last column = BC)
    @inbounds for j in 1:Ntst
        dt = (mesh[j+1] - mesh[j]) / 2
        @inbounds for p in (j-1)*m+1 : j*m
            r₀₁[:, p] .= dt .* (∂Fu₀g[:, p] .- a₀₁ .* Fu₀g[:, p])
        end
    end
    r₀₁[:, end] .= 0   # BC row
    jac = jacobian(pbwrap, saved_solution(pd.x0), par)
    J = copy(jac)
    J[end-N:end-1, 1:N] .= -LA.I(N)
    J[end-N:end-1, end-N:end-1] .= LA.I(N)
    # add borders
    J[end, begin:end-1] .= border_ψ₁ # integral condition
    J[:, end] .= ψ₁★
    J[end, end] = 0
    h₀₁ = J \ vcat(vec(r₀₁), 0)
    h₀₁ₛ = get_time_slices(coll, h₀₁)

    ###################
    # computation of c₁₁
    #                   < w★, -B(t,h01,w) - R11*w + c11*w + a01*wdot > = 0
    # hence:
    #                   c11 = < w★, B(t,h01,w) + R11*w + c11*w - a01*wdot >
    h₀₁g = zero(u₀g)
    rg    = UnitRange(1, m+1); rg_l = UnitRange(1, m)
    @inbounds for _ in 1:Ntst
        h₀₁g[:, rg_l] .= h₀₁ₛ[:, rg] * Lg
        rg   = rg   .+ m
        rg_l = rg_l .+ m
    end
    rhsc11_g = zero(u₀g)
    @inbounds for p in axes(rhsc11_g, 2)
        rhsc11_g[:, p] .= B(u₀g[:, p], par, v₁g[:, p], h₀₁g[:, p]) .+ R11vf(u₀g[:, p], par, v₁g[:, p])
    end
    c₁₁ = ∫_gauss(v₁★g, rhsc11_g) - a₀₁ * IA
    c₁₁ *= 2

    # we want the parameter a, not the rescaled a₁
    nf = (a = a₁/T, b3 = c, h₂ₛ, ψ₁★ₛ, v₁ₛ, a₀₁, c₁₁) # keep b3 for PD-codim 2
    newpd = @set pd.nf = nf
    @debug "[PD-NF-Iooss]" a₁ c
    if real(c) < 0
        @reset newpd.type = :SuperCritical
    else
        @reset newpd.type = :SubCritical
    end
    return PeriodDoublingPO(pd.x0, T, v₁, v₁★, newpd, coll, false)
end

function period_doubling_normal_form_prm(pbwrap::PeriodicOrbitFunctionalColl,
                                    pd0::PeriodDoubling,
                                    optn::NewtonPar;
                                    nev::Int = 3,
                                    δ = getdelta(pbwrap),
                                    verbose = false,
                                    detailed::Val{detailed_type} = Val(true),
                                    lens = getlens(pbwrap),
                                    kwargs_nf...) where {detailed_type}
    @debug "PD normal form collocation, method PRM"
    coll = get_discretization(pbwrap)
    𝒯 = eltype(coll)
    N, m, Ntst = size(coll)
    pars = pd0.params
    T = getperiod(coll, pd0.x0, pars)

    Π = PoincareMap(pbwrap, pd0.x0, pars, optn)
    xₛ = pd0.x0[1:N]
    dΠ = jacobian(Π, xₛ, pars)
    F = LA.eigen(dΠ)

    ind₋₁ = argmin(abs.(F.values .+ 1))
    ev₋₁ = F.vectors[:, ind₋₁]
    Fp = LA.eigen(dΠ')
    ind₋₁ = argmin(abs.(Fp.values .+ 1))
    ev₋₁p = Fp.vectors[:, ind₋₁]

    # normalize eigenvectors
    ev₋₁ ./= sqrt(LA.dot(ev₋₁, ev₋₁))
    ev₋₁p ./= LA.dot(ev₋₁, ev₋₁p)

    probΠ = BifurcationProblem(
            (x,p) -> Π(x,p).u,
            xₛ, pars, lens ;
            J = (x,p) -> jacobian(Π, x, p),
            jvp = (x,p,dx) -> d1F(Π, x, p, dx).u,
            d2F = (x,p,h1,h2)    -> d2F(Π,x,p,h1,h2).u,
            d3F = (x,p,h1,h2,h3) -> d3F(Π,x,p,h1,h2,h3).u,
            R01 = (x,p) -> BifurcationKit.R01(Π,x,p).u,
            R11 = (x,p,h1) -> BifurcationKit.R11(Π,x,p,h1).u,
            )

    pd1 = PeriodDoubling(xₛ, nothing, pd0.p, pars, lens, ev₋₁, ev₋₁p, nothing, :none)
    pd = detailed_type ? period_doubling_normal_form(probΠ, pd1, optn.linsolver; verbose) : nothing

    # we get the floquet eigenvectors for μ = -1
    jac = jacobian(pbwrap, pd0.x0, pars)
    # remove borders
    J = copy((jac))
    nj = size(J, 1)
    J[end, :] .= rand(nj)
    J[:, end] .= rand(nj)
    # enforce PD boundary condition
    J[end-N:end-1, 1:N] .= LA.I(N)
    rhs = zeros(nj); rhs[end] = 1
    q = J  \ rhs; q = q[begin:end-1]; q ./= norm(q)
    p = J' \ rhs; p = p[begin:end-1]; p ./= norm(p)

    J[end, begin:end-1] .= q
    J[begin:end-1, end] .= p

    vl = J' \ rhs
    vr = J  \ rhs

    v₁  = @view vr[begin:end-1]
    v₁★ = @view vl[begin:end-1]

    return PeriodDoublingPO(pd0.x0, pd0.x0[end], v₁, v₁★, pd, coll, true)
end
#━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
function neimark_sacker_normal_form(pbwrap::AbstractPeriodicOrbitProblem,
                                br::AbstractBranchResult,
                                ind_bif::Int;
                                Teigvec::Type{𝒯eigvec} = _getvectortype(br),
                                nev::Int = length(eigenvalsfrombif(br, ind_bif)),
                                verbose = false,
                                lens = getlens(br),
                                scaleζ = norminf,
                                kwargs_nf...) where {𝒯eigvec}
    disc = get_discretization(pbwrap)
    bifpt = br.specialpoint[ind_bif]
    pars = setparam(br, bifpt.param)
    period = getperiod(disc, bifpt.x, pars)

    # get the eigenvalue
    eigRes = br.eig
    λₙₛ = eigRes[bifpt.idx].eigenvals[bifpt.ind_ev]
    ωₙₛ = imag(λₙₛ)

    ns0 = NeimarkSacker(bifpt.x, nothing, bifpt.param, ωₙₛ, pars, getlens(br), nothing, nothing, nothing, :none)
    return NeimarkSackerPO(bifpt.x, period, bifpt.param, ωₙₛ, nothing, nothing, ns0, pbwrap, true)
end

function neimark_sacker_normal_form(pbwrap::PeriodicOrbitFunctionalColl,
                                br::AbstractBranchResult,
                                ind_bif::Int;
                                Teigvec::Type{𝒯eigvec} = _getvectortype(br),
                                verbose = false,
                                nev::Int = length(eigenvalsfrombif(br, ind_bif)),
                                prm::Val{prm_type} = Val(false),
                                detailed::Val{detailed_type} = Val(true),
                                kwargs_nf...) where {𝒯eigvec, prm_type, detailed_type}
    verbose && println("━"^53*"\n──▶ Neimark-Sacker normal form computation")
    # get the bifurcation point parameters
    coll = get_discretization(pbwrap)
    N, m, Ntst = size(coll)
    bifpt = br.specialpoint[ind_bif]

    par = setparam(br, bifpt.param)
    # we put the problem back to the state it was
    restore_problem!(pbwrap, bifpt.x, par)
    # we need this conversion when running on GPU and loading the branch from the disk
    x0 = convert(𝒯eigvec, saved_solution(bifpt.x))

    period = getperiod(coll, x0, par)

    # get the eigenvalue
    eigRes = br.eig
    λₙₛ = eigRes[bifpt.idx].eigenvals[bifpt.ind_ev]
    ωₙₛ = abs(imag(λₙₛ))

    ns0 = NeimarkSacker(x0, nothing, bifpt.param, ωₙₛ, par, getlens(br), nothing, nothing, nothing, :none)

    if ~detailed_type
        return NeimarkSackerPO(x0, period, bifpt.param, ωₙₛ, nothing, nothing, ns0, pbwrap, true)
    end

    if prm_type # method based on Poincare Return Map (PRM)
        # newton parameter
        optn = get_newton_options(br)
        return neimark_sacker_normal_form_prm(pbwrap, ns0, optn; verbose, nev, kwargs_nf...)
    end
    # method based on Iooss method
    neimark_sacker_normal_form_iooss(pbwrap, ns0)
end

"""
$(TYPEDSIGNATURES)

Build a `BifurcationProblem` for the Poincaré return map of a collocation-based
periodic orbit, together with the analytic derivatives needed by the normal
forms.

Returns a named tuple with fields `Π`, `xₛ`, `dΠ`, `d1Π` … `d5Π`, `JΠ`,
`probΠ`, `period`, `coll` and `N`.
"""
function _make_prm_problem_from_coll(pbwrap, x0, pars, lens, optn;
                                     δ = getdelta(pbwrap),
                                     verbose = false)
    coll = get_discretization(pbwrap)
    N, m, Ntst = size(coll)
    𝒯 = eltype(coll)
    period = getperiod(coll, x0, pars)

    Π = PoincareMap(pbwrap, x0, pars, optn)
    xₛ = x0[1:N]
    dΠ = jacobian(Π, xₛ, pars)

    # Analytic derivatives of the Poincaré map (implicit differentiation of the
    # collocation flow).
    _d1Π(x, p, dx) = d1F(Π, x, p, dx).u
    _d2Π(x, p, dx1, dx2) = d2F(Π, x, p, dx1, dx2).u
    _d3Π(x, p, dx1, dx2, dx3) = d3F(Π, x, p, dx1, dx2, dx3).u

    _iscomplexop(dx) = eltype(dx) <: Complex
    d1Π(x, p, dx) = _iscomplexop(dx) ? _d1Π(x, p, real.(dx)) .+ im .* _d1Π(x, p, imag.(dx)) : _d1Π(x, p, dx)
    function d2Π(x, p, dx1, dx2)
        if _iscomplexop(dx1) || _iscomplexop(dx2)
            B(a, b) = _d2Π(x, p, a, b)
            a, b = real.(dx1), imag.(dx1)
            c, d = real.(dx2), imag.(dx2)
            return B(a, c) .- B(b, d) .+ im .* (B(a, d) .+ B(b, c))
        end
        return _d2Π(x, p, dx1, dx2)
    end
    function d3Π(x, p, dx1, dx2, dx3)
        if _iscomplexop(dx1) || _iscomplexop(dx2) || _iscomplexop(dx3)
            comps = ((real.(dx1), imag.(dx1)), (real.(dx2), imag.(dx2)), (real.(dx3), imag.(dx3)))
            out = _d3Π(x, p, comps[1][1], comps[2][1], comps[3][1])
            for (e1, v1) in enumerate(comps[1]), (e2, v2) in enumerate(comps[2]), (e3, v3) in enumerate(comps[3])
                c = (im)^((e1 - 1) + (e2 - 1) + (e3 - 1))
                out = out .+ c .* _d3Π(x, p, v1, v2, v3)
            end
            return out
        end
        return _d3Π(x, p, dx1, dx2, dx3)
    end
    # R40/R50 are outside the analytic scope for now: differentiate d3Π by finite
    # differences (only used for the generalized period-doubling normal form).
    δ1 = convert(𝒯, δ)
    δ4 = δ1^(1/4)
    δ5 = δ1^(1/5)
    d4Π(x, p, dx1, dx2, dx3, dx4) = (d3F(Π, x .+ δ4 .* dx4, p, dx1, dx2, dx3).u .- d3F(Π, x .- δ4 .* dx4, p, dx1, dx2, dx3).u) ./ (2δ4)
    d5Π(x, p, dx1, dx2, dx3, dx4, dx5) = (d4Π(x .+ δ5 .* dx5, p, dx1, dx2, dx3, dx4) .- d4Π(x .- δ5 .* dx5, p, dx1, dx2, dx3, dx4)) ./ (2δ5)
    JΠ(x, p) = jacobian(Π, x, p)

    probΠ = BifurcationProblem(
        (x, p) -> Π(x, p).u,
        xₛ, pars, lens;
        jvp = d1Π,
        J = JΠ,
        d2F = d2Π,
        d3F = d3Π,
        R40 = d4Π,
        R50 = d5Π,
        R01 = (x,p) -> BifurcationKit.R01(Π,x,p).u,
        R02 = FiniteDifferences(),
        R11 = (x,p,h1) -> BifurcationKit.R11(Π,x,p,h1).u,
    )

    _nrm = norminf(Π(xₛ, pars).u - xₛ)
    verbose && _nrm > 1e-12 && @warn "[PRM collocation] residual = $_nrm"
    return (; Π, xₛ, dΠ, d1Π, d2Π, d3Π, d4Π, d5Π, JΠ, probΠ, period, coll, N)
end

function neimark_sacker_normal_form_prm(pbwrap::PeriodicOrbitFunctionalColl,
                                    ns0::NeimarkSacker,
                                    optn::NewtonPar;
                                    nev::Int = 3,
                                    δ = getdelta(pbwrap),
                                    verbose = false,
                                    lens = getlens(pbwrap),
                                    kwargs_nf...)
    @debug "method PRM"
    coll = get_discretization(pbwrap)
    𝒯 = eltype(coll)
    N, m, Ntst = size(coll)
    pars = ns0.params
    T = getperiod(coll, ns0.x0, pars)

    (; Π, xₛ, dΠ, probΠ) = _make_prm_problem_from_coll(pbwrap, ns0.x0, pars, lens, optn; δ, verbose)

    F = LA.eigen(dΠ)

    _nrm = norm(Π(xₛ, pars).u - xₛ, Inf)
    _nrm > 1e-12 && @warn "$_nrm"

    ####
    ind = argmin(abs.(log.(complex.(F.values)) .- Complex(0, ns0.ω )))
    ev = F.vectors[:, ind]
    Fp = LA.eigen(dΠ')
    indp = argmin(abs.(log.(complex.(Fp.values)) .+ Complex(0, ns0.ω )))
    evp = Fp.vectors[:, indp]

    # normalize eigenvectors
    ev ./= sqrt(LA.dot(ev, ev))
    evp ./= LA.dot(ev, evp)

    ns1 = NeimarkSacker(xₛ, nothing, ns0.p, ns0.ω, pars, lens, ev, evp, nothing, :none)
    ns = neimark_sacker_normal_form(probΠ, ns1, optn.linsolver; verbose)
    ev★ = nothing
    return NeimarkSackerPO(ns0.x0, T, ns0.p, ns0.ω, ev, ev★, ns, coll, true)
end

function neimark_sacker_normal_form_iooss(pbwrap::PeriodicOrbitFunctionalColl,
                                        ns::NeimarkSacker;
                                        NRMDEBUG::Val{_NRMDEBUG} = Val(false), # normalise to compare to ApproxFun
                                        ) where {_NRMDEBUG}
    @debug "method IOOSS, NRM = $NRMDEBUG"

    # based on the article
    # Kuznetsov, Yu. A., W. Govaerts, E. J. Doedel, and A. Dhooge. “Numerical Periodic Normalization for Codim 1 Bifurcations of Limit Cycles.” SIAM Journal on Numerical Analysis 43, no. 4 (January 2005): 1407–35. https://doi.org/10.1137/040611306.
    # there are a lot of mistakes in the above paper, it seems better to look at https://webspace.science.uu.nl/~kouzn101/NBA/LC2.pdf
    coll = get_discretization(pbwrap)
    N, m, Ntst = size(coll)
    par = ns.params
    T = getperiod(coll, ns.x0, par)
    𝒯 = eltype(coll)

    F(u, pars) = residual(coll.prob_vf, u, pars)
    A(u, p, du) = apply(jacobian(coll.prob_vf, u, p), du)
    B(u, p, du1, du2)      = BilinearMap( (dx1, dx2)      -> d2F(coll.prob_vf, u, p, dx1, dx2))(du1, du2)
    C(u, p, du1, du2, du3) = TrilinearMap((dx1, dx2, dx3) -> d3F(coll.prob_vf, u, p, dx1, dx2, dx3))(du1, du2, du3)

    _plot(x; k...) = (_sol = get_periodic_orbit(coll, x, 1);display(plot(_sol.t, _sol.u'; k...)))
    _rand(n, r = 2) = 𝒯(r) .* (rand(𝒯, n) .- 1//2)        # centered uniform random variables
    local ∫(u, v) = BifurcationKit.∫(coll, u, v, 1) # define integral with coll parameters
    local ∫_gauss(u, v) = BifurcationKit.∫_gauss(coll, u, v, 1) # integral over Gauss-point arrays

    #########
    # compute v1
    # the problem pbwrap should have been restored here.
    # we first compute the NS floquet eigenvector
    # we use an extended linear system for this with periodic BC
    # J = D  -  T*A(t) + iθ/T
    θ = abs(ns.ω)
    J = po_analytical_jacobian(coll, ns.x0, par; ρI = Complex(0, -θ/T), 𝒯 = Complex{𝒯})

    nj = size(J, 1)
    J[end, :] .= _rand(nj); J[:, end] .= _rand(nj)
    J[end, end] = 0

    rhs = zeros(𝒯, nj); rhs[end] = 1
    k = J  \ rhs; k = k[begin:end-1]; k ./= norm(k) # ≈ ker(J)
    l = J' \ rhs; l = l[begin:end-1]; l ./= norm(l)

    # update the borders to have less singular matrix J
    J[end, begin:end-1] .= k
    J[begin:end-1, end] .= l

    # Floquet eigenvectors
    vr = J  \ rhs
    v₁  = @view vr[begin:end-1]
    v₁ ./= sqrt(∫(vr, vr))
    v₁ₛ = get_time_slices(coll, vcat(v₁, 1))
                if _NRMDEBUG; v₁ₛ .*= (-0.4238149014771724 - 0.32924318979676237im)/v₁ₛ[1,1]; end
    # re-scale the eigenvector
    v₁ₛ ./= sqrt(∫(v₁ₛ, v₁ₛ))
    v₁ = vec(v₁ₛ)
    @assert ∫(v₁ₛ, v₁ₛ) ≈ 1

    #########
    # compute ϕ1star, with periodic BC
    # Jϕ = D  +  T * Aᵗ(t)
    Jϕ = po_analytical_jacobian(coll, ns.x0, par; _transpose = Val(true), ρF = -1)
    Jϕ[end-N:end-1, 1:N] .= -LA.I(N)
    Jϕ[end-N:end-1, end-N:end-1] .= LA.I(N)
    # build the extended linear problem
    Jϕ[end, :] .= _rand(nj)
    Jϕ[:, end] .= _rand(nj)
    Jϕ[end, end] = 0

    # update the borders to have less singular matrix Jψ
    k = Jϕ  \ rhs; k = k[begin:end-1]; k ./= norm(k)
    l = Jϕ' \ rhs; l = l[begin:end-1]; l ./= norm(l)
    Jϕ[end, begin:end-1] .= k
    Jϕ[begin:end-1, end] .= l

    ϕ₁★ = Jϕ \ rhs
    ϕ₁★ₛ = get_time_slices(coll, ϕ₁★)

    u₀ₛ = get_time_slices(coll, ns.x0) # periodic solution at bifurcation

    # the homological equations are enforced at the Gauss points (the row layout of J);
    # interpolate the node slices to the Gauss points with the Lagrange matrix Lg
    mesh = getmesh(coll)
    Lg, _ = get_Ls(coll.mesh_cache)
    u₀g   = zeros(𝒯, N, m*Ntst)          # orbit at the Gauss points
    v₁g   = zeros(Complex{𝒯}, N, m*Ntst) # v₁ at the Gauss points
    ϕ₁★g  = zero(v₁g)                    # ϕ₁★ at the Gauss points
    Fu₀g  = zero(v₁g)                    # F(u₀) at the Gauss points
    Bg    = zero(v₁g)                    # B(u₀, v₁, conj v₁) at the Gauss points
    rg    = UnitRange(1, m+1); rg_l = UnitRange(1, m)
    @inbounds for _ in 1:Ntst
        u₀g[:, rg_l] .= u₀ₛ[:, rg] * Lg
        v₁g[:, rg_l] .= v₁ₛ[:, rg] * Lg
        ϕ₁★g[:, rg_l] .= ϕ₁★ₛ[:, rg] * Lg
        @inbounds for l in Base.OneTo(m)
            Fu₀g[:, rg_l[l]] .= F(u₀g[:, rg_l[l]], par)
            Bg[:, rg_l[l]] .= B(u₀g[:, rg_l[l]], par, v₁g[:, rg_l[l]], conj(v₁g[:, rg_l[l]]))
        end
        rg   = rg   .+ m
        rg_l = rg_l .+ m
    end

    #########
    # compute a₁
    q = ∫_gauss(ϕ₁★g, Fu₀g)
    # a = ∫ < ϕ₁★, B(v1, conj v1) > with B evaluated at the Gauss points
    ϕ₁★ ./= q
    ϕ₁★g ./= q
    @assert ∫_gauss(ϕ₁★g, Fu₀g) ≈ 1
    a₁ = ∫_gauss(ϕ₁★g, Bg)

    #########
    # compute v1star
    # J = D  +  T*Aᵗ(t) + iθ/T
    J = po_analytical_jacobian(coll, ns.x0, par; ρI = Complex(0, -θ/T), 𝒯 = Complex{𝒯}, _transpose = Val(true), ρF = -1)

    nj = size(J, 1)
    J[end, :] .= _rand(nj); J[:, end] .= _rand(nj)
    J[end, end] = 0

    rhs = zeros(𝒯, nj); rhs[end] = 1
    k = J  \ rhs; k = k[begin:end-1]; k ./= norm(k) # ≈ ker(J)
    l = J' \ rhs; l = l[begin:end-1]; l ./= norm(l)

    # update the borders to have less singular matrix J
    J[end, begin:end-1] .= k
    J[begin:end-1, end] .= l

    # left / right Floquet eigenvectors
    vr = J  \ rhs
    v₁★  = @view vr[begin:end-1]
    v₁★ₛ = get_time_slices(coll, vcat(v₁★, 1))
    v₁★ₛ ./= conj(∫(v₁★ₛ, v₁ₛ))
                if _NRMDEBUG; v₁★ₛ .*= (-1.0388609772214439 - 4.170067699081798im)/v₁★ₛ[1,1];end
    # re-scale the eigenvector
    v₁★ₛ ./= conj(∫(v₁★ₛ, v₁ₛ))
    v₁★ = vec(v₁★ₛ)
    @assert ∫(v₁★ₛ, v₁ₛ) ≈ 1
    #########
    # compute h20
    # solution of (d/dt - A + 2iω)h = B(v1, v1)
    r₂₀ = 0 .* v₁★ₛ # N x (m*Ntst+1), RHS in the row layout of J (last column = BC)
    @inbounds for j in 1:Ntst
        dt = (mesh[j+1] - mesh[j]) / 2
        @inbounds for p in (j-1)*m+1 : j*m
            r₂₀[:, p] .= dt .* B(@view(u₀g[:, p]), par, @view(v₁g[:, p]), @view(v₁g[:, p]))
        end
    end
    r₂₀[:, end] .= 0   # BC row
    J = po_analytical_jacobian(coll, ns.x0, par; ρI = Complex(0,-2θ/T), 𝒯 = Complex{𝒯})
    h₂₀ = J[begin:end-1,begin:end-1] \ vec(r₂₀)
    h₂₀ = vcat(h₂₀, 0); @reset h₂₀[end] = 0
    h₂₀ₛ = get_time_slices(coll, h₂₀)
                # _plot(real(vcat(vec(h₂₀ₛ),1)),label="h20")

    #########
    # compute h11 with periodic BC
    # solution of (d/dt - A)h = B(v1, conj v1) - a₁F(u₀), with ∫(ϕ1★, h11) = 0
    r₁₁ = 0 .* v₁★ₛ # N x (m*Ntst+1), RHS in the row layout of J (last column = BC)
    @inbounds for j in 1:Ntst
        dt = (mesh[j+1] - mesh[j]) / 2
        @inbounds for p in (j-1)*m+1 : j*m
            r₁₁[:, p] .= dt .* (Bg[:, p] .- a₁ .* Fu₀g[:, p])
        end
    end
    r₁₁[:, end] .= 0   # BC row
    border_ϕ1 = ForwardDiff.gradient(x -> ∫( reshape(x, size(ϕ₁★ₛ)), ϕ₁★ₛ),
                                                zeros(𝒯, length(ϕ₁★ₛ))
                                    )
    J = po_analytical_jacobian(coll, ns.x0, par;  𝒯 = Complex{𝒯})
    J[end-N:end-1, 1:N] .= -LA.I(N)
    J[end-N:end-1, end-N:end-1] .= LA.I(N)
    # add borders
    J[end, begin:end-1] .= border_ϕ1 # integral condition
    J[:, end] .= ϕ₁★
    J[end, end] = 0
    h₁₁ = J \ vcat(vec(r₁₁), 0)
    h₁₁ₛ = get_time_slices(coll, h₁₁)
                # _plot(real(vcat(vec(h₁₁ₛ),1)),label="h11")
    @debug "[NS-Iooss]" abs(∫( ϕ₁★ₛ, h₁₁ₛ))
    if abs(∫( ϕ₁★ₛ, h₁₁ₛ)) > 1e-10
        @warn "[NS-Iooss] The integral ∫(ϕ₁★ₛ, h₁₁ₛ) should be zero. We found $(∫( ϕ₁★ₛ, h₁₁ₛ ))."
    end
    if abs(h₁₁[end]) > 1e-10
        @warn "[NS-Iooss] h₁₁[end] should be zero. We found $(h₁₁[end])."
    end
    #########
    # compute d
    # d = [<v1★, C(v1,v1,v̄1)> + 2<v1★, B(h11,v1)> + <v1★, B(h20,v̄1)>]/2
    #     - a₁/T <v1★, A(v1)> + iθ a₁/T²
    # the integrands are evaluated at the Gauss points (as in the rest of the
    # normal form computation) and integrated with the Gauss quadrature
    v₁★g = zero(v₁g)
    h₁₁g = zero(v₁g)
    h₂₀g = zero(v₁g)
    rg    = UnitRange(1, m+1); rg_l = UnitRange(1, m)
    @inbounds for _ in 1:Ntst
        v₁★g[:, rg_l] .= v₁★ₛ[:, rg] * Lg
        h₁₁g[:, rg_l] .= h₁₁ₛ[:, rg] * Lg
        h₂₀g[:, rg_l] .= h₂₀ₛ[:, rg] * Lg
        rg   = rg   .+ m
        rg_l = rg_l .+ m
    end
    Cg   = zero(v₁g) # C(u₀, v₁, v₁, v̄₁) at the Gauss points
    Bg11 = zero(v₁g) # B(u₀, h₁₁, v₁)    at the Gauss points
    Bg20 = zero(v₁g) # B(u₀, h₂₀, v̄₁)    at the Gauss points
    Ag   = zero(v₁g) # A(u₀, v₁)         at the Gauss points
    @inbounds for p in axes(Cg, 2)
        Cg[:, p]   .= C(u₀g[:, p], par, v₁g[:, p], v₁g[:, p], conj(v₁g[:, p]))
        Bg11[:, p] .= B(u₀g[:, p], par, h₁₁g[:, p], v₁g[:, p])
        Bg20[:, p] .= B(u₀g[:, p], par, h₂₀g[:, p], conj(v₁g[:, p]))
        Ag[:, p]   .= A(u₀g[:, p], par, v₁g[:, p])
    end
    d = ((1/T) * ∫_gauss(v₁★g, Cg) + 2 * ∫_gauss(v₁★g, Bg11) + ∫_gauss(v₁★g, Bg20)) / 2
    @debug "[NS-Iooss] gauss integrals" ∫_gauss(v₁★g, Cg) ∫_gauss(v₁★g, Bg11) ∫_gauss(v₁★g, Bg20) ∫_gauss(v₁★g, Ag)
    d += -a₁/T * ∫_gauss(v₁★g, Ag) + im * θ * a₁/T^2

    nf = (a = a₁, d, h₁₁ₛ, ϕ₁★ₛ, v₁★ₛ, h₂₀ₛ, _NRMDEBUG) # keep b3 for ns-codim 2
    ns_new = (@set ns.nf = nf)
    @reset ns_new.type = real(d) < 0 ? :SuperCritical : :SubCritical
    return NeimarkSackerPO(ns.x0, T, ns.p, θ, v₁, v₁★, ns_new, coll, false)
end

function neimark_sacker_normal_form(pbwrap::PeriodicOrbitFunctionalSh{ <: Shooting },
                                br::AbstractBranchResult,
                                ind_bif::Int;
                                Teigvec::Type{𝒯eigvec} = _getvectortype(br),
                                nev::Int = length(eigenvalsfrombif(br, ind_bif)),
                                verbose = false,
                                lens = getlens(br),
                                detailed::Val{detailed_type} = Val(true),
                                kwargs_nf...) where {detailed_type, 𝒯eigvec}

    # first, get the bifurcation point parameters
    sh = get_discretization(pbwrap)
    if !(sh isa Shooting)
        error("Something is wrong. Please open an issue on the website")
    end
    verbose && println("━"^53*"\n──▶ Neimark-Sacker normal form computation")

    # bifurcation point
    bifpt = br.specialpoint[ind_bif]
    pars = setparam(br, bifpt.param)
    # we put the problem back to the state it was
    restore_problem!(pbwrap, bifpt.x, pars)
    period = getperiod(sh, bifpt.x, pars)

    # get the eigenvalue
    eigRes = br.eig
    λₙₛ = eigRes[bifpt.idx].eigenvals[bifpt.ind_ev]
    ωₙₛ = imag(λₙₛ)

    ns0 = NeimarkSacker(bifpt.x, nothing, bifpt.param, ωₙₛ, pars, getlens(br), nothing, nothing, nothing, :none)

    if ~detailed_type
        return NeimarkSackerPO(bifpt.x, period, bifpt.param, ωₙₛ, nothing, nothing, ns0, pbwrap, true)
    end

    # newton parameter
    optn = get_newton_options(br)
    return neimark_sacker_normal_form(pbwrap, ns0, (1, 1), optn; verbose, nev, kwargs_nf...)
end

function neimark_sacker_normal_form(pbwrap::PeriodicOrbitFunctionalSh{ <: Shooting },
                                ns0::NeimarkSacker,
                                (ζ₋₁, ζs),
                                optn::NewtonPar;
                                nev::Int = 3,
                                verbose = false,
                                lens = getlens(pbwrap),
                                jacobian_Π = nothing,
                                kwargs_nf...)
    sh = get_discretization(pbwrap)
    pars = ns0.params
    period = getperiod(sh, ns0.x0, pars)
    # compute the Poincaré return map, the section is on the first time slice
    Π = PoincareMap(pbwrap, ns0.x0, pars, optn; jacobian = jacobian_Π)
    xₛ = _copy(get_time_slice(sh, Π.po, 1))

    _nrm = norminf(Π(xₛ, pars).u - xₛ)
    _nrm > optn.tol && @warn "[NS normal form PRM], residual = $_nrm"

    dΠ = jacobian(Π, xₛ, pars)
    if dΠ isa Matrix
        F  = LA.eigen(dΠ)
        ind = argmin(abs.(log.(complex.(F.values)) .- Complex(0, ns0.ω )))
        ev = F.vectors[:, ind]
        Fp = LA.eigen(dΠ')
        indp = argmin(abs.(log.(complex.(Fp.values)) .+ Complex(0, ns0.ω )))
        evp = Fp.vectors[:, indp]
    else
        eigsolver = EigKrylovKit(;verbose = 2, tol = convert(VI.scalartype(xₛ), 1e-6), x₀ = _copy(xₛ))
        values, evecs, = eigsolver(dΠ, nev)
        ind = argmin(abs.(log.(complex.(values)) .- Complex(0, ns0.ω )))
        ev = geteigenvector(eigsolver, evecs, ind)
        dΠ★ = dx -> d1F_adjoint(Π, xₛ, pars, dx)
        values★, evecs★, = eigsolver(dΠ★, nev)
        @debug "" values values★
        indp = argmin(abs.(log.(complex.(values★)) .+ Complex(0, ns0.ω )))
        evp = geteigenvector(eigsolver, evecs★, indp)
        @debug "[NS-nf-shooting] vp = " values[ind] values★[indp] log.(values) ns0.ω
    end

    # normalize eigenvectors
    ev ./= sqrt(VI.inner(ev, ev))
    evp ./= VI.inner(evp, ev)

    jacΠ = jacobian_Π isa MatrixFree ? (x,p)->dx->d1F(Π, x, p, dx).u : (x,p) -> jacobian(Π, x, p) #TODO hack
    probΠ = BifurcationProblem(
            (x,p) -> Π(x,p).u,
            xₛ, pars, lens ;
            J = jacΠ,
            d2F = (x,p,h1,h2) -> d2F(Π,x,p,h1,h2).u,
            d3F = (x,p,h1,h2,h3) -> d3F(Π,x,p,h1,h2,h3).u,
            R01 = FiniteDifferences(),
            )

    ns1 = NeimarkSacker(xₛ, nothing, ns0.p, ns0.ω, pars, lens, ev, evp, nothing, :none)
    # normal form computation
    ns = neimark_sacker_normal_form(probΠ, ns1, optn.linsolver; verbose)
    return NeimarkSackerPO(ns0.x0, period, ns0.p, ns0.ω, real(ζs), nothing, ns, sh, true)
end
#━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
"""
$(TYPEDSIGNATURES)

Compute the initial guess for the branch of periodic orbits bifurcating from a
period-doubling bifurcation point discretized with the `Trapeze` method.

The mesh size and the period are doubled. The orbit guess is built from the
periodic orbit `nf.po` perturbed by `±ampfactor * nf.ζ` on the two halves of the
doubled period.

# Arguments
- `nf::PeriodDoublingPO{<:Trapeze}`: period-doubling bifurcation point.
- `δp`: increment of the parent parameter. The new parameter value is `nf.nf.p + δp`.
- `ampfactor`: multiplier applied to the critical eigenvector `nf.ζ`.

# Keyword arguments
- `override = false`: accepted for interface consistency, currently unused by this method.

# Returned values
A [`PeriodicOrbitPredictor`](@ref) with fields:
- `orbitguess`: guess for the periodic orbit on the bifurcated branch.
- `pnew`: new parameter value `nf.nf.p + δp`.
- `prob`: periodic orbit problem on the doubled mesh.
- `ampfactor`: amplitude multiplier used to build the guess.
- `po`: periodic orbit used as reference, doubled over the new period.
- `ζc`: critical eigenvector reshaped on the original mesh.
"""
function predictor(nf::PeriodDoublingPO{ <: Trapeze},
                    δp,
                    ampfactor;
                    override = false)
    pb = nf.prob
    M, N = size(pb)
    # we update the problem by doubling M
    if pb.mesh isa TimeMesh{Int64}
        # we double the mesh size
        pbnew = @set pb.mesh.ds = 2M
    else
        old_mesh = get_times(pb)
        new_mesh = vcat(old_mesh[begin:end-1] ./2, old_mesh ./2 .+ 1/2)
        pbnew = @set pb.mesh.ds = new_mesh
    end
    @reset pbnew.M = 2M

    orbitguess0c = get_time_slices(pb, nf.po)
    ζc = reshape(nf.ζ, N, M)
    orbitguess_c = @. orbitguess0c + ampfactor * ζc
    orbitguess_c = hcat(orbitguess_c[:, begin:end-1], orbitguess0c .- ampfactor .*  ζc, orbitguess_c[:, 1])
    # orbitguess_c = hcat(orbitguess_c, orbitguess0c .- ampfactor .*  ζc)
    # we append twice the period
    orbitguess = vcat(vec(orbitguess_c), 2nf.T)
    # we update the phase condition
    @reset pbnew.xπ = orbitguess[begin:end-1]
    @reset pbnew.ϕ = circshift(orbitguess[begin:end-1], length(orbitguess))
    # we need to duplicate the po as well in case deflation is used
    po0 = get_time_slices(pb, nf.po)
    po = vcat(vec(hcat(po0, po0)), nf.T) 
    return PeriodicOrbitPredictor(orbitguess, nf.nf.p + δp, pbnew, ampfactor, po, (; ζc))
end

"""
$(TYPEDSIGNATURES)

Compute the initial guess for the branch of periodic orbits bifurcating from a
simple branch point of periodic orbits discretized with the `Trapeze` method.

The periodic orbit `nf.po` is perturbed along the critical eigenvector `nf.ζ`
and the phase condition of the periodic orbit problem is updated accordingly.

# Arguments
- `nf::BranchPointPO{<:Trapeze}`: simple branch point of periodic orbits.
- `δp`: increment of the parent parameter. The new parameter value is `nf.nf.p + δp`.
- `ampfactor`: multiplier applied to the critical eigenvector `nf.ζ`.

# Keyword arguments
- `override = false`: accepted for interface consistency, currently unused by this method.

# Returned values
A [`PeriodicOrbitPredictor`](@ref) with fields:
- `orbitguess`: guess for the periodic orbit on the bifurcated branch.
- `pnew`: new parameter value `nf.nf.p + δp`.
- `prob`: periodic orbit problem with the updated phase condition.
- `ampfactor`: amplitude multiplier used to build the guess.
- `po`: periodic orbit used as reference.
- `ζc`: critical eigenvector reshaped on the mesh.
"""
function predictor(nf::BranchPointPO{ <: Trapeze},
                    δp,
                    ampfactor;
                    override = false)
    prob = nf.prob
    M, N = size(prob)
    orbitguess = copy(nf.po)
    orbitguess[begin:end-1] .+= ampfactor .* nf.ζ
    # we update the phase condition
    pbnew = deepcopy(prob)
    pars = set(getparams(prob), getlens(prob), nf.nf.p)
    updatesection!(pbnew, nf.po, pars)
    return PeriodicOrbitPredictor(orbitguess, nf.nf.p + δp, pbnew, ampfactor, nf.po, (; ζc = reshape(nf.ζ, N, M)))
end

function predictor(nf::NeimarkSackerPO,
                    δp,
                    ampfactor;
                    override = false)
    orbitguess = copy(nf.po)
    return PeriodicOrbitPredictor(orbitguess, nf.nf.p + δp, nf.prob, ampfactor, nf.po, nothing)
end
#━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
"""
$(TYPEDSIGNATURES)

Compute the initial guess for the branch of periodic orbits bifurcating from a
period-doubling bifurcation point discretized with the `Collocation` method.

The number of time slices and the period are doubled. Unless `override = true`,
the normal form is used to correct the parameter increment `δp` and the
amplitude `ampfactor` so that the guess lies on the bifurcated branch.

# Arguments
- `nf::PeriodDoublingPO{<:Collocation}`: period-doubling bifurcation point.
- `δp`: requested increment of the parent parameter. It may be corrected by the normal form.
- `ampfactor`: requested multiplier applied to the critical eigenvector `nf.ζ`. It may be corrected by the normal form.

# Keyword arguments
- `override = false`: when `false`, use the normal form to correct `δp` and `ampfactor`. When `true`, use the supplied values directly.

# Returned values
A [`PeriodicOrbitPredictor`](@ref) with fields:
- `orbitguess`: guess for the periodic orbit on the bifurcated branch.
- `pnew`: new parameter value `nf.nf.p + δp`.
- `prob`: periodic orbit problem on the doubled mesh.
- `ampfactor`: amplitude multiplier used to build the guess.
- `δp`: parameter increment used to build the guess (possibly corrected).
- `po`: periodic orbit used as reference, doubled over the new period.
"""
function predictor(nf::PeriodDoublingPO{ <: Collocation }, 
                    δp, 
                    ampfactor; 
                    override = false)
    pbnew = deepcopy(nf.prob)
    N, m, Ntst = size(nf.prob)
    orbitguess0 = saved_solution(nf.po)[begin:end-1]

    # we update the problem by doubling Ntst
    # we need to save the mesh for adaptation
    old_mesh = getmesh(pbnew)
    new_mesh = vcat(old_mesh[begin:end-1] / 2, old_mesh ./2 .+ 1/2)
    pbnew = set_collocation_size(pbnew, 2Ntst, m)
    update_mesh!(pbnew, new_mesh)

    if ~override # we use the predictor from the normal form
        if nf.prm == true && ~isnothing(nf.nf.nf)
            # normal form based on Poincaré return map
            pred = predictor(nf.nf, δp)
            ampfactor *= pred.x1
            δp = pred.δp
        elseif nf.prm == false && ~isnothing(get(nf.nf.nf, :c₁₁, nothing))
            # Iooss normal form
            (;c₁₁, b3) = nf.nf.nf
            c₃ = b3
            ∂p = c₁₁ * δp
            if c₃ * ∂p > 0
                ∂p *= -1
                δp *= -1
            end
            ξ = √(abs(∂p / c₃))
            ampfactor *= ξ
        end
    end

    orbitguess_c = @. orbitguess0 + ampfactor * nf.ζ
    orbitguess = vcat(orbitguess_c[begin:end-N], orbitguess0 .- ampfactor .* nf.ζ)

    pbnew.xπ .= orbitguess
    ϕ = circshift(orbitguess, length(orbitguess))
    updatesection!(pbnew, ϕ, nothing)

    # we append the doubled period
    orbitguess = vcat(orbitguess, 2nf.T)
    # we double po in case of use of deflated newton
    po = vcat(orbitguess0[begin:end-N], orbitguess0, nf.T)
    return PeriodicOrbitPredictor(orbitguess, nf.nf.p + δp, pbnew, ampfactor, po, (; δp))
end

"""
$(TYPEDSIGNATURES)

Compute the initial guess for the branch of periodic orbits bifurcating from a
simple branch point of periodic orbits discretized with the `Collocation`
method.

The number of time slices is doubled and the periodic orbit `nf.po` is perturbed
along the second component `nf.ζ[2]` of the critical eigenvector. Unless
`override = true`, the normal form based on the Poincaré return map is used to
correct the parameter increment `δp` and the amplitude `ampfactor`.

# Arguments
- `nf::BranchPointPO{<:Collocation}`: simple branch point of periodic orbits.
- `δp`: requested increment of the parent parameter. It may be corrected by the normal form.
- `ampfactor`: requested multiplier applied to the critical eigenvector. It may be corrected by the normal form.

# Keyword arguments
- `override = false`: when `false`, use the normal form to correct `δp` and `ampfactor`. When `true`, use the supplied values directly.

# Returned values
A [`PeriodicOrbitPredictor`](@ref) with fields:
- `orbitguess`: guess for the periodic orbit on the bifurcated branch.
- `pnew`: new parameter value `nf.nf.p + δp`.
- `prob`: periodic orbit problem `nf.prob`.
- `ampfactor`: amplitude multiplier used to build the guess.
- `po`: periodic orbit used as reference.

# Note
Only the normal form based on the Poincaré return map (`nf.prm == true`) is
implemented. Using `nf.prm == false` with `override = false` raises an error.
"""
function predictor(nf::BranchPointPO{ <: Collocation},
                    δp,
                    ampfactor;
                    override = false)
    pbnew = deepcopy(nf.prob)
    N, m, Ntst = size(nf.prob)

    # we update the problem by doubling Ntst
    # we need to save the mesh for adaptation
    old_mesh = getmesh(pbnew)
    new_mesh = vcat(old_mesh[begin:end-1]/2, old_mesh ./2 .+ 1/2)
    pbnew = set_collocation_size(pbnew, 2Ntst, m)
    update_mesh!(pbnew, new_mesh)

    if ~override # we use predictor from normal form
        if nf.prm == true && ~isnothing(nf.nf.nf)
            # normal form based on Poincaré return map
            pred = predictor(nf.nf, δp)
            if ~(pred isa EmptyPredictor)
                ampfactor *= pred.amp
                δp = pred.extras.δp
            end
        end
        # For the Iooss normal form (nf.prm == false), the coefficients
        # a01, a11, a20, c3 can be used for a refined predictor. We keep
        # the requested δp and ampfactor for now.
    end

    orbitguess = copy(nf.po)
    orbitguess[begin:end-1] .+= ampfactor .* nf.ζ[2]
    return PeriodicOrbitPredictor(orbitguess, nf.nf.p + δp, nf.prob, ampfactor, nf.po, nothing)
end

function _predictor_po_iooss(nf, amp, pnew)
    orbitguess = copy(nf.po)
    orbitguess[begin:end-1] .+= amp .* nf.ζ[2]
    # first-order correction of the period from the Iooss normal form
    if nf.nf isa BranchPoint && nf.nf.nf isa NamedTuple &&
       haskey(nf.nf.nf, :α) && haskey(nf.nf.nf, :a01)
        n = nf.nf.nf
        μ = pnew - nf.nf.p
        Tnew = nf.T * (1 - real(n.α) * amp -
                       (real(n.a11) * amp + real(n.a01)) * μ -
                       real(n.a20) * amp^2)
        orbitguess[end] = Tnew
    end
    return PeriodicOrbitPredictor(orbitguess, pnew, nf.prob, amp, nf.po, nothing)
end

function predictor(bp::PitchforkPO{ <: Collocation},
                    δp,
                    ampfactor;
                    override = false)
    bp.nf isa BranchPoint || return EmptyPredictor()
    if override
        amp = ampfactor
        pnew = bp.nf.p + δp
    else
        nf = bp.nf.nf
        (; c11, c3) = nf
        dsfactor = real(c11) * real(c3) < 0 ? one(ampfactor) : -one(ampfactor)
        amp = ampfactor * sqrt(-abs(δp) * dsfactor * real(c11) / real(c3))
        ∂p = c11 * δp
        if c3 * ∂p > 0
            ∂p *= -1
            δp *= -1
        end
        pnew = bp.nf.p + δp
    end
    return _predictor_po_iooss(bp, amp, pnew)
end

function predictor(nf::TranscriticalPO{ <: Collocation},
                    δp,
                    ampfactor;
                    override = false)
    nf.nf isa BranchPoint || return EmptyPredictor()
    n = nf.nf.nf
    if override
        amp = ampfactor
    else
        amp = -δp * real(n.c11) / real(n.c2) * ampfactor
        abs(amp) < eps(real(zero(eltype(nf.po)))) && (amp = ampfactor * abs(δp))
    end
    return _predictor_po_iooss(nf, amp, nf.nf.p + δp)
end

predictor(::FoldPO{ <: Collocation}, δp, ampfactor; override = false) = EmptyPredictor()
#━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
"""
$(TYPEDSIGNATURES)

Compute the initial guess for the branch of periodic orbits bifurcating from a
period-doubling bifurcation point discretized with the `Shooting` method.

The number of time steps and the period are doubled. The orbit guess is built by
perturbing the periodic orbit `nf.po` by `±ampfactor * nf.ζ` on the two halves of
the doubled period. Unless `override = true`, the normal form is used to correct
`δp` and `ampfactor`.

# Arguments
- `nf::PeriodDoublingPO{<:Shooting}`: period-doubling bifurcation point.
- `δp`: requested increment of the parent parameter. It may be corrected by the normal form.
- `ampfactor`: requested multiplier applied to the critical eigenvector `nf.ζ`. It may be corrected by the normal form.

# Keyword arguments
- `override = false`: when `false`, use the normal form to correct `δp` and `ampfactor`. When `true`, use the supplied values directly.

# Returned values
A [`PeriodicOrbitPredictor`](@ref) with fields:
- `orbitguess`: guess for the periodic orbit on the bifurcated branch.
- `pnew`: new parameter value `nf.nf.p + δp`.
- `prob`: periodic orbit problem on the doubled time interval.
- `ampfactor`: amplitude multiplier used to build the guess.
- `δp`: parameter increment used to build the guess (possibly corrected).
- `po`: periodic orbit used as reference, doubled over the new period.
"""
function predictor(nf::PeriodDoublingPO{ <: Shooting },
                    δp,
                    ampfactor;
                    override = false)

    if ~isnothing(nf.nf.nf) && ~override
        pred = predictor(nf.nf, δp)
        ampfactor = pred.x1 * ampfactor
        δp = pred.δp
    end

    pbnew = deepcopy(nf.prob)
    pnew = nf.nf.p + δp
    ζs = VI.scale(nf.ζ, ampfactor)

    if nf.po isa AbstractVector
        orbitguess = _copy(nf.po)[begin:end-1] .+ ζs
        orbitguess = vcat(orbitguess, _copy(nf.po)[begin:end-1] .- ζs, 2nf.po[end])
    else # it is a BorderedArray
        orbitguess1 = VI.add(_copy(nf.po.u), ζs)
        orbitguess2 = VI.add(_copy(nf.po.u), ζs, -1, 1)
        orbitguess = BorderedArray(vcat(orbitguess1, orbitguess2), 2nf.po.p)
    end

    @reset pbnew.M = 2nf.prob.M
    @reset pbnew.ds = _duplicate(pbnew.ds) ./ 2
    updatesection!(pbnew, orbitguess, setparam(pbnew, pnew))

    if nf.po isa AbstractVector
        po0 = _copy(nf.po)[begin:end-1]
        po = vcat(po0, po0, 2nf.po[end])
    else # it is a BorderedArray
        po = BorderedArray(vcat(_copy(nf.po.u),_copy(nf.po.u)), 2nf.po.p)
    end
    return PeriodicOrbitPredictor(orbitguess, pnew, pbnew, ampfactor, po, (; δp))
end

"""
$(TYPEDSIGNATURES)

Compute the initial guess for the branch of periodic orbits bifurcating from a
simple branch point of periodic orbits discretized with the `Shooting` method.

The periodic orbit `nf.po` is perturbed along the critical eigenvector `nf.ζ`.
Unless `override = true`, the normal form is used to correct `δp` and
`ampfactor`.

# Arguments
- `nf::BranchPointPO{<:Shooting}`: simple branch point of periodic orbits.
- `δp`: requested increment of the parent parameter. It may be corrected by the normal form.
- `ampfactor`: requested multiplier applied to the critical eigenvector `nf.ζ`. It may be corrected by the normal form.

# Keyword arguments
- `override = false`: when `false`, use the normal form to correct `δp` and `ampfactor`. When `true`, use the supplied values directly.

# Returned values
A [`PeriodicOrbitPredictor`](@ref) with fields:
- `orbitguess`: guess for the periodic orbit on the bifurcated branch.
- `pnew`: new parameter value `nf.nf.p + δp`.
- `prob`: periodic orbit problem `nf.prob`.
- `ampfactor`: amplitude multiplier used to build the guess.
- `po`: periodic orbit used as reference.
"""
function predictor(nf::BranchPointPO{ <: Shooting },
                    δp,
                    ampfactor;
                    override = false)
    if ~isnothing(nf.nf.nf) && ~override
        pred = predictor(nf.nf, δp)
        if pred isa EmptyPredictor # fold case
            return EmptyPredictor()
        end
        ampfactor = pred.amp * ampfactor
        δp = pred.extras.δp
    end

    ζs = nf.ζ .* ampfactor
    orbitguess = copy(nf.po)
    orbitguess[eachindex(ζs)] .+= ζs
    return PeriodicOrbitPredictor(orbitguess, nf.nf.p + δp, nf.prob, ampfactor, nf.po, nothing)
end
#━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
"""
$(TYPEDSIGNATURES)

Compute the initial guess for the branch of periodic orbits bifurcating from a
period-doubling bifurcation point discretized with the `PoincareShooting` method.

The section and the number of time steps are duplicated. The periodic orbit
guess is built over two periods from `nf.po` perturbed by `ampfactor * nf.ζ`. No
normal-form correction is applied by this method.

# Arguments
- `nf::PeriodDoublingPO{<:PoincareShooting}`: period-doubling bifurcation point.
- `δp`: increment of the parent parameter. The new parameter value is `nf.nf.p + δp`.
- `ampfactor`: multiplier applied to the critical eigenvector `nf.ζ`.

# Keyword arguments
- `override = false`: accepted for interface consistency, currently unused by this method.

# Returned values
A [`PeriodicOrbitPredictor`](@ref) with fields:
- `orbitguess`: guess for the periodic orbit on the bifurcated branch, over two periods.
- `pnew`: new parameter value `nf.nf.p + δp`.
- `prob`: periodic orbit problem with the duplicated section.
- `ampfactor`: amplitude multiplier used to build the guess.
- `po`: periodic orbit used as reference, duplicated over two periods.
"""
function predictor(nf::PeriodDoublingPO{ <: PoincareShooting }, 
                    δp, 
                    ampfactor;
                    override = false)
    pbnew = deepcopy(nf.prob)
    ζs = nf.ζ

    @reset pbnew.section = _duplicate(pbnew.section)
    @reset pbnew.M = pbnew.section.M
    orbitguess = copy(nf.po) .+ ampfactor .* ζs
    orbitguess = vcat(orbitguess, orbitguess .- ampfactor .* ζs)
    po = vcat(nf.po, nf.po)
    return PeriodicOrbitPredictor(orbitguess, nf.nf.p + δp, pbnew, ampfactor, po, nothing)
end

"""
$(TYPEDSIGNATURES)

Compute the initial guess for the branch of periodic orbits bifurcating from a
simple branch point of periodic orbits discretized with the `PoincareShooting`
method.

The periodic orbit `nf.po` is perturbed along the critical eigenvector `nf.ζ`. No
normal-form correction is applied by this method.

# Arguments
- `nf::BranchPointPO{<:PoincareShooting}`: simple branch point of periodic orbits.
- `δp`: increment of the parent parameter. The new parameter value is `nf.nf.p + δp`.
- `ampfactor`: multiplier applied to the critical eigenvector `nf.ζ`.

# Keyword arguments
- `override = false`: accepted for interface consistency, currently unused by this method.

# Returned values
A [`PeriodicOrbitPredictor`](@ref) with fields:
- `orbitguess`: guess for the periodic orbit on the bifurcated branch.
- `pnew`: new parameter value `nf.nf.p + δp`.
- `prob`: periodic orbit problem `nf.prob`.
- `ampfactor`: amplitude multiplier used to build the guess.
- `po`: periodic orbit used as reference.
"""
function predictor(nf::BranchPointPO{ <: PoincareShooting},
                    δp,
                    ampfactor;
                    override = false)
    ζs = nf.ζ
    orbitguess = nf.po .+ ampfactor .* ζs
    return PeriodicOrbitPredictor(orbitguess, nf.nf.p + δp, nf.prob, ampfactor, nf.po, nothing)
end
