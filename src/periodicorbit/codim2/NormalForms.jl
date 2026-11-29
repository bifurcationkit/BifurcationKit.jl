"""
$(TYPEDSIGNATURES)

Compute the normal form of a codimension 2 bifurcation of periodic orbits.

# Optional arguments
- `detailed::Val{Bool} = Val(true)` whether to compute the normal form coefficients.
  With `Val(false)`, the computation of the coefficients is skipped. For the fold-NS,
  PD-NS and NS-NS bifurcations, the frequencies of the Neimark-Sacker pairs are still
  stored in the normal form.
- `prm::Val{Bool} = Val(false)` whether to use the Poincaré return map when the
  implementation supports it.
"""
function get_normal_form(prob::AbstractBifurcationProblem,
                        br::AbstractResult{ <: AbstractTwoParamPeriodicOrbitCont}, id_bif::Int ;
                        nev = 1,
                        verbose = false,
                        ζs = nothing,
                        lens = getlens(br),
                        Teigvec = _getvectortype(br),
                        scaleζ = norm,
                        autodiff = false,
                        δ = getdelta(prob),
                        bls = MatrixBLS(),
                        bls_adjoint = bls,
                        ls = DefaultLS(),
                        prm = Val(false),
                        detailed::Val{detailed_type} = Val(true),
                        k...
                    ) where {detailed_type}
    bifpt = br.specialpoint[id_bif]
    if (bifpt.type in (:endpoint,)) || ~(bifpt.type in (:cusp, :R1, :R2, :R3, :R4, :gpd, :ch, :foldNS, :foldpd, :pdNS, :nsns))
        error("Normal form for $(bifpt.type) not implemented")
    end

    # parameters for normal form
    kwargs_nf = (;nev, verbose, lens, Teigvec, scaleζ, detailed)

    if bifpt.type == :R1
        return R1_normal_form(prob, br, id_bif; kwargs_nf..., autodiff, prm)
    elseif bifpt.type == :R2
        return R2_normal_form(prob, br, id_bif; kwargs_nf..., autodiff, bls, bls_adjoint, ls, prm)
    elseif bifpt.type == :R3
        return R3_normal_form(prob, br, id_bif; kwargs_nf..., autodiff, ls, prm)
    elseif bifpt.type == :R4
        return R4_normal_form(prob, br, id_bif; kwargs_nf..., autodiff, ls, prm)
    elseif bifpt.type == :gpd
        return GPD_normal_form(prob, br, id_bif; kwargs_nf..., autodiff, ls, prm)
    elseif bifpt.type == :cusp
        return CuspPO_normal_form(prob, br, id_bif; kwargs_nf..., autodiff)
    elseif bifpt.type == :ch
        return ChencinerPO_normal_form(prob, br, id_bif; kwargs_nf..., autodiff)
    elseif bifpt.type == :foldNS
        return FoldNS_normal_form(prob, br, id_bif; kwargs_nf..., autodiff)
    elseif bifpt.type == :foldpd
        return FoldPD_normal_form(prob, br, id_bif; kwargs_nf..., autodiff, prm)
    elseif bifpt.type == :pdNS
        return PDNS_normal_form(prob, br, id_bif; kwargs_nf..., autodiff, ls, prm)
    elseif bifpt.type == :nsns
        return NSNS_normal_form(prob, br, id_bif; kwargs_nf..., autodiff)
    end
    error("Normal form for $(bifpt.type) not yet implemented.")
end

for (op, nfop) in ((:CuspPO, :CuspPO), (:R1PO, :R1), (:R2PO, :R2), (:R3PO, :R3), (:R4PO, :R4), (:GPDPO, :GPD), (:FoldNSPO, :FoldNS), (:FoldPDPO, :FoldPD), (:PDNSPO, :PDNS), (:NSNSPO, :NSNS), (:ChencinerPO, :ChencinerPO))
    @eval begin
        function $(Symbol(nfop, :_normal_form))(𝐏𝐛::AbstractMABifurcationProblem, 
                                br, ind_bif;
                                kwargs_nf...)
            𝐌𝐚 = get_formulation(𝐏𝐛)
            powrap = get_wrap_po(𝐌𝐚)
            (; x0, parbif, saved) = get_bif_point_codim2(br, ind_bif)
            restore_problem!(powrap, saved, parbif)
            period = getperiod(powrap, x0, parbif)
            $op(x0, period, parbif, get_lenses(br), nothing, nothing, nothing, powrap, false)
        end
    end
end
#━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
"""
$(TYPEDSIGNATURES)

[Internal] Jacobian of the Poincaré return map of a collocation periodic orbit.
"""
function _codim2_po_jacobian_prm(powrap::PeriodicOrbitFunctionalColl, br, x0, parbif;
                                 δ = getdelta(powrap), verbose = false)
    optn = get_newton_options(br)
    return _make_prm_problem_from_coll(powrap, x0, parbif, getlens(br), optn; δ, verbose)
end

"""
$(TYPEDSIGNATURES)

[Internal] Jacobian of the Poincaré return map of a shooting periodic orbit.
"""
function _codim2_po_jacobian_prm(powrap::PeriodicOrbitFunctionalSh, br, x0, parbif; kwargs...)
    optn = get_newton_options(br)
    sh = get_discretization(powrap)
    Π = PoincareMap(powrap, x0, parbif, optn)
    xₛ = get_time_slices(sh, Π.po)[:, 1]
    _nrm = norminf(Π(xₛ, parbif).u - xₛ)
    _nrm > optn.tol && @warn "[codim2 PO normal form PRM] residual = $_nrm"
    dΠ = jacobian(Π, xₛ, parbif)
    return (; dΠ, xₛ, Π)
end

function _ns_freq_from_eigen(dΠ)
    λs = Complex.(LA.eigvals(dΠ))
    inds = findall(λ -> abs(imag(λ)) > 1e-6, λs)
    isempty(inds) && error("Could not find a complex eigenpair for the Neimark-Sacker normal form.\nEigenvalues: $(λs)")
    i = inds[argmin(abs.(abs.(λs[inds]) .- 1))]
    return abs(angle(λs[i]))
end

"""
$(TYPEDSIGNATURES)

[Internal] Frequency of the Neimark-Sacker pair already tracked by the continuation,
stored in the special point when it lies on a curve of NS points.
"""
_get_stored_ns_frequency(::Any) = nothing
_get_stored_ns_frequency(sol::MASolutionFreq) = abs(get_frequency(sol))

"""
$(TYPEDSIGNATURES)

[Internal] Frequency of the eigenvalue responsible for the detection of the special
point. The branch stores Floquet exponents, hence the frequency is `abs(imag(λ))`.
"""
function _get_event_ns_frequency(br, bifpt)
    (isnothing(br.eig) || bifpt.ind_ev < 1 || bifpt.idx < 1 || bifpt.idx > length(br.eig)) && return nothing
    λ = br.eig[bifpt.idx].eigenvals[bifpt.ind_ev]
    θ = abs(imag(λ))
    return θ > 1e-8 ? θ : nothing
end
#━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
function R2_normal_form(𝐏𝐛::AbstractMABifurcationProblem{ <: AbstractMinimallyAugmentedFormulation{ <: PeriodicOrbitFunctionalColl}},
                        br, ind_bif;
                        nev = 1,
                        verbose = false,
                        lens = getlens(br),
                        Teigvec = _getvectortype(br),
                        prm::Val{prmtype} = Val(false),
                        detailed::Val{detailed_type} = Val(true),
                        kwargs_nf...) where {prmtype, detailed_type}
    𝐌𝐚 = get_formulation(𝐏𝐛)
    powrap = get_wrap_po(𝐌𝐚)
    (; x0, parbif, saved) = get_bif_point_codim2(br, ind_bif)
    restore_problem!(powrap, saved, parbif)
    coll = get_discretization(powrap)
    period = getperiod(coll, x0, parbif)
    if ~detailed_type
        return R2PO(x0, period, parbif, get_lenses(br), nothing, nothing, nothing, powrap, false)
    end
    if prmtype == true
        return _R2_normal_form_prm_coll(powrap, br, ind_bif; nev, verbose, lens, Teigvec)
    end
    nf = _R2_normal_form_collocation_iooss(powrap, x0, parbif; verbose)
    return R2PO(x0, period, parbif, get_lenses(br), nf.v1, nf.v1★, nf, powrap, false)
end
function _R1_normal_form_prm_coll(powrap, br, ind_bif;
                                  nev = 1,
                                  verbose = false,
                                  lens = getlens(br),
                                  Teigvec = _getvectortype(br),
                                  δ = getdelta(powrap),
                                  kwargs_nf...)
    (; x0, parbif, saved) = get_bif_point_codim2(br, ind_bif)
    restore_problem!(powrap, saved, parbif)

    optn = get_newton_options(br)

    (; Π, xₛ, dΠ, d2Π, JΠ, probΠ, period) = _make_prm_problem_from_coll(powrap, x0, parbif, lens, optn; δ, verbose)

    r1, data = _r1_jordan_and_nf(probΠ, xₛ, parbif, dΠ; verbose)

    ζ0, ζ1 = r1.ζ
    ζ★0, ζ★1 = r1.ζ★
    lens1, lens2 = get_lenses(br)
    (; r01₁, r01₂, R11₁, R11₂) = _prm_unfolding_data(Π, xₛ, parbif, lens1, lens2)
    (; a, b, B00, B01) = data
    (; α, β) = _r1_unfolding_coefficients(dΠ, ζ0, ζ1, ζ★0, ζ★1, r01₁, r01₂, R11₁, R11₂, probΠ, xₛ, parbif, a, b, B00, B01)

    return R1PO(x0, period, parbif, get_lenses(br), r1.ζ, r1.ζ★, (; r1.nf..., β, α), powrap, true)
end

function _R2_normal_form_prm_coll(powrap, br, ind_bif;
                                  nev = 1,
                                  verbose = false,
                                  lens = getlens(br),
                                  Teigvec = _getvectortype(br),
                                  δ = getdelta(powrap),
                                  ls = DefaultLS(),
                                  bls = MatrixBLS(),
                                  bls_adjoint = bls,
                                  kwargs_nf...)
    (; x0, parbif, saved) = get_bif_point_codim2(br, ind_bif)
    restore_problem!(powrap, saved, parbif)

    optn = get_newton_options(br)

    (; Π, xₛ, dΠ, d2Π, JΠ, probΠ, period) = _make_prm_problem_from_coll(powrap, x0, parbif, lens, optn; δ, verbose)

    r2 = R2_normal_form(probΠ, xₛ, parbif, dΠ, ls; verbose, bls, bls_adjoint)

    ζ0, ζ1 = r2.ζ
    ζ★0, ζ★1 = r2.ζ★
    lens1, lens2 = get_lenses(br)
    (; r01₁, r01₂, R11₁, R11₂) = _prm_unfolding_data(Π, xₛ, parbif, lens1, lens2)
    R2(dx1, dx2) = d2Π(xₛ, parbif, dx1, dx2)
    Ψ₁ = _solve_shifted_ls_for_prm(dΠ, r01₁, ls)
    Ψ₂ = _solve_shifted_ls_for_prm(dΠ, r01₂, ls)
    μ11 = LA.dot(ζ★0, R11₁(ζ0) .+ R2(ζ0, Ψ₁))
    μ12 = LA.dot(ζ★0, R11₂(ζ0) .+ R2(ζ0, Ψ₂))
    μ21 = LA.dot(ζ★0, R11₁(ζ1) .+ R2(ζ1, Ψ₁))
    μ22 = LA.dot(ζ★0, R11₂(ζ1) .+ R2(ζ1, Ψ₂))

    return R2PO(x0, period, parbif, get_lenses(br), r2.ζ, r2.ζ★, (; r2.nf..., μ1 = (μ11, μ12), μ2 = (μ21, μ22)), powrap, true)
end

function _R3_normal_form_prm_coll(powrap, br, ind_bif;
                                  nev = 1,
                                  verbose = false,
                                  lens = getlens(br),
                                  Teigvec = _getvectortype(br),
                                  δ = getdelta(powrap),
                                  ls = DefaultLS(),
                                  kwargs_nf...)
    (; x0, parbif, saved) = get_bif_point_codim2(br, ind_bif)
    restore_problem!(powrap, saved, parbif)

    optn = get_newton_options(br)

    (; Π, xₛ, dΠ, d2Π, JΠ, probΠ, period) = _make_prm_problem_from_coll(powrap, x0, parbif, lens, optn; δ, verbose)

    F = LA.eigen(dΠ)
    ind = argmin(abs.(F.values .- cis(2π / 3)))
    ζ = F.vectors[:, ind]
    ζ ./= LA.norm(ζ)
    Fp = LA.eigen(dΠ')
    indp = argmin(abs.(Fp.values .- cis(-2π / 3)))
    ζ★ = Fp.vectors[:, indp]
    ζ★ ./= LA.dot(ζ, ζ★)
    r3 = R3_normal_form(probΠ, xₛ, parbif, dΠ, ζ, ζ★, ls; verbose)

    lens1, lens2 = get_lenses(br)
    (; r01₁, r01₂, R11₁, R11₂) = _prm_unfolding_data(Π, xₛ, parbif, lens1, lens2)
    R2(dx1, dx2) = d2Π(xₛ, parbif, dx1, dx2)
    Ψ₁ = _solve_shifted_ls_for_prm(dΠ, r01₁, ls)
    Ψ₂ = _solve_shifted_ls_for_prm(dΠ, r01₂, ls)
    ev = LA.dot(r3.ζ★, apply(dΠ, r3.ζ))
    dλ₁ = LA.dot(r3.ζ★, R11₁(r3.ζ) .+ R2(r3.ζ, Ψ₁))
    dλ₂ = LA.dot(r3.ζ★, R11₂(r3.ζ) .+ R2(r3.ζ, Ψ₂))

    return R3PO(x0, period, parbif, get_lenses(br), r3.ζ, r3.ζ★, (; r3.nf...,
                 θ = (imag(conj(ev) * dλ₁), imag(conj(ev) * dλ₂)),
                 r = (real(conj(ev) * dλ₁), real(conj(ev) * dλ₂))), powrap, true)
end

function _R4_normal_form_prm_coll(powrap, br, ind_bif;
                                  nev = 1,
                                  verbose = false,
                                  lens = getlens(br),
                                  Teigvec = _getvectortype(br),
                                  δ = getdelta(powrap),
                                  ls = DefaultLS(),
                                  kwargs_nf...)
    (; x0, parbif, saved) = get_bif_point_codim2(br, ind_bif)
    restore_problem!(powrap, saved, parbif)

    optn = get_newton_options(br)

    (; Π, xₛ, dΠ, d2Π, JΠ, probΠ, period) = _make_prm_problem_from_coll(powrap, x0, parbif, lens, optn; δ, verbose)

    F = LA.eigen(dΠ)
    ind = argmin(abs.(F.values .- im))
    ζ = F.vectors[:, ind]
    ζ ./= LA.norm(ζ)
    Fp = LA.eigen(dΠ')
    indp = argmin(abs.(Fp.values .- (-im)))
    ζ★ = Fp.vectors[:, indp]
    ζ★ ./= LA.dot(ζ, ζ★)
    r4 = R4_normal_form(probΠ, xₛ, parbif, dΠ, ζ, ζ★, ls; verbose)

    lens1, lens2 = get_lenses(br)
    (; r01₁, r01₂, R11₁, R11₂) = _prm_unfolding_data(Π, xₛ, parbif, lens1, lens2)
    R2(dx1, dx2) = d2Π(xₛ, parbif, dx1, dx2)
    Ψ₁ = _solve_shifted_ls_for_prm(dΠ, r01₁, ls)
    Ψ₂ = _solve_shifted_ls_for_prm(dΠ, r01₂, ls)
    ev = LA.dot(r4.ζ★, apply(dΠ, r4.ζ))
    dλ₁ = LA.dot(r4.ζ★, R11₁(r4.ζ) .+ R2(r4.ζ, Ψ₁))
    dλ₂ = LA.dot(r4.ζ★, R11₂(r4.ζ) .+ R2(r4.ζ, Ψ₂))

    return R4PO(x0, period, parbif, get_lenses(br), r4.ζ, r4.ζ★, (; r4.nf...,
                 θ = (imag(conj(ev) * dλ₁), imag(conj(ev) * dλ₂)),
                 r = (real(conj(ev) * dλ₁), real(conj(ev) * dλ₂))), powrap, true)
end

function _GPD_normal_form_prm_coll(powrap, br, ind_bif;
                                   nev = 1,
                                   verbose = false,
                                   lens = getlens(br),
                                   Teigvec = _getvectortype(br),
                                   δ = getdelta(powrap),
                                   ls = DefaultLS(),
                                   kwargs_nf...)
    (; x0, parbif, saved) = get_bif_point_codim2(br, ind_bif)
    restore_problem!(powrap, saved, parbif)

    optn = get_newton_options(br)

    (; Π, xₛ, dΠ, d2Π, JΠ, probΠ, period) = _make_prm_problem_from_coll(powrap, x0, parbif, lens, optn; δ, verbose)

    F = LA.eigen(dΠ)
    ind = argmin(abs.(F.values .+ 1))
    ζ = real.(F.vectors[:, ind])
    ζ ./= LA.norm(ζ)
    Fp = LA.eigen(dΠ')
    indp = argmin(abs.(Fp.values .+ 1))
    ζ★ = real.(Fp.vectors[:, indp])
    ζ★ ./= LA.dot(ζ, ζ★)
    gpd = GPD_normal_form(probΠ, xₛ, parbif, dΠ, ζ, ζ★, ls; verbose)

    lens1, lens2 = get_lenses(br)
    (; r01₁, r01₂, R11₁, R11₂) = _prm_unfolding_data(Π, xₛ, parbif, lens1, lens2)
    R2(dx1, dx2) = d2Π(xₛ, parbif, dx1, dx2)
    Ψ₁ = _solve_shifted_ls_for_prm(dΠ, r01₁, ls)
    Ψ₂ = _solve_shifted_ls_for_prm(dΠ, r01₂, ls)
    β1 = LA.dot(gpd.ζ★, R11₁(gpd.ζ) .+ R2(gpd.ζ, Ψ₁))
    β2 = LA.dot(gpd.ζ★, R11₂(gpd.ζ) .+ R2(gpd.ζ, Ψ₂))

    return GPDPO(x0, period, parbif, get_lenses(br), gpd.ζ, gpd.ζ★, (; gpd.nf..., β = (β1, β2)), powrap, true)
end

function _PDNS_normal_form_prm_coll(powrap, br, ind_bif;
                                    nev = 1,
                                    verbose = false,
                                    lens = getlens(br),
                                    Teigvec = _getvectortype(br),
                                    δ = getdelta(powrap),
                                    ls = DefaultLS(),
                                    kwargs_nf...)
    (; x0, parbif, saved) = get_bif_point_codim2(br, ind_bif)
    restore_problem!(powrap, saved, parbif)

    optn = get_newton_options(br)

    (; Π, xₛ, dΠ, d2Π, JΠ, probΠ, period) = _make_prm_problem_from_coll(powrap, x0, parbif, lens, optn; δ, verbose)

    pdn = PDNS_normal_form(probΠ, xₛ, parbif, dΠ, ls; verbose, nev)

    # unfolding: x ─▶ (-1+μ₁)⋅x + ..., z ─▶ e^{iθ}⋅(1+μ₂)⋅z + ...
    # with μᵢ = μᵢ₁⋅δp₁ + μᵢ₂⋅δp₂
    ζ1, ζ = pdn.ζ; ζ★1, ζ★ = pdn.ζ★
    lens1, lens2 = get_lenses(br)
    (; r01₁, r01₂, R11₁, R11₂) = _prm_unfolding_data(Π, xₛ, parbif, lens1, lens2)
    R2(dx1, dx2) = d2Π(xₛ, parbif, dx1, dx2)
    Ψ₁ = _solve_shifted_ls_for_prm(dΠ, r01₁, ls)
    Ψ₂ = _solve_shifted_ls_for_prm(dΠ, r01₂, ls)
    μ11 = LA.dot(ζ★1, R11₁(ζ1) .+ R2(ζ1, Ψ₁))
    μ12 = LA.dot(ζ★1, R11₂(ζ1) .+ R2(ζ1, Ψ₂))
    ev = LA.dot(ζ★, apply(dΠ, ζ))
    dλ₁ = LA.dot(ζ★, R11₁(ζ) .+ R2(ζ, Ψ₁))
    dλ₂ = LA.dot(ζ★, R11₂(ζ) .+ R2(ζ, Ψ₂))
    μ2 = (real(conj(ev) * dλ₁), real(conj(ev) * dλ₂))

    nf = merge(pdn.nf, (; μ1 = (μ11, μ12), μ2))
    return PDNSPO(x0, period, parbif, get_lenses(br), pdn.ζ, pdn.ζ★, nf, powrap, true)
end

function _FoldPD_normal_form_prm_coll(powrap, br, ind_bif;
                                      nev = 1,
                                      verbose = false,
                                      lens = getlens(br),
                                      Teigvec = _getvectortype(br),
                                      δ = getdelta(powrap),
                                      bls = MatrixBLS(),
                                      kwargs_nf...)
    (; x0, parbif, saved) = get_bif_point_codim2(br, ind_bif)
    restore_problem!(powrap, saved, parbif)

    optn = get_newton_options(br)

    (; Π, xₛ, dΠ, d2Π, JΠ, probΠ, period) = _make_prm_problem_from_coll(powrap, x0, parbif, lens, optn; δ, verbose)

    fpd = FoldPD_normal_form(probΠ, xₛ, parbif, dΠ; verbose, bls, nev)

    # unfolding: x ─▶ μ₁ + (1+μ₂)⋅x + ..., y ─▶ -y + x⋅y
    # with μᵢ = μᵢ₁⋅δp₁ + μᵢ₂⋅δp₂
    ζ0, ζ1 = fpd.ζ; ζ★0, ζ★1 = fpd.ζ★
    lens1, lens2 = get_lenses(br)
    (; r01₁, r01₂, R11₁, R11₂) = _prm_unfolding_data(Π, xₛ, parbif, lens1, lens2)
    R2(dx1, dx2) = d2Π(xₛ, parbif, dx1, dx2)
    Ψ₁ = _solve_shifted_bls_for_prm(dΠ, r01₁, ζ0, ζ★0)
    Ψ₂ = _solve_shifted_bls_for_prm(dΠ, r01₂, ζ0, ζ★0)
    μ11 = LA.dot(ζ★0, r01₁)
    μ12 = LA.dot(ζ★0, r01₂)
    μ21 = LA.dot(ζ★0, R11₁(ζ0) .+ R2(ζ0, Ψ₁))
    μ22 = LA.dot(ζ★0, R11₂(ζ0) .+ R2(ζ0, Ψ₂))

    return FoldPDPO(x0, period, parbif, get_lenses(br), fpd.ζ, fpd.ζ★, (; fpd.nf..., μ1 = (μ11, μ12), μ2 = (μ21, μ22)), powrap, true)
end

function R3_normal_form(𝐏𝐛::AbstractMABifurcationProblem{ <: AbstractMinimallyAugmentedFormulation{ <: PeriodicOrbitFunctionalColl}},
                        br, ind_bif;
                        nev = 1,
                        verbose = false,
                        lens = getlens(br),
                        Teigvec = _getvectortype(br),
                        prm::Val{prmtype} = Val(false),
                        detailed::Val{detailed_type} = Val(true),
                        kwargs_nf...) where {prmtype, detailed_type}
    𝐌𝐚 = get_formulation(𝐏𝐛)
    powrap = get_wrap_po(𝐌𝐚)
    (; x0, parbif, saved) = get_bif_point_codim2(br, ind_bif)
    restore_problem!(powrap, saved, parbif)
    coll = get_discretization(powrap)
    period = getperiod(coll, x0, parbif)
    if prmtype == true && detailed_type
        return _R3_normal_form_prm_coll(powrap, br, ind_bif; nev, verbose, lens, Teigvec, kwargs_nf...)
    end
    return R3PO(x0, period, parbif, get_lenses(br), nothing, nothing, nothing, powrap, false)
end

function R4_normal_form(𝐏𝐛::AbstractMABifurcationProblem{ <: AbstractMinimallyAugmentedFormulation{ <: PeriodicOrbitFunctionalColl}},
                        br, ind_bif;
                        nev = 1,
                        verbose = false,
                        lens = getlens(br),
                        Teigvec = _getvectortype(br),
                        prm::Val{prmtype} = Val(false),
                        detailed::Val{detailed_type} = Val(true),
                        kwargs_nf...) where {prmtype, detailed_type}
    𝐌𝐚 = get_formulation(𝐏𝐛)
    powrap = get_wrap_po(𝐌𝐚)
    (; x0, parbif, saved) = get_bif_point_codim2(br, ind_bif)
    restore_problem!(powrap, saved, parbif)
    coll = get_discretization(powrap)
    period = getperiod(coll, x0, parbif)
    if prmtype == true && detailed_type
        return _R4_normal_form_prm_coll(powrap, br, ind_bif; nev, verbose, lens, Teigvec, kwargs_nf...)
    end
    return R4PO(x0, period, parbif, get_lenses(br), nothing, nothing, nothing, powrap, false)
end

function GPD_normal_form(𝐏𝐛::AbstractMABifurcationProblem{ <: AbstractMinimallyAugmentedFormulation{ <: PeriodicOrbitFunctionalColl}},
                        br, ind_bif;
                        nev = 1,
                        verbose = false,
                        lens = getlens(br),
                        Teigvec = _getvectortype(br),
                        prm::Val{prmtype} = Val(false),
                        detailed::Val{detailed_type} = Val(true),
                        kwargs_nf...) where {prmtype, detailed_type}
    𝐌𝐚 = get_formulation(𝐏𝐛)
    powrap = get_wrap_po(𝐌𝐚)
    (; x0, parbif, saved) = get_bif_point_codim2(br, ind_bif)
    restore_problem!(powrap, saved, parbif)
    coll = get_discretization(powrap)
    period = getperiod(coll, x0, parbif)
    if prmtype == true && detailed_type
        return _GPD_normal_form_prm_coll(powrap, br, ind_bif; nev, verbose, lens, Teigvec, kwargs_nf...)
    end
    return GPDPO(x0, period, parbif, get_lenses(br), nothing, nothing, nothing, powrap, false)
end

function R1_normal_form(𝐏𝐛::AbstractMABifurcationProblem{ <: AbstractMinimallyAugmentedFormulation{ <: PeriodicOrbitFunctionalColl}},
                        br, ind_bif;
                        nev = 1,
                        verbose = false,
                        lens = getlens(br),
                        Teigvec = _getvectortype(br),
                        prm::Val{prmtype} = Val(false),
                        detailed::Val{detailed_type} = Val(true),
                        kwargs_nf...) where {prmtype, detailed_type}
    𝐌𝐚 = get_formulation(𝐏𝐛)
    powrap = get_wrap_po(𝐌𝐚)
    (; x0, parbif, saved) = get_bif_point_codim2(br, ind_bif)
    restore_problem!(powrap, saved, parbif)
    coll = get_discretization(powrap)
    period = getperiod(coll, x0, parbif)
    if ~detailed_type
        return R1PO(x0, period, parbif, get_lenses(br), nothing, nothing, nothing, powrap, false)
    end
    if prmtype == true
        return _R1_normal_form_prm_coll(powrap, br, ind_bif; nev, verbose, lens, Teigvec)
    end
    nf = _R1_normal_form_collocation_iooss(powrap, x0, parbif; verbose)
    return R1PO(x0, period, parbif, get_lenses(br), nf.v1, nf.phi, nf, powrap, false)
end
#━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
"""
Unfolding of the codim 2 normal forms computed with the Poincaré return map: the
linear terms of the unfolded normal form as functions of the two parameters (p1, p2).
The parameter derivatives of the return map and of its jacobian are computed with
`R01` and `R11` for the two parameter lenses.

Parameter derivatives of the Poincaré return map at the fixed point xₛ:
r01ⱼ = dΠ/dpⱼ and R11ⱼ(v) = d²Π/(dx dpⱼ)[v]
"""
function _prm_unfolding_data(Π, xₛ, parbif, lens1, lens2)
    r01₁ = R01(Π, xₛ, parbif, lens1).u
    r01₂ = R01(Π, xₛ, parbif, lens2).u
    R11₁(dx) = R11(Π, xₛ, parbif, dx, lens1).u
    R11₂(dx) = R11(Π, xₛ, parbif, dx, lens2).u
    return (; r01₁, r01₂, R11₁, R11₂)
end

"""
Solves (I - dΠ)⋅Ψ = r01
"""
@inline _solve_shifted_ls_for_prm(dΠ, r01, ls) = ls(ShiftedOperator(;J = dΠ, a₀ = 1, a₁ = -1), r01)[1]

"""
Same as `_solve_shifted_ls_for_prm` when `dΠ` has the eigenvalue 1: bordered system [I-dΠ ζ; ζ★ᵀ 0]⋅[Ψ; s] = [r01; 0]
which sets the critical component of Ψ to zero (as in the fold normal form of `src/NormalForms.jl`)"""
function _solve_shifted_bls_for_prm(dΠ, r01, ζ, ζ★; bls = MatrixBLS())
    𝒯 = VI.scalartype(ζ)
    Ψ, _, cv, it = bls(ShiftedOperator(;J = dΠ, a₀ = 1, a₁ = -1), ζ, ζ★, zero(𝒯), r01, zero(𝒯))
    ~cv && @debug "[unfolding Ψ] Bordered linear solver did not converge. it = $it"
    return Ψ
end

"""
Unfolding coefficients `(α, β)` of the strong resonance 1:1 of the Poincaré return map:

    x ─▶ x + y
    y ─▶ y + μ₁ + μ₂⋅y + a⋅x² + b⋅x⋅y

with `μ₁ = α₁⋅δp₁ + α₂⋅δp₂` and `μ₂ = β₁⋅δp₁ + β₂⋅δp₂`.

# Arguments
- `dΠ` jacobian of the return map at the fixed point `xₛ`
- `(ζ0, ζ1)`, `(ζ★0, ζ★1)` right / left Jordan chains with the biorthogonal
  normalization `⟨ζ★0, ζ1⟩ = ⟨ζ★1, ζ0⟩ = 1` (see `_get_jordan_block2`)
- `r01₁, r01₂` parameter derivatives `∂Π/∂p₁₂` of the return map at `xₛ`
- `R11₁(dx), R11₂(dx)` mixed derivatives `∂²Π/(∂x∂p₁₂)⋅dx`
- `probΠ` bifurcation problem of the return map, used to evaluate the remaining
  second order derivatives
- `xₛ`, `parbif` fixed point and parameters at the bifurcation
- `a, b` normal form coefficients and `B00 = d²Π[ζ0,ζ0]`, `B01 = d²Π[ζ0,ζ1]`
  (see `_r1_normal_form_data`)
"""
function _r1_unfolding_coefficients(dΠ, ζ0, ζ1, ζ★0, ζ★1,
                                    r01₁, r01₂, R11₁, R11₂,
                                    probΠ, xₛ, parbif,
                                    a, b, B00, B01)
    # Solve (dΠ - I) h = rhs with <ζ★1, h> = 0
    solveL(rhs) = _solve_shifted_bls_for_prm(dΠ, -rhs, ζ1, ζ★1)

    # bilinear form, only the remaining evaluations
    R2(dx1, dx2) = d2F(probΠ, xₛ, parbif, dx1, dx2)
    B11 = R2(ζ1, ζ1)

    # Quadratic centre manifold coefficients
    h20 = solveL(2a .* ζ1 .- B00)
    h11 = solveL(b .* ζ1 .+ h20 .- B01)

    # Enforce solvability of the h02 equation
    γ = LA.dot(ζ★0, B11 .- h20 .- 2 .* h11) / 2
    h20 = h20 .+ γ .* ζ0
    h11 = h11 .+ γ .* ζ1
    h02 = solveL(h20 .+ 2 .* h11 .- B11)

    function unfold(r01, R11)
        α = LA.dot(ζ★0, r01)
        Ψ = solveL(α .* ζ1 .- r01)
        E0 = R11(ζ0) .+ R2(ζ0, Ψ) .- α .* h11
        E1 = R11(ζ1) .+ R2(ζ1, Ψ) .- α .* (h11 .+ h02)
        m = LA.dot(ζ★0, E0)
        t = LA.dot(ζ★1, E0) + LA.dot(ζ★0, E1)
        β = t - b * m / (2a)
        return α, β
    end
    α1, β1 = unfold(r01₁, R11₁)
    α2, β2 = unfold(r01₂, R11₂)
    return (; α = (α1, α2), β = (β1, β2))
end
#━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
function R1_normal_form(𝐏𝐛::AbstractMABifurcationProblem{ <: AbstractMinimallyAugmentedFormulation{ <: PeriodicOrbitFunctionalSh{ <: Shooting}}},
                        br, ind_bif;
                        nev = 1,
                        verbose = false,
                        lens = getlens(br),
                        Teigvec = _getvectortype(br),
                        detailed::Val{detailed_type} = Val(true),
                        kwargs_nf...) where {detailed_type}
    𝐌𝐚 = get_formulation(𝐏𝐛)
    powrap = get_wrap_po(𝐌𝐚)
    (; x0, parbif, saved) = get_bif_point_codim2(br, ind_bif)
    restore_problem!(powrap, saved, parbif)

    sh = get_discretization(powrap)
    period = getperiod(sh, x0, parbif)

    if ~detailed_type
        return R1PO(x0, period, parbif, get_lenses(br), nothing, nothing, nothing, powrap, false)
    end

    # Poincaré return map, the section is on the first time slice
    optn = get_newton_options(br)
    Π = PoincareMap(powrap, x0, parbif, optn)
    xₛ = get_time_slices(sh, Π.po)[:, 1]

    _nrm = norminf(Π(xₛ, parbif).u - xₛ)
    _nrm > optn.tol && @warn "[R1 normal form PRM], residual = $_nrm"

    dΠ = jacobian(Π, xₛ, parbif)

    probΠ = BifurcationProblem(
        (x, p) -> Π(x, p).u,
        xₛ, parbif, lens;
        J   = (x, p) -> jacobian(Π, x, p),
        d2F = (x, p, h1, h2) -> d2F(Π, x, p, h1, h2).u,
        d3F = (x, p, h1, h2, h3) -> d3F(Π, x, p, h1, h2, h3).u,
        R01 = FiniteDifferences(),
    )

    # normal form of the R1 bifurcation of the Poincaré return map
    r1, data = _r1_jordan_and_nf(probΠ, xₛ, parbif, dΠ; verbose)

    # unfolding:
    #   x ─▶ x + y
    #   y ─▶ y + μ₁ + μ₂⋅y + a⋅x² + b⋅x⋅y
    # with μ₁ = α₁⋅δp₁ + α₂⋅δp₂ and μ₂ = β₁⋅δp₁ + β₂⋅δp₂
    ζ0, ζ1 = r1.ζ; ζ★0, ζ★1 = r1.ζ★
    lens1, lens2 = get_lenses(br)
    (; r01₁, r01₂, R11₁, R11₂) = _prm_unfolding_data(Π, xₛ, parbif, lens1, lens2)
    (; a, b, B00, B01) = data
    (; α, β) = _r1_unfolding_coefficients(dΠ, ζ0, ζ1, ζ★0, ζ★1, r01₁, r01₂, R11₁, R11₂, probΠ, xₛ, parbif, a, b, B00, B01)

    return R1PO(x0, period, parbif, get_lenses(br), r1.ζ, r1.ζ★, (; r1.nf..., β, α), powrap, true)
end

"""
$(TYPEDSIGNATURES)

Predict a point on the Neimark-Sacker curve emanating from the strong resonance
1:1 (R1) bifurcation point `r1`.

# Arguments
- `r1::R1PO`: R1 bifurcation point together with its normal form.
- `s`: signed normal-form coordinate of the NS fixed point.

# Returned values
A `NamedTuple` with fields
- `p1`, `p2`: predicted parameters,
- `params = (p1, p2)`,
- `ω`: angle of the critical multiplier `e^{iω}`,
- `EigenVec`: right eigenvector in the original space.
"""
function predictor(r1::R1PO, ::Val{:NeimarkSacker}, s::Real;
                   verbose = false, ampfactor = one(s))
    r1.prm || error("The Neimark-Sacker predictor from R1 is only implemented for the Poincaré return map (shooting). Pass `normal_form_kwargs = (prm = Val(true),),` to `continuation`.")

    (; a, b, β, α) = r1.nf
    s = float(s)
    abs(b) < 100 * eps(s) && error("b ≈ 0: degenerate R1 bifurcation, cannot predict the NS curve.")

    S = 2a * (b - 2a)
    @assert S !=0 || error("S ≠ 0 is required! ")
    μ2 = abs(s) * sign(S)
    μ1 = -a / (b - 2a)^2 * μ2^2 # Numerical Bifurcation Analysis of Maps, page 62
    c  = 1 + a * μ2 / (2a-b)
    abs(c) <= 1 || error("s = $s is not on the NS curve: |c| > 1, c = $c, b = $b.")
    ω  = acos(c)

    M = [α[1] α[2];
         β[1] β[2]]
    abs(LA.det(M)) < 100 * eps(float(one(eltype(M)))) && error("Singular R1 unfolding matrix: cannot solve for (p₁, p₂).")
    δp = M \ [μ1, μ2]

    p10 = _get(r1.params, r1.lens[1])
    p20 = _get(r1.params, r1.lens[2])
    p1  = p10 + δp[1]
    p2  = p20 + δp[2]

    # right eigenvector of the normal form linearisation at the NS fixed point
    λ = cis(ω)
    ζ0, ζ1 = r1.ζ
    ζ = ζ0 .+ (λ - one(λ)) .* ζ1
    ζ ./= norm(ζ)

    verbose && println("──▶ [R1] NS prediction: p = (", p1, ", ", p2, "), ω = ", ω)
    return (; p1, p2, params = (p1, p2), ω, δp, s)
end
#━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
function R2_normal_form(𝐏𝐛::AbstractMABifurcationProblem{ <: AbstractMinimallyAugmentedFormulation{ <: PeriodicOrbitFunctionalSh{ <: Shooting}}},
                        br, ind_bif;
                        nev = 1,
                        verbose = false,
                        lens = getlens(br),
                        Teigvec = _getvectortype(br),
                        bls = MatrixBLS(),
                        bls_adjoint = bls,
                        ls = DefaultLS(),
                        detailed::Val{detailed_type} = Val(true),
                        kwargs_nf...) where {detailed_type}
    𝐌𝐚 = get_formulation(𝐏𝐛)
    powrap = get_wrap_po(𝐌𝐚)
    (; x0, parbif, saved) = get_bif_point_codim2(br, ind_bif)
    restore_problem!(powrap, saved, parbif)

    sh = get_discretization(powrap)
    period = getperiod(sh, x0, parbif)

    if ~detailed_type
        return R2PO(x0, period, parbif, get_lenses(br), nothing, nothing, nothing, powrap, false)
    end

    # Poincaré return map, the section is on the first time slice
    optn = get_newton_options(br)
    Π = PoincareMap(powrap, x0, parbif, optn)
    xₛ = get_time_slices(sh, Π.po)[:, 1]

    _nrm = norminf(Π(xₛ, parbif).u - xₛ)
    _nrm > optn.tol && @warn "[R2 normal form PRM], residual = $_nrm"

    dΠ = jacobian(Π, xₛ, parbif)

    probΠ = BifurcationProblem(
        (x, p) -> Π(x, p).u,
        xₛ, parbif, lens;
        J   = (x, p) -> jacobian(Π, x, p),
        d2F = (x, p, h1, h2) -> d2F(Π, x, p, h1, h2).u,
        d3F = (x, p, h1, h2, h3) -> d3F(Π, x, p, h1, h2, h3).u,
        R01 = FiniteDifferences(),
    )

    # normal form of the R2 bifurcation of the Poincaré return map
    r2 = R2_normal_form(probΠ, xₛ, parbif, dΠ, ls; verbose, bls, bls_adjoint)

    # unfolding: ξ ─▶ -ξ + η, η ─▶ μ₁⋅ξ + (-1+μ₂)⋅η + C₁⋅ξ³ + D₁⋅ξ²⋅η
    # with μᵢ = μᵢ₁⋅δp₁ + μᵢ₂⋅δp₂
    ζ0, ζ1 = r2.ζ; ζ★0, ζ★1 = r2.ζ★
    lens1, lens2 = get_lenses(br)
    (; r01₁, r01₂, R11₁, R11₂) = _prm_unfolding_data(Π, xₛ, parbif, lens1, lens2)
    R2(dx1, dx2) = d2F(Π, xₛ, parbif, dx1, dx2).u
    Ψ₁ = _solve_shifted_ls_for_prm(dΠ, r01₁, ls)
    Ψ₂ = _solve_shifted_ls_for_prm(dΠ, r01₂, ls)
    μ11 = LA.dot(ζ★0, R11₁(ζ0) .+ R2(ζ0, Ψ₁))
    μ12 = LA.dot(ζ★0, R11₂(ζ0) .+ R2(ζ0, Ψ₂))
    μ21 = LA.dot(ζ★0, R11₁(ζ1) .+ R2(ζ1, Ψ₁))
    μ22 = LA.dot(ζ★0, R11₂(ζ1) .+ R2(ζ1, Ψ₂))

    return R2PO(x0, period, parbif, get_lenses(br), r2.ζ, r2.ζ★, (; r2.nf..., μ1 = (μ11, μ12), μ2 = (μ21, μ22)), powrap, true)
end

"""
$(TYPEDSIGNATURES)

Predict a point on the Neimark-Sacker curve emanating from the strong resonance 1:2 (R2) bifurcation point `r2`.

# Arguments
- `r2::R2PO`: R2 bifurcation point together with its normal form.
- `whichNS` which of the 2 NS curves to compute.
- `s`: nonnegative normal-form unfolding coordinate, `0 <= s < 4`.

# Returned values
A `NamedTuple` with fields
- `p1`, `p2`: predicted parameters,
- `params = (p1, p2)`,
- `ω`: angle of the critical multiplier `e^{iω}`,
- `EigenVec`: right eigenvector in the original space.
"""
function predictor(r2::R2PO, ::Val{:NeimarkSacker}, s::Real;
                   verbose = false,
                   whichNS = 1,
                   ampfactor = one(s))
    r2.prm || error("The Neimark-Sacker predictor from R2 is only implemented for the Poincaré return map (shooting).")
    (; μ1, μ2, d, c) = r2.nf
    s = abs(s)
    (0 <= s < 4) || error("s = $s is not on the NS curve: need 0 <= s < 4.")

    # the first curve is μ₂ = -μ₁ > 0
    if whichNS == 1
        μ1s = -s
        μ2s = -μ1s
        ω = acos(-1 - μ1s/2) # Numerical Bifurcation Analysis of Maps, page 146
    else
        μ1s = s
        μ2s = (2 + real(d)/real(c)) * μ1s
        abs(2 * μ1s^2 - 4 * μ1s + 1) < 1 || error("Choose δp or ds smaller.")
        ω = acos(2 * μ1s^2 - 4 * μ1s + 1) # Numerical Bifurcation Analysis of Maps, page 147
    end

    M = [μ1[1] μ1[2];
         μ2[1] μ2[2]]
    δp = M \ [μ1s, μ2s]

    p10 = _get(r2.params, r2.lens[1])
    p20 = _get(r2.params, r2.lens[2])
    p1  = p10 + δp[1]
    p2  = p20 + δp[2]

    # right eigenvector of the normal form linearisation at the NS fixed point
    λ = cis(ω)
    ζ0, ζ1 = r2.ζ
    ζ = ζ0 .+ (one(λ) + λ) .* ζ1
    ζ ./= norm(ζ)

    verbose && println("──▶ [R2] NS prediction: p = (", p1, ", ", p2, "), ω = ", ω)
    return (; p1, p2, params = (p1, p2), ω, s, δp)
end
#━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
function R3_normal_form(𝐏𝐛::AbstractMABifurcationProblem{ <: AbstractMinimallyAugmentedFormulation{ <: PeriodicOrbitFunctionalSh{ <: Shooting}}},
                        br, ind_bif;
                        nev = 1,
                        verbose = false,
                        lens = getlens(br),
                        Teigvec = _getvectortype(br),
                        ls = DefaultLS(),
                        detailed::Val{detailed_type} = Val(true),
                        kwargs_nf...) where {detailed_type}
    𝐌𝐚 = get_formulation(𝐏𝐛)
    powrap = get_wrap_po(𝐌𝐚)
    (; x0, parbif, saved) = get_bif_point_codim2(br, ind_bif)
    restore_problem!(powrap, saved, parbif)

    sh = get_discretization(powrap)
    period = getperiod(sh, x0, parbif)

    if ~detailed_type
        return R3PO(x0, period, parbif, get_lenses(br), nothing, nothing, nothing, powrap, false)
    end

    # Poincaré return map, the section is on the first time slice
    optn = get_newton_options(br)
    Π = PoincareMap(powrap, x0, parbif, optn)
    xₛ = get_time_slices(sh, Π.po)[:, 1]

    _nrm = norminf(Π(xₛ, parbif).u - xₛ)
    _nrm > optn.tol && @warn "[R3 normal form PRM], residual = $_nrm"

    dΠ = jacobian(Π, xₛ, parbif)

    probΠ = BifurcationProblem(
        (x, p) -> Π(x, p).u,
        xₛ, parbif, lens;
        J   = (x, p) -> jacobian(Π, x, p),
        d2F = (x, p, h1, h2) -> d2F(Π, x, p, h1, h2).u,
        d3F = (x, p, h1, h2, h3) -> d3F(Π, x, p, h1, h2, h3).u,
        R01 = FiniteDifferences(),
    )

    # normal form of the R3 bifurcation of the Poincaré return map
    r3 = R3_normal_form(probΠ, xₛ, parbif, dΠ, ls; verbose, nev)

    # unfolding: detuning θ = θ₁⋅δp₁ + θ₂⋅δp₂ and radial part r = r₁⋅δp₁ + r₂⋅δp₂
    lens1, lens2 = get_lenses(br)
    (; r01₁, r01₂, R11₁, R11₂) = _prm_unfolding_data(Π, xₛ, parbif, lens1, lens2)
    R2(dx1, dx2) = d2F(Π, xₛ, parbif, dx1, dx2).u
    Ψ₁ = _solve_shifted_ls_for_prm(dΠ, r01₁, ls)
    Ψ₂ = _solve_shifted_ls_for_prm(dΠ, r01₂, ls)
    ev = LA.dot(r3.ζ★, apply(dΠ, r3.ζ))
    dλ₁ = LA.dot(r3.ζ★, R11₁(r3.ζ) .+ R2(r3.ζ, Ψ₁))
    dλ₂ = LA.dot(r3.ζ★, R11₂(r3.ζ) .+ R2(r3.ζ, Ψ₂))

    return R3PO(x0, period, parbif, get_lenses(br), r3.ζ, r3.ζ★,
                (; r3.nf...,
                 θ = (imag(conj(ev) * dλ₁), imag(conj(ev) * dλ₂)),
                 r = (real(conj(ev) * dλ₁), real(conj(ev) * dλ₂))), powrap, true)
end
#━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
function R4_normal_form(𝐏𝐛::AbstractMABifurcationProblem{ <: AbstractMinimallyAugmentedFormulation{ <: PeriodicOrbitFunctionalSh{ <: Shooting}}},
                        br, ind_bif;
                        nev = 1,
                        verbose = false,
                        lens = getlens(br),
                        Teigvec = _getvectortype(br),
                        ls = DefaultLS(),
                        detailed::Val{detailed_type} = Val(true),
                        kwargs_nf...) where {detailed_type}
    𝐌𝐚 = get_formulation(𝐏𝐛)
    powrap = get_wrap_po(𝐌𝐚)
    (; x0, parbif, saved) = get_bif_point_codim2(br, ind_bif)
    restore_problem!(powrap, saved, parbif)

    sh = get_discretization(powrap)
    period = getperiod(sh, x0, parbif)

    if ~detailed_type
        return R4PO(x0, period, parbif, get_lenses(br), nothing, nothing, nothing, powrap, false)
    end

    # Poincaré return map, the section is on the first time slice
    optn = get_newton_options(br)
    Π = PoincareMap(powrap, x0, parbif, optn)
    xₛ = get_time_slices(sh, Π.po)[:, 1]

    _nrm = norminf(Π(xₛ, parbif).u - xₛ)
    _nrm > optn.tol && @warn "[R4 normal form PRM], residual = $_nrm"

    dΠ = jacobian(Π, xₛ, parbif)

    probΠ = BifurcationProblem(
        (x, p) -> Π(x, p).u,
        xₛ, parbif, lens;
        J   = (x, p) -> jacobian(Π, x, p),
        d2F = (x, p, h1, h2) -> d2F(Π, x, p, h1, h2).u,
        d3F = (x, p, h1, h2, h3) -> d3F(Π, x, p, h1, h2, h3).u,
        R01 = FiniteDifferences(),
    )

    # normal form of the R4 bifurcation of the Poincaré return map
    r4 = R4_normal_form(probΠ, xₛ, parbif, dΠ, ls; verbose, nev)

    # unfolding: detuning θ = θ₁⋅δp₁ + θ₂⋅δp₂ and radial part r = r₁⋅δp₁ + r₂⋅δp₂
    lens1, lens2 = get_lenses(br)
    (; r01₁, r01₂, R11₁, R11₂) = _prm_unfolding_data(Π, xₛ, parbif, lens1, lens2)
    R2(dx1, dx2) = d2F(Π, xₛ, parbif, dx1, dx2).u
    Ψ₁ = _solve_shifted_ls_for_prm(dΠ, r01₁, ls)
    Ψ₂ = _solve_shifted_ls_for_prm(dΠ, r01₂, ls)
    ev = LA.dot(r4.ζ★, apply(dΠ, r4.ζ))
    dλ₁ = LA.dot(r4.ζ★, R11₁(r4.ζ) .+ R2(r4.ζ, Ψ₁))
    dλ₂ = LA.dot(r4.ζ★, R11₂(r4.ζ) .+ R2(r4.ζ, Ψ₂))

    return R4PO(x0, period, parbif, get_lenses(br), r4.ζ, r4.ζ★,
                (; r4.nf...,
                 θ = (imag(conj(ev) * dλ₁), imag(conj(ev) * dλ₂)),
                 r = (real(conj(ev) * dλ₁), real(conj(ev) * dλ₂))), powrap, true)
end
#━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
function GPD_normal_form(𝐏𝐛::AbstractMABifurcationProblem{ <: AbstractMinimallyAugmentedFormulation{ <: PeriodicOrbitFunctionalSh{ <: Shooting}}},
                        br, ind_bif;
                        nev = 1,
                        verbose = false,
                        lens = getlens(br),
                        Teigvec = _getvectortype(br),
                        ls = DefaultLS(),
                        detailed::Val{detailed_type} = Val(true),
                        kwargs_nf...) where {detailed_type}
    𝐌𝐚 = get_formulation(𝐏𝐛)
    powrap = get_wrap_po(𝐌𝐚)
    (; x0, parbif, saved) = get_bif_point_codim2(br, ind_bif)
    restore_problem!(powrap, saved, parbif)

    sh = get_discretization(powrap)
    period = getperiod(sh, x0, parbif)

    if ~detailed_type
        return GPDPO(x0, period, parbif, get_lenses(br), nothing, nothing, nothing, powrap, false)
    end

    # Poincaré return map, the section is on the first time slice
    optn = get_newton_options(br)
    Π = PoincareMap(powrap, x0, parbif, optn)
    xₛ = get_time_slices(sh, Π.po)[:, 1]

    _nrm = norminf(Π(xₛ, parbif).u - xₛ)
    _nrm > optn.tol && @warn "[GPD normal form PRM], residual = $_nrm"

    dΠ = jacobian(Π, xₛ, parbif)

    probΠ = BifurcationProblem(
        (x, p) -> Π(x, p).u,
        xₛ, parbif, lens;
        J   = (x, p) -> jacobian(Π, x, p),
        d2F = (x, p, h1, h2) -> d2F(Π, x, p, h1, h2).u,
        d3F = (x, p, h1, h2, h3) -> d3F(Π, x, p, h1, h2, h3).u,
        R01 = FiniteDifferences(),
    )

    # normal form of the GPD bifurcation of the Poincaré return map
    gpd = GPD_normal_form(probΠ, xₛ, parbif, dΠ, ls; verbose, nev)

    # unfolding: x ─▶ -x + β⋅x + b3⋅x³ + b5⋅x⁵ with β = β₁⋅δp₁ + β₂⋅δp₂
    lens1, lens2 = get_lenses(br)
    (; r01₁, r01₂, R11₁, R11₂) = _prm_unfolding_data(Π, xₛ, parbif, lens1, lens2)
    R2(dx1, dx2) = d2F(Π, xₛ, parbif, dx1, dx2).u
    Ψ₁ = _solve_shifted_ls_for_prm(dΠ, r01₁, ls)
    Ψ₂ = _solve_shifted_ls_for_prm(dΠ, r01₂, ls)
    β1 = LA.dot(gpd.ζ★, R11₁(gpd.ζ) .+ R2(gpd.ζ, Ψ₁))
    β2 = LA.dot(gpd.ζ★, R11₂(gpd.ζ) .+ R2(gpd.ζ, Ψ₂))

    return GPDPO(x0, period, parbif, get_lenses(br), gpd.ζ, gpd.ζ★, (; gpd.nf..., β = (β1, β2)), powrap, true)
end
#━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
function FoldPD_normal_form(𝐏𝐛::AbstractMABifurcationProblem{ <: AbstractMinimallyAugmentedFormulation{ <: PeriodicOrbitFunctionalSh{ <: Shooting}}},
                        br, ind_bif;
                        nev = 1,
                        verbose = false,
                        lens = getlens(br),
                        Teigvec = _getvectortype(br),
                        detailed::Val{detailed_type} = Val(true),
                        kwargs_nf...) where {detailed_type}
    𝐌𝐚 = get_formulation(𝐏𝐛)
    powrap = get_wrap_po(𝐌𝐚)
    (; x0, parbif, saved) = get_bif_point_codim2(br, ind_bif)
    restore_problem!(powrap, saved, parbif)

    sh = get_discretization(powrap)
    period = getperiod(sh, x0, parbif)

    if ~detailed_type
        return FoldPDPO(x0, period, parbif, get_lenses(br), nothing, nothing, nothing, powrap, false)
    end

    # Poincaré return map, the section is on the first time slice
    optn = get_newton_options(br)
    Π = PoincareMap(powrap, x0, parbif, optn)
    xₛ = get_time_slices(sh, Π.po)[:, 1]

    _nrm = norminf(Π(xₛ, parbif).u - xₛ)
    _nrm > optn.tol && @warn "[FoldPD normal form PRM], residual = $_nrm"

    dΠ = jacobian(Π, xₛ, parbif)

    probΠ = BifurcationProblem(
        (x, p) -> Π(x, p).u,
        xₛ, parbif, lens;
        J   = (x, p) -> jacobian(Π, x, p),
        d2F = (x, p, h1, h2) -> d2F(Π, x, p, h1, h2).u,
        d3F = (x, p, h1, h2, h3) -> d3F(Π, x, p, h1, h2, h3).u,
        R01 = FiniteDifferences(),
    )

    # normal form of the fold-period-doubling bifurcation of the Poincaré return map
    ff = FoldPD_normal_form(probΠ, xₛ, parbif, dΠ; verbose, nev)

    # unfolding: x ─▶ μ₁ + (1+μ₂)⋅x + ..., y ─▶ -y + x⋅y
    # with μᵢ = μᵢ₁⋅δp₁ + μᵢ₂⋅δp₂
    ζ0, ζ1 = ff.ζ; ζ★0, ζ★1 = ff.ζ★
    lens1, lens2 = get_lenses(br)
    (; r01₁, r01₂, R11₁, R11₂) = _prm_unfolding_data(Π, xₛ, parbif, lens1, lens2)
    R2(dx1, dx2) = d2F(Π, xₛ, parbif, dx1, dx2).u
    Ψ₁ = _solve_shifted_bls_for_prm(dΠ, r01₁, ζ0, ζ★0)
    Ψ₂ = _solve_shifted_bls_for_prm(dΠ, r01₂, ζ0, ζ★0)
    μ11 = LA.dot(ζ★0, r01₁)
    μ12 = LA.dot(ζ★0, r01₂)
    μ21 = LA.dot(ζ★0, R11₁(ζ0) .+ R2(ζ0, Ψ₁))
    μ22 = LA.dot(ζ★0, R11₂(ζ0) .+ R2(ζ0, Ψ₂))

    return FoldPDPO(x0, period, parbif, get_lenses(br), ff.ζ, ff.ζ★, (; ff.nf..., μ1 = (μ11, μ12), μ2 = (μ21, μ22)), powrap, true)
end
#━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
function FoldNS_normal_form(𝐏𝐛::AbstractMABifurcationProblem{ <: AbstractMinimallyAugmentedFormulation{ <: PeriodicOrbitFunctionalSh{ <: Shooting}}},
                        br, ind_bif;
                        nev = 1,
                        verbose = false,
                        lens = getlens(br),
                        Teigvec = _getvectortype(br),
                        detailed::Val{detailed_type} = Val(true),
                        kwargs_nf...) where {detailed_type}
    𝐌𝐚 = get_formulation(𝐏𝐛)
    powrap = get_wrap_po(𝐌𝐚)
    (; x0, parbif, saved) = get_bif_point_codim2(br, ind_bif)
    restore_problem!(powrap, saved, parbif)

    sh = get_discretization(powrap)
    period = getperiod(sh, x0, parbif)

    bifpt = br.specialpoint[ind_bif]
    θ0 = _get_stored_ns_frequency(bifpt.x)

    if ~detailed_type && !isnothing(θ0)
        verbose && println("[FoldNS] using the NS frequency stored in the branch: θ = ", θ0)
        return FoldNSPO(x0, period, parbif, get_lenses(br), nothing, nothing, (; θ = θ0), powrap, true)
    end

    # Poincaré return map, the section is on the first time slice
    optn = get_newton_options(br)
    Π = PoincareMap(powrap, x0, parbif, optn)
    xₛ = get_time_slices(sh, Π.po)[:, 1]

    _nrm = norminf(Π(xₛ, parbif).u - xₛ)
    _nrm > optn.tol && @warn "[FoldNS normal form PRM], residual = $_nrm"

    dΠ = jacobian(Π, xₛ, parbif)

    if ~detailed_type
        θ = _ns_freq_from_eigen(dΠ)
        return FoldNSPO(x0, period, parbif, get_lenses(br), nothing, nothing, (; θ), powrap, true)
    end

    probΠ = BifurcationProblem(
        (x, p) -> Π(x, p).u,
        xₛ, parbif, lens;
        J   = (x, p) -> jacobian(Π, x, p),
        d2F = (x, p, h1, h2) -> d2F(Π, x, p, h1, h2).u,
        d3F = (x, p, h1, h2, h3) -> d3F(Π, x, p, h1, h2, h3).u,
        R01 = FiniteDifferences(),
    )

    # normal form of the fold-NS bifurcation of the Poincaré return map
    fn = FoldNS_normal_form(probΠ, xₛ, parbif, dΠ, DefaultLS(); verbose, nev)

    # unfolding: x ─▶ x + β₁ + a⋅x² + ..., z ─▶ e^{iθ}⋅z⋅(1 + β₂ + γ⋅x + δ⋅x²)
    # with βᵢ = βᵢ₁⋅δp₁ + βᵢ₂⋅δp₂
    ζ1, ζ = fn.ζ; ζ★1, ζ★ = fn.ζ★
    lens1, lens2 = get_lenses(br)
    (; r01₁, r01₂, R11₁, R11₂) = _prm_unfolding_data(Π, xₛ, parbif, lens1, lens2)
    R2(dx1, dx2) = d2F(Π, xₛ, parbif, dx1, dx2).u
    Ψ₁ = _solve_shifted_bls_for_prm(dΠ, r01₁, ζ1, ζ★1)
    Ψ₂ = _solve_shifted_bls_for_prm(dΠ, r01₂, ζ1, ζ★1)
    β11 = LA.dot(ζ★1, r01₁)
    β12 = LA.dot(ζ★1, r01₂)
    ev = LA.dot(ζ★, apply(dΠ, ζ))
    dλ₁ = LA.dot(ζ★, R11₁(ζ) .+ R2(ζ, Ψ₁))
    dλ₂ = LA.dot(ζ★, R11₂(ζ) .+ R2(ζ, Ψ₂))
    β2 = (real(conj(ev) * dλ₁), real(conj(ev) * dλ₂))

    θfin = isnothing(θ0) ? fn.nf.θ : θ0
    nf = merge(fn.nf, (; θ = θfin, β1 = (β11, β12), β2))
    return FoldNSPO(x0, period, parbif, get_lenses(br), fn.ζ, fn.ζ★, nf, powrap, true)
end
#━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
function PDNS_normal_form(𝐏𝐛::AbstractMABifurcationProblem{ <: AbstractMinimallyAugmentedFormulation{ <: PeriodicOrbitFunctionalSh{ <: Shooting}}},
                        br, ind_bif;
                        nev = 1,
                        verbose = false,
                        lens = getlens(br),
                        Teigvec = _getvectortype(br),
                        ls = DefaultLS(),
                        detailed::Val{detailed_type} = Val(true),
                        kwargs_nf...) where {detailed_type}
    𝐌𝐚 = get_formulation(𝐏𝐛)
    powrap = get_wrap_po(𝐌𝐚)
    (; x0, parbif, saved) = get_bif_point_codim2(br, ind_bif)
    restore_problem!(powrap, saved, parbif)

    sh = get_discretization(powrap)
    period = getperiod(sh, x0, parbif)

    bifpt = br.specialpoint[ind_bif]
    θ0 = _get_stored_ns_frequency(bifpt.x)

    if ~detailed_type && !isnothing(θ0)
        verbose && println("[PDNS] using the NS frequency stored in the branch: θ = ", θ0)
        return PDNSPO(x0, period, parbif, get_lenses(br), nothing, nothing, (; θ = θ0), powrap, true)
    end

    # Poincaré return map, the section is on the first time slice
    optn = get_newton_options(br)
    Π = PoincareMap(powrap, x0, parbif, optn)
    xₛ = get_time_slices(sh, Π.po)[:, 1]

    _nrm = norminf(Π(xₛ, parbif).u - xₛ)
    _nrm > optn.tol && @warn "[PDNS normal form PRM], residual = $_nrm"

    dΠ = jacobian(Π, xₛ, parbif)

    if ~detailed_type
        θ = _ns_freq_from_eigen(dΠ)
        return PDNSPO(x0, period, parbif, get_lenses(br), nothing, nothing, (; θ), powrap, true)
    end

    probΠ = BifurcationProblem(
        (x, p) -> Π(x, p).u,
        xₛ, parbif, lens;
        J   = (x, p) -> jacobian(Π, x, p),
        d2F = (x, p, h1, h2) -> d2F(Π, x, p, h1, h2).u,
        d3F = (x, p, h1, h2, h3) -> d3F(Π, x, p, h1, h2, h3).u,
        R01 = FiniteDifferences(),
    )

    # normal form of the PD-NS bifurcation of the Poincaré return map
    pdn = PDNS_normal_form(probΠ, xₛ, parbif, dΠ, ls; verbose, nev)

    # unfolding: x ─▶ (-1+μ₁)⋅x + ..., z ─▶ e^{iθ}⋅(1+μ₂)⋅z + ...
    # with μᵢ = μᵢ₁⋅δp₁ + μᵢ₂⋅δp₂
    ζ1, ζ = pdn.ζ; ζ★1, ζ★ = pdn.ζ★
    lens1, lens2 = get_lenses(br)
    (; r01₁, r01₂, R11₁, R11₂) = _prm_unfolding_data(Π, xₛ, parbif, lens1, lens2)
    R2(dx1, dx2) = d2F(Π, xₛ, parbif, dx1, dx2).u
    Ψ₁ = _solve_shifted_ls_for_prm(dΠ, r01₁, ls)
    Ψ₂ = _solve_shifted_ls_for_prm(dΠ, r01₂, ls)
    μ11 = LA.dot(ζ★1, R11₁(ζ1) .+ R2(ζ1, Ψ₁))
    μ12 = LA.dot(ζ★1, R11₂(ζ1) .+ R2(ζ1, Ψ₂))
    ev = LA.dot(ζ★, apply(dΠ, ζ))
    dλ₁ = LA.dot(ζ★, R11₁(ζ) .+ R2(ζ, Ψ₁))
    dλ₂ = LA.dot(ζ★, R11₂(ζ) .+ R2(ζ, Ψ₂))
    μ2 = (real(conj(ev) * dλ₁), real(conj(ev) * dλ₂))

    θfin = isnothing(θ0) ? pdn.nf.θ : θ0
    nf = merge(pdn.nf, (; θ = θfin, μ1 = (μ11, μ12), μ2))
    return PDNSPO(x0, period, parbif, get_lenses(br), pdn.ζ, pdn.ζ★, nf, powrap, true)
end
#━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Frequency-only normal forms for the codim 2 PO bifurcations with a Neimark-Sacker
# pair when the full normal form is not available (collocation) or not yet implemented
# (double Neimark-Sacker). The frequencies are stored in the normal form in both the
# detailed and the simplified (`detailed = Val(false)`) modes.

function FoldNS_normal_form(𝐏𝐛::AbstractMABifurcationProblem{ <: AbstractMinimallyAugmentedFormulation{ <: PeriodicOrbitFunctionalColl}},
                            br, ind_bif;
                            nev = 1,
                            verbose = false,
                            lens = getlens(br),
                            Teigvec = _getvectortype(br),
                            δ = getdelta(𝐏𝐛),
                            detailed::Val{detailed_type} = Val(true),
                            kwargs_nf...) where {detailed_type}
    𝐌𝐚 = get_formulation(𝐏𝐛)
    powrap = get_wrap_po(𝐌𝐚)
    (; x0, parbif, saved) = get_bif_point_codim2(br, ind_bif)
    restore_problem!(powrap, saved, parbif)
    period = getperiod(get_discretization(powrap), x0, parbif)
    bifpt = br.specialpoint[ind_bif]
    θ0 = _get_stored_ns_frequency(bifpt.x)
    θ = if isnothing(θ0)
        _ns_freq_from_eigen(_codim2_po_jacobian_prm(powrap, br, x0, parbif; δ, verbose).dΠ)
    else
        verbose && println("[FoldNS] using the NS frequency stored in the branch: θ = ", θ0)
        θ0
    end
    return FoldNSPO(x0, period, parbif, get_lenses(br), nothing, nothing, (; θ), powrap, true)
end

function FoldPD_normal_form(𝐏𝐛::AbstractMABifurcationProblem{ <: AbstractMinimallyAugmentedFormulation{ <: PeriodicOrbitFunctionalColl}},
                            br, ind_bif;
                            nev = 1,
                            verbose = false,
                            lens = getlens(br),
                            Teigvec = _getvectortype(br),
                            δ = getdelta(𝐏𝐛),
                            bls = MatrixBLS(),
                            prm::Val{prmtype} = Val(false),
                            detailed::Val{detailed_type} = Val(true),
                            kwargs_nf...) where {prmtype, detailed_type}
    𝐌𝐚 = get_formulation(𝐏𝐛)
    powrap = get_wrap_po(𝐌𝐚)
    (; x0, parbif, saved) = get_bif_point_codim2(br, ind_bif)
    restore_problem!(powrap, saved, parbif)
    period = getperiod(get_discretization(powrap), x0, parbif)

    if prmtype == true && detailed_type
        return _FoldPD_normal_form_prm_coll(powrap, br, ind_bif; nev, verbose, lens, Teigvec, δ, bls)
    end
    return FoldPDPO(x0, period, parbif, get_lenses(br), nothing, nothing, nothing, powrap, false)
end

function PDNS_normal_form(𝐏𝐛::AbstractMABifurcationProblem{ <: AbstractMinimallyAugmentedFormulation{ <: PeriodicOrbitFunctionalColl}},
                            br, ind_bif;
                            nev = 1,
                            verbose = false,
                            lens = getlens(br),
                            Teigvec = _getvectortype(br),
                            δ = getdelta(𝐏𝐛),
                            ls = DefaultLS(),
                            prm::Val{prmtype} = Val(false),
                            detailed::Val{detailed_type} = Val(true),
                            kwargs_nf...) where {prmtype, detailed_type}
    𝐌𝐚 = get_formulation(𝐏𝐛)
    powrap = get_wrap_po(𝐌𝐚)
    (; x0, parbif, saved) = get_bif_point_codim2(br, ind_bif)
    restore_problem!(powrap, saved, parbif)
    period = getperiod(get_discretization(powrap), x0, parbif)
    bifpt = br.specialpoint[ind_bif]
    θ0 = _get_stored_ns_frequency(bifpt.x)

    if prmtype == true && detailed_type
        return _PDNS_normal_form_prm_coll(powrap, br, ind_bif; nev, verbose, lens, Teigvec, δ, ls)
    end
    θ = if isnothing(θ0)
        _ns_freq_from_eigen(_codim2_po_jacobian_prm(powrap, br, x0, parbif; δ, verbose).dΠ)
    else
        verbose && println("[PDNS] using the NS frequency stored in the branch: θ = ", θ0)
        θ0
    end
    return PDNSPO(x0, period, parbif, get_lenses(br), nothing, nothing, (; θ), powrap, true)
end

function NSNS_normal_form(𝐏𝐛::AbstractMABifurcationProblem{ <: AbstractMinimallyAugmentedFormulation{ <: PeriodicOrbitFunctionalColl}},
                            br, ind_bif;
                            nev = 1,
                            verbose = false,
                            lens = getlens(br),
                            Teigvec = _getvectortype(br),
                            δ = getdelta(𝐏𝐛),
                            detailed::Val{detailed_type} = Val(true),
                            kwargs_nf...) where {detailed_type}
    𝐌𝐚 = get_formulation(𝐏𝐛)
    powrap = get_wrap_po(𝐌𝐚)
    (; x0, parbif, saved) = get_bif_point_codim2(br, ind_bif)
    restore_problem!(powrap, saved, parbif)
    period = getperiod(get_discretization(powrap), x0, parbif)
    bifpt = br.specialpoint[ind_bif]
    ω0 = _get_stored_ns_frequency(bifpt.x)
    ω1 = _get_event_ns_frequency(br, bifpt)
    valid1 = !isnothing(ω1) && ω1 > 1e-8 && ω1 < π - 1e-8 && (isnothing(ω0) || abs(ω1 - ω0) > 1e-6)
    nf = if !isnothing(ω0) && valid1
        verbose && println("[NSNS] using the NS frequencies stored in the branch: (θ1, θ2) = ", sort((ω0, ω1)))
        θ1, θ2 = sort((ω0, ω1))
        (; θ1, θ2, λ1 = cis(θ1), λ2 = cis(θ2))
    else
        _nsns_spectrum_from_eigen(_codim2_po_jacobian_prm(powrap, br, x0, parbif; δ, verbose).dΠ)
    end
    return NSNSPO(x0, period, parbif, get_lenses(br), nothing, nothing, nf, powrap, true)
end

function NSNS_normal_form(𝐏𝐛::AbstractMABifurcationProblem{ <: AbstractMinimallyAugmentedFormulation{ <: PeriodicOrbitFunctionalSh{ <: Shooting}}},
                            br, ind_bif;
                            nev = 1,
                            verbose = false,
                            lens = getlens(br),
                            Teigvec = _getvectortype(br),
                            detailed::Val{detailed_type} = Val(true),
                            kwargs_nf...) where {detailed_type}
    𝐌𝐚 = get_formulation(𝐏𝐛)
    powrap = get_wrap_po(𝐌𝐚)
    (; x0, parbif, saved) = get_bif_point_codim2(br, ind_bif)
    restore_problem!(powrap, saved, parbif)
    sh = get_discretization(powrap)
    period = getperiod(sh, x0, parbif)
    bifpt = br.specialpoint[ind_bif]
    ω0 = _get_stored_ns_frequency(bifpt.x)
    ω1 = _get_event_ns_frequency(br, bifpt)
    valid1 = !isnothing(ω1) && ω1 > 1e-8 && ω1 < π - 1e-8 && (isnothing(ω0) || abs(ω1 - ω0) > 1e-6)
    nf = if !isnothing(ω0) && valid1
        verbose && println("[NSNS] using the NS frequencies stored in the branch: (θ1, θ2) = ", sort((ω0, ω1)))
        θ1, θ2 = sort((ω0, ω1))
        (; θ1, θ2, λ1 = cis(θ1), λ2 = cis(θ2))
    else
        _nsns_spectrum_from_eigen(_codim2_po_jacobian_prm(powrap, br, x0, parbif).dΠ)
    end
    return NSNSPO(x0, period, parbif, get_lenses(br), nothing, nothing, nf, powrap, true)
end