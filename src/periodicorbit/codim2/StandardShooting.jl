function d2F(wrapsh::PeriodicOrbitFunctionalSh, x, p, dx1, dx2)
    d2PO(z -> po_residual(get_discretization(wrapsh), z, p), x, dx1, dx2)
end

# if the jacobian is matrix based, use transpose
@inline function has_adjoint(wrap::PeriodicOrbitFunctionalSh{ <: Shooting{𝒯p, 𝒯j} }) where {𝒯p, 𝒯j}
    disc = get_discretization(wrap)
    return ~(𝒯j <: AbstractJacobianMatrix) || (isnothing(disc.flow.vjp) == false)
end
@inline has_jvp(wrap::PeriodicOrbitFunctionalSh) = has_jvp(get_discretization(wrap))
#━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Fold case
function jacobian_adjoint(pbwrap::PeriodicOrbitFunctionalSh{ <: Shooting }, x, par)
    dx -> jacobian_adjoint_pd_ns_matrix_free(pbwrap, x, par, -1, dx)
end

function jacobian_period_doubling(pbwrap::PeriodicOrbitFunctionalSh{ <: Shooting{𝒯p, 𝒯j} }, x, par) where {𝒯p, 𝒯j}
    dx -> jacobian_pd_ns_matrix_free(pbwrap::PeriodicOrbitFunctionalSh{ <: Shooting }, x, par, 1, dx)
end

function jacobian_adjoint_period_doubling(pbwrap::PeriodicOrbitFunctionalSh{ <: Shooting }, x, par)
    dx -> jacobian_adjoint_period_doubling_matrix_free(pbwrap, x, par, dx)
end

jacobian_adjoint_period_doubling_matrix_free(pbwrap::PeriodicOrbitFunctionalSh{ <: Shooting }, x, par, dx) = jacobian_adjoint_pd_ns_matrix_free(pbwrap, x, par, 1, dx)
jacobian_adjoint_neimark_sacker_matrix_free(pbwrap::PeriodicOrbitFunctionalSh{ <: Shooting }, x, par, ω, dx) = jacobian_adjoint_pd_ns_matrix_free(pbwrap, x, par, -cis(-ω), dx)

# matrix-based jacobian of PeriodicOrbitFunctionalSh with PD boundary condition and phase condition
function jacobian_period_doubling_with_border(pbwrap::PeriodicOrbitFunctionalSh{ <: Shooting{𝒯p, 𝒯j} }, x, par) where {𝒯p, 𝒯j <: AbstractJacobianMatrix}
    M = get_mesh_size(get_discretization(pbwrap))
    N = div(length(x) - 1, M)
    Jac = jacobian(pbwrap, x, par)
    J = copy(Jac)
    # put the PD boundary condition
    J[end-N:end-1, 1:N] .= LA.I(N)
    return J
end

# matrix-based jacobian of PeriodicOrbitFunctionalSh with PD boundary condition without phase condition
function jacobian_period_doubling(pbwrap::PeriodicOrbitFunctionalSh{ <: Shooting{𝒯p, 𝒯j} }, x, par) where {𝒯p, 𝒯j <: AbstractJacobianMatrix}
    J = jacobian_period_doubling_with_border(pbwrap, x, par)
    return J[begin:end-1, begin:end-1] # TODO: we still want a copy?
end

# matrix free linear operator associated to the monodromy whose zeros are used to detect PD/NS points
# no phase condition is encoded
@views function jacobian_pd_ns_matrix_free(pbwrap::PeriodicOrbitFunctionalSh{ <: Shooting }, x, par, α::𝒯, dx) where 𝒯
    sh = get_discretization(pbwrap)
    T  = getperiod(sh, x)
    M  = get_mesh_size(sh)

    xc = get_time_slices(sh, x)
    dxc = if dx isa BorderedArray
        dx.u
    elseif dx isa AbstractVector && eltype(dx) <: Number
        reshape(dx, :, M)
    else
        dx
    end

    # variable to hold the computed result
    𝒯out = promote_type(VI.scalartype(dx), 𝒯)
    out, outc = if dx isa BorderedArray
        o = VI.scale(dx, zero(𝒯out))
        (o, o.u)
    elseif dx isa AbstractVector && eltype(dx) <: Number
        o = similar(dx, 𝒯out)
        (o, reshape(o, :, M))
    else
        o = VI.scale(dx, zero(𝒯out))
        (o, o)
    end

    # jacobian of the flow
    dflowDE(_x, _dx, _T) = jvp(sh.flow, _x, par, _dx, _T).du
    dflow(_x, _dx, _T) = dflowDE(_x, real(_dx), _T) .+ im .* dflowDE(_x, imag(_dx), _T)
    dflow(_x, _dx::T, _T) where {T <: AbstractArray{ <: Real}} = dflowDE(_x, _dx, _T)
    if ~isparallel(sh)
        for ii in 1:M
            ip1 = (ii == M) ? 1 : ii+1
            tmp = dflow(_getindex(xc, ii), _getindex(dxc, ii), sh.ds[ii] * T)
            if ii < M
                _copyto_slice!(_getindex(outc, ii), tmp .- _getindex(dxc, ip1))
            else
                _copyto_slice!(_getindex(outc, ii), tmp .+ α .* _getindex(dxc, ip1))
            end
        end
    else
        error("WIP! No parallel matrix-free shooting for curve of PD/NS")
        # call jacobian of the flow, jacobian-vector product
        solOde = jvp(sh.flow, xc, par, dxc, sh.ds .* T)
        for ii in 1:M
            ip1 = (ii == M) ? 1 : ii+1
            outc[:, ii] .= solOde[ii].du .+ vf(sh.flow, solOde[ii].u, par) .* sh.ds[ii] .* dT .- dxc[:, ip1]
        end
    end
    return out
end

# matrix free adjoint linear operator associated to the monodromy whose zeros are used to detect PD/NS points
@views function jacobian_adjoint_pd_ns_matrix_free(pbwrap::PeriodicOrbitFunctionalSh{ <: Shooting }, x, par, α::𝒯, dx) where 𝒯
    sh = get_discretization(pbwrap)
    if isnothing(sh.flow.vjp)
        error("No vjp for the flow was provided!")
    end
    T  = getperiod(sh, x)
    M  = get_mesh_size(sh)

    xc = get_time_slices(sh, x)
    dxc = if dx isa BorderedArray
        dx.u
    elseif dx isa AbstractVector && eltype(dx) <: Number
        reshape(dx, :, M)
    else
        dx
    end

    # variable to hold the computed result
    𝒯out = promote_type(VI.scalartype(dx), 𝒯)
    out, outc = if dx isa BorderedArray
        o = VI.scale(dx, zero(𝒯out))
        (o, o.u)
    elseif dx isa AbstractVector && eltype(dx) <: Number
        o = similar(dx, 𝒯out)
        (o, reshape(o, :, M))
    else
        o = VI.scale(dx, zero(𝒯out))
        (o, o)
    end

    # jacobian of the flow
    dflowDE(_x, _dx, _T) = vjp(sh.flow, _x, par, _dx, _T).du
    dflow(_x, _dx, _T) = dflowDE(_x, real(_dx), _T) .+ im .* dflowDE(_x, imag(_dx), _T)
    dflow(_x, _dx::T, _T) where {T <: AbstractArray{<: Real}} = dflowDE(_x, _dx, _T)

    if ~isparallel(sh)
        for ii in 1:M
            im1 = ii == 1 ? M : ii - 1
            tmp = dflow(_getindex(xc, ii), _getindex(dxc, ii), sh.ds[ii] * T)
            if ii == 1
                _copyto_slice!(_getindex(outc, ii), tmp .+ α .* _getindex(dxc, im1))
            else
                _copyto_slice!(_getindex(outc, ii), tmp .- _getindex(dxc, im1))
            end
        end
    else
        error("WIP! No parallel adjoint matrix-free shooting for curve of PD/NS")
        # call jacobian of the flow, jacobian-vector product
        solOde = jvp(sh.flow, xc, par, dxc, sh.ds .* T)
        for ii in 1:M
            ip1 = (ii == M) ? 1 : ii+1
            outc[:, ii] .= solOde[ii].du .+ vf(sh.flow, solOde[ii].u, par) .* sh.ds[ii] .* dT .- dxc[:, ip1]
        end
    end
    return out
end

function jacobian_neimark_sacker_with_border(pbwrap::PeriodicOrbitFunctionalSh{ <: Shooting{Tp, Tj} }, x, par, ω) where {Tp, Tj <: AbstractJacobianMatrix}
    M = get_mesh_size(get_discretization(pbwrap))
    N = div(length(x) - 1, M)
    Jac = jacobian(pbwrap, x, par)
    # put the NS boundary condition
    J = Complex.(copy(Jac))
    J[end-N:end-1, 1:N] .*= cis(ω)
    return J
end

function jacobian_neimark_sacker(pbwrap::PeriodicOrbitFunctionalSh{ <: Shooting{𝒯p, 𝒯j} }, x, par, ω) where {𝒯p, 𝒯j <: AbstractJacobianMatrix}
    J = jacobian_neimark_sacker_with_border(pbwrap, x, par, ω)
    return J[begin:end-1, begin:end-1]
end

function jacobian_neimark_sacker(pbwrap::PeriodicOrbitFunctionalSh{ <: Shooting{𝒯p, 𝒯j} }, x, par, ω) where {𝒯p, 𝒯j}
    dx -> jacobian_pd_ns_matrix_free(pbwrap::PeriodicOrbitFunctionalSh{ <: Shooting }, x, par, -cis(ω), dx)
end

function jacobian_adjoint_neimark_sacker(pbwrap::PeriodicOrbitFunctionalSh{ <: Shooting }, x, par, ω)
    dx -> jacobian_adjoint_neimark_sacker_matrix_free(pbwrap, x, par, ω, dx)
end
#━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# specific test-event function for fold continuation
function __test_R1_from_fold_shooting(sh::Shooting, v, w)
    m = get_mesh_size(sh)
    w1 = get_time_slice(sh, w, m)
    v1 = get_time_slice(sh, v, 1)
    return VI.inner(w1, v1)
end

function test_continuous_event_from_fold(iter::ContIterable{FoldPeriodicOrbitCont, <: FoldMAProblem{<: FoldMinimallyAugmentedFormulation{<: PeriodicOrbitFunctionalSh}}}, state)
    probma = getprob(iter)
    𝐅 = get_formulation(probma)
    zu = getx(state)
    x = getvec(zu, 𝐅)
    newpar = getparams(iter, state)
    J = jacobian(𝐅.prob_vf, x, newpar)
    J★ = has_adjoint(𝐅) ? jacobian_adjoint(𝐅, x, newpar) : transpose(J)
    (;v, w) = _compute_bordered_vectors(𝐅, J, J★)
    sh = get_discretization(𝐅.prob_vf)
    𝐅.CP = getp(state.τ)
    𝐅.BT = __test_R1_from_fold_shooting(sh, v, w)
    return 𝐅.BT, 𝐅.CP
end
#━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
function continuation(br::AbstractResult{Tkind, Tprob}, #TODO same function in PeriodicOrbitCollocation
                      ind_bif::Int64,
                      lens2::AllOpticTypes,
                      options_cont::ContinuationPar = getcontparams(br) ;
                      detect_codim2_bifurcation::Int = 0,
                      update_minaug_every_step = 1,
                      kwargs...) where {Tkind <: PeriodicOrbitCont, Tprob <: PeriodicOrbitFunctionalSh}
    biftype = br.specialpoint[ind_bif].type
    # options to detect codim2 bifurcations
    compute_eigen_elements = options_cont.detect_bifurcation > 0
    _options_cont = modify_contparams_for_codim2(detect_codim2_bifurcation, options_cont; update_minaug_every_step, kwargs...)
    args = (br, ind_bif, lens2, _options_cont)
    kw = (; compute_eigen_elements, update_minaug_every_step, kwargs...)
    if biftype == :bp || biftype == :fold # TODO this is strongly type unstable
        return continuation_sh_fold(args...; kw... )
    elseif biftype == :pd
        return  continuation_sh_pd(args...; kw... )
    elseif biftype == :ns
        return  continuation_sh_ns(args...; kw... )
    end
    error("You passed the bifurcation type = $biftype.\nWe continue only Branch Point /Fold / PD / NS points of periodic orbits for now.")
end

"""
$(SIGNATURES)

Continuation of curve of fold bifurcations of periodic orbits computed using shooting method.

# Arguments
- `br` branch of periodic orbits computed with a [`Shooting`](@ref)
- `ind_bif` index of the fold point
- `lens2::AllOpticTypes` second parameter axis
- `options_cont` parameters to be used by a regular [`continuation`](@ref)
"""
function continuation_sh_fold(br::AbstractResult{Tkind, Tprob},
                    ind_bif::Int64,
                    lens2::AllOpticTypes,
                    options_cont::ContinuationPar = getcontparams(br) ;
                    bdlinsolver = MatrixBLS(),
                    Jᵗ = nothing,
                    kwargs...) where {Tkind <: PeriodicOrbitCont, Tprob <: PeriodicOrbitFunctionalSh}
    pbwrap = getprob(br)
    options_foldpo = options_cont
    br_fold_po = continuation_fold(
        pbwrap,
        br, ind_bif, lens2,
        options_foldpo;
        bdlinsolver,
        kind = FoldPeriodicOrbitCont(),
        kwargs...)
    return _correct_event_labels(br_fold_po)
end

"""
$(SIGNATURES)

Continuation of curve of period-doubling bifurcations of periodic orbits computed using shooting method.

# Arguments
- `br` branch of periodic orbits computed with a [`Shooting`](@ref)
- `ind_bif` index of the PD point
- `lens2::AllOpticTypes` second parameter axis
- `options_cont` parameters to be used by a regular [`continuation`](@ref)
"""
@views function continuation_sh_pd(br::AbstractResult{Tkind, Tprob},
                    ind_bif::Int64,
                    lens2::AllOpticTypes,
                    options_cont::ContinuationPar = getcontparams(br) ;
                    alg = getalg(br),
                    start_with_eigen = Val(false), # used to filter the option
                    bdlinsolver = MatrixBLS(),
                    Jᵗ = nothing,
                    kwargs...) where {Tkind <: PeriodicOrbitCont, Tprob <: PeriodicOrbitFunctionalSh}
    return _continuation_pd_po(br, ind_bif, lens2, options_cont;
        alg, start_with_eigen, bdlinsolver, kwargs...)
end

"""
$(SIGNATURES)

Continuation of curve of Neimark-Sacker bifurcations of periodic orbits computed using shooting method.

# Arguments
- `br` branch of periodic orbits computed with a [`Shooting`](@ref)
- `ind_bif` index of the NS point
- `lens2::AllOpticTypes` second parameter axis
- `options_cont` parameters to be used by a regular [`continuation`](@ref)
"""
function continuation_sh_ns(br::AbstractResult{Tkind, Tprob},
                    ind_bif::Int64,
                    lens2::AllOpticTypes,
                    options_cont::ContinuationPar = getcontparams(br) ;
                    alg = getalg(br),
                    start_with_eigen = Val(false), # used to filter the option
                    bdlinsolver = MatrixBLS(),
                    kwargs...) where {Tkind <: PeriodicOrbitCont, Tprob <: PeriodicOrbitFunctionalSh}
    return _continuation_ns_po(br, ind_bif, lens2, options_cont;
        alg, start_with_eigen, bdlinsolver, kwargs...)
end
