"""
$(TYPEDSIGNATURES)

[Internal] Mesh adaptation for collocation, acting on a `MeshCollocationCache`.
This mirrors `BifurcationKit._compute_error!(::Collocation, ...)`.

The mesh is adapted by equidistributing a monitor function built from the jumps of the
`m`-th derivative of the collocation polynomial across the mesh points. On success, the
mesh stored in `mesh_cache` is updated in place.

# Arguments
- `mesh_cache`: the collocation mesh cache, updated in place.
- `n`: state dimension (unused, kept for interface compatibility).
- `sol`: callable `t -> u(t)` interpolating the current solution.
- `x`: the current solution vector (only used for its element type).
- `ΔT`: length of the time interval.

# Keywords
- `normE = norminf`: norm used to measure the jumps of the derivatives.
- `verbosity::Bool = false`: if `true`, print information about the new mesh.
- `K = 𝒯(Inf)`: bound on the ratio `max(ϕ)/min(ϕ)`, used to clamp the monitor function.

# Returns
A `NamedTuple` with fields:
- `success::Bool`: whether the mesh adaptation succeeded.
- `newmesh`: the new mesh (as time fractions), `nothing` if the mesh is not updated.
- `newτsT`: the new mesh scaled by `ΔT`, `nothing` if the mesh is not updated.
- `ϕ`: the monitor function.
"""
function _compute_error!(mesh_cache::MeshCollocationCache, n::Int, sol, ::AbstractVector{𝒯}, ΔT;
                        normE = BK.norminf,
                        verbosity::Bool = false,
                        K = 𝒯(Inf),
                        kw...) where 𝒯
    m, Ntst = size(mesh_cache) # recall that m = ncol
    # we need to estimate yᵐ⁺¹ where y is the true solution.
    # sol is the piecewise polynomial approximation of y.
    # However, sol is of degree m, hence ∂(sol, m+1) = 0
    # we thus estimate yᵐ⁺¹ using ∂(sol, m)
    dmsol = BK.∂(sol, Val(m))
    # we find the values of vm := ∂m(x) at the mid points
    τsT = getmesh(mesh_cache) .* ΔT
    vm = [ dmsol( (τsT[i] + τsT[i+1]) / 2 ) for i = 1:Ntst ]
    ############
    # Approx. IA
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
    newmesh = newτsT ./ ΔT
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
    update_mesh!(mesh_cache, newmesh)
    return (; success = true, newmesh, newτsT, ϕ)
end
