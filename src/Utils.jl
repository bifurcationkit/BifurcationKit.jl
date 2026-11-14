# plot backends
# this is important because we need to define plotting functions from the user provided ones ; for
# example to plot periodic orbits. However, Plots.jl and Makie.jl have different semantics 
# (plot(x;subplot = 1) instead of plot(ax, x)) which makes the above procedure difficult to implement.
abstract type AbstractPlotBackend end
struct BK_NoPlot <: AbstractPlotBackend end
struct BK_Plots <: AbstractPlotBackend end
struct BK_Makie <: AbstractPlotBackend end

"""
Internal function to select the keys out of nt that are valid for the continuation function below.
Can be used like `foo(kw...) = _keep_continuation_options(values(nt))`
"""
function _keep_continuation_options(nt) 
    return NamedTuple{filter(in((:kind,
                            :filename,
                            :plot,
                            :normC,
                            :finalise_solution,
                            :callback_newton,
                            :event,
                            :verbosity,
                            :bothside)), keys(nt))}(nt)
end
#━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
_empty(x) = empty(x)
_empty(::Nothing) = nothing
_empty(x::Matrix) = similar(x, 0, 0)
#━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
closesttozero(ev) = ev[sortperm(ev, by = abs)]
rightmost(ev) = ev[sortperm(ev, by = abs∘real)]
getinterval(a, b) = (min(a, b), max(a, b))
norm2sqr(x) = VI.inner(x, x)
#━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# display eigenvals with color
function print_ev(eigenvals, color = :black)
    for r in eigenvals
        printstyled(color = color, r, "\n")
    end
end
#━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# iterated derivatives
∂(f) = x -> ForwardDiff.derivative(f, x)
∂(f, ::Val{n}) where {n} = n == 0 ? f : ∂(∂(f), Val(n-1))
@inline _jvp_fwd(f, x, p, dx) = ForwardDiff.derivative(t -> f(x .+ t .* dx, p), 0)
#━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
function print_nonlinear_step(step, residual, itlinear = 0, lastRow = false)
    if lastRow
        lastRow && println("└─────────────┴──────────────────────┴────────────────┘")
    else
        if step == 0
            println("\n┌─────────────────────────────────────────────────────┐")
              println("│ Newton step         residual      linear iterations │")
              println("├─────────────┬──────────────────────┬────────────────┤")
        end
        _print_line(step, residual, itlinear)
    end
end 

@inline _print_line(step::Int, residual::Real, itlinear::Tuple{Int, Int}) = @printf("|%8d     │ %16.4e     │ (%4d, %4d)   |\n", step, residual, itlinear[1], itlinear[2])
@inline _print_line(step::Int, residual::Real, itlinear::Int) = @printf("│%8d     │ %16.4e     │ %8d       │\n", step, residual, itlinear)
@inline _print_line(step::Int, ::Nothing, itlinear::Int) = @printf("│%8d     │                      │ %8d       │\n", step, itlinear)
@inline _print_line(step::Int, ::Nothing, itlinear::Tuple{Int, Int}) = @printf("│%8d     │                      │ (%4d, %4d)   │\n", step, itlinear[1], itlinear[2])
#━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# these are very useful methods than can be used with dispatch to specialize the eigensolver to the model
# indeed, something, we need to apply the eigensolver to a modified getx(state) (for example Floquet exponents)
# and the following method is very handy
function compute_eigenvalues(eigsolver::AbstractEigenSolver, 
                             iter::ContIterable,
                             state,
                             u0,
                             par,
                             nev = getcontparams(iter).nev; kwargs...)
    _compute_eigenvalues(eigsolver, getprob(iter), iter, state, u0, par, nev; kwargs...)
end

_compute_eigenvalues(eigsolver, prob, iter, state, u0, par, nev; kwargs...) =
    eigsolver(jacobian(prob, u0, par), nev; iter, state, kwargs...)

function compute_eigenvalues(eigsolver::AbstractEigenSolver, iter::ContIterable, state::ContState; kwargs...)
    # we compute more eigenvalues than the number of unstable eigenvalues in the previous step
    n = state.n_unstable[2]
    nev_ = max(n + 5, getcontparams(iter).nev)
    @debug "Computing spectrum..."
    eiginfo = compute_eigenvalues(eigsolver, iter, state, getx(state), setparam(iter, getp(state)), nev_; kwargs...)
    (; isstable, n_unstable, n_imag) = is_stable(getcontparams(iter), eiginfo[1])
    return eiginfo, isstable, n_unstable, n_imag, eiginfo[3]
end

function compute_eigenvalues(iter::ContIterable, state::ContState; kwargs...)
    compute_eigenvalues(geteigensolver(iter), iter, state; kwargs...)
end

# same as previous but we save the eigen-elements in `state`
function compute_eigenvalues!(iter::ContIterable, state::ContState; kwargs...)
    eiginfo, _isstable, n_unstable, n_imag, cveig = compute_eigenvalues(iter, state; kwargs...)
    # we update the state
    update_stability!(state, n_unstable, n_imag, cveig)
    if isnothing(state.eigvals) == false
        state.eigvals = eiginfo[1]
    end
    if save_eigenvectors(iter)
        state.eigvecs = eiginfo[2]
    end
    # iteration number in eigen solver
    it_number = eiginfo[end]
    return it_number
end
#━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
"""
$(TYPEDSIGNATURES)

Compute a jacobian by Finite Differences. Use the centered formula (f(x+δ) - f(x-δ))/2δ.
"""
function finite_differences(F, x::AbstractVector; δ = convert(VI.scalartype(x), 1e-9))
    N = length(x)
    Nf = length(F(x))
    J = zeros(VI.scalartype(x), Nf, N)
    x1 = copy(x)
    @inbounds for i in eachindex(x)
        x1[i] += δ
        J[:, i] .= F(x1)
        x1[i] -= 2δ
        J[:, i] .-= F(x1)
        J[:, i] ./= 2δ
        x1[i] += δ
    end
    return J
end

"""
$(TYPEDSIGNATURES)

Same as `finite_differences` but with inplace `F`
"""
@views function finite_differences!(F, J, x::AbstractVector; δ = convert(VI.scalartype(x), 1e-9), tmp = _copy(x))
    x1 = copy(x)
    @inbounds for i in eachindex(x)
        x1[i] += δ
        F(J[:, i], x1)
        x1[i] -= 2δ
        F(tmp, x1)
        J[:, i] .= @. (J[:, i] - tmp) / (2δ)
        x1[i] += δ
    end
    return J
end
#━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
function block_to_sparse(J::BA.AbstractBlockArray)
    B = BA.blocks(J)
    nbr, nbc = size(B)
    eltype(B) <: SPA.SparseMatrixCSC ||
        throw(ArgumentError("block_to_sparse requires all blocks to be SparseMatrixCSC"))
    rowbl = BA.blocklengths(axes(J, 1))
    colbl = BA.blocklengths(axes(J, 2))
    rowoff = [0; cumsum(rowbl)]
    coloff = [0; cumsum(colbl)]
    m, n = rowoff[end], coloff[end]
    Tv = mapreduce(eltype, promote_type, B)
    Ti = Int
    nnz_tot = 0
    @inbounds for bj in 1:nbc, bi in 1:nbr
        nnz_tot += length(B[bi, bj].nzval)
    end
    rowval = Vector{Ti}(undef, nnz_tot)
    nzval  = Vector{Tv}(undef, nnz_tot)
    colptr = Vector{Ti}(undef, n + 1)
    colptr[1] = 1
    k = 0
    @inbounds for bj in 1:nbc
        c0 = coloff[bj]
        for lc in 1:colbl[bj]
            for bi in 1:nbr
                A  = B[bi, bj]
                p0 = A.colptr[lc]
                p1 = A.colptr[lc + 1] - 1
                ro = rowoff[bi]
                for p in p0:p1
                    k += 1
                    rowval[k] = A.rowval[p] + ro
                    nzval[k]  = A.nzval[p]
                end
            end
            colptr[c0 + lc + 1] = k + 1
        end
    end
    return SPA.SparseMatrixCSC(m, n, colptr, rowval, nzval)
end
#━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
"""
$(TYPEDSIGNATURES)

This function extracts the indices of the blocks composing the matrix A which is a M x M Block matrix where each block N x N has the same sparsity.
"""
function _get_blocks_from_sparse_matrix(A::SPA.SparseMatrixCSC, N, M)
    I, J, K = SPA.findnz(A)
    out = [Vector{Int}() for i in 1:M+1, j in 1:M+1];
    for k in eachindex(I)
        m, l = div(I[k]-1, N), div(J[k]-1, N)
        push!(out[1+m, 1+l], k)
    end
    return out
end
#━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
"""
$(TYPEDSIGNATURES)

Return `true` when `step` is a multiple of `everyN`, implementing a counter
used to trigger an action every `everyN` iterations of the continuation step.

It returns `false` when:
- `everyN == 0` (the action is disabled).

When `everyN == 1` it returns `true` for every `step > 0`.
"""
function mod_counter(step, everyN)
    if step == 0; return false; end
    if everyN == 0; return false; end
    if everyN == 1; return true; end
    return (mod(step, everyN) == 0)
end
#━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# this trick is extracted from KrylovKit. It allows for the Jacobian to be specified as a matrix (sparse / dense) or as a function.
apply(f, x) = f(x)
apply(A::AbstractMatrix, x::AbstractVector) = A * x
@inline apply(::LA.UniformScaling{Bool}, x) = x
@inline apply(::IdentityOperator, x) = x

apply!(y::AbstractVector, A::AbstractMatrix, x::AbstractVector) = LA.mul!(y, A, x)
apply!(y, f, x) = f(y, x)
#━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
"""
$(TYPEDSIGNATURES)

Function to detect when continuation branches loop on themselves.
"""
function detect_loop(br::ContResult, x, p::T; rtol = convert(T, 1e-3), verbose::Bool = true) where T
    if verbose == false
        return false
    end
    N::Int = length(br)
    printstyled(color = :magenta, "\n    ┌─ Entry in detect_loop, rtol = $(convert(T, rtol))\n")
    out::Bool = false
    for bp in br.specialpoint[begin:end-1]
        printstyled(color = :magenta, "    ├─ bp type = ", Symbol(bp.type),
                    ", ||δx|| = ", norminf(minus(bp.x, x))::T, 
                    ", |δp| = ", abs(bp.param - p)::T,
                    " \n")
        if (norminf(minus(bp.x, x)) / norminf(saved_solution(x)) < rtol) && isapprox(bp.param, p; rtol)
            printstyled(color = :magenta, "    ├─\t Loop detected!, n = $N\n")
            return true
        end
    end
    printstyled(color = :magenta, "    └─ Loop detected = false\n")
    return false
end
detect_loop(br::ContResult, u; kwargs...) = detect_loop(br, u.x, u.param; kwargs...)
detect_loop(br::ContResult, ::Nothing; rtol = 1e-3, verbose = true) = detect_loop(br, br.specialpoint[end].x, br.specialpoint[end].param; rtol = rtol, verbose = verbose)
#━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
