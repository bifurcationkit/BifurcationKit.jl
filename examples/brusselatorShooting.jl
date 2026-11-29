using Revise
using BifurcationKit, LinearAlgebra, Plots, SparseArrays
const BK = BifurcationKit
using LoopVectorization

f1(u, v) = u^2 * v

function plotsol(x; kwargs...)
    N = div(length(x), 2)
    plot!(x[1:N], label="u"; kwargs...)
    plot!(x[N+1:2N], label="v"; kwargs...)
end

function Fbru!(f, x, p, t = 0)
    (;α, β, D1, D2, l) = p
    n = div(length(x), 2)
    h2 = 1.0 / n^2
    c1 = D1 / l^2 / h2
    c2 = D2 / l^2 / h2

    u = @view x[1:n]
    v = @view x[n+1:2n]

    # Dirichlet boundary conditions
    f[1]   = c1 * (α      - 2u[1] + u[2] ) + α - (β + 1) * u[1] + f1(u[1], v[1])
    f[end] = c2 * (v[n-1] - 2v[n] + β / α)           + β * u[n] - f1(u[n], v[n])

    f[n]   = c1 * (u[n-1] - 2u[n] +  α   ) + α - (β + 1) * u[n] + f1(u[n], v[n])
    f[n+1] = c2 * (β / α  - 2v[1] + v[2])            + β * u[1] - f1(u[1], v[1])

    @tturbo for i=2:n-1
          f[i] = c1 * (u[i-1] - 2u[i] + u[i+1]) + α - (β + 1) * u[i] + f1(u[i], v[i])
        f[n+i] = c2 * (v[i-1] - 2v[i] + v[i+1])           + β * u[i] - f1(u[i], v[i])
    end
    return f
end

function Jbru_sp(x, p)
    (;α, β, D1, D2, l) = p
    # compute the Jacobian using a sparse representation
    n = div(length(x), 2)
    h2 = 1.0 / n^2

    c1 = D1 / p.l^2 / h2
    c2 = D2 / p.l^2 / h2

    u = @view x[1:n]
    v = @view x[n+1:2n]

    diag   = zeros(eltype(x), 2n)
    diagp1 = zeros(eltype(x), 2n-1)
    diagm1 = zeros(eltype(x), 2n-1)

    diagpn = zeros(eltype(x), n)
    diagmn = zeros(eltype(x), n)

    @. diagmn = β - 2 * u * v
    @. diagm1[1:n-1] = c1
    @. diagm1[n+1:end] = c2

    @. diag[1:n]    = -2c1 - (β + 1) + 2 * u * v
    @. diag[n+1:2n] = -2c2 - u * u

    @. diagp1[1:n-1]   = c1
    @. diagp1[n+1:end] = c2

    @. diagpn = u * u
    J = spdiagm(0 => diag, 1 => diagp1, -1 => diagm1, n => diagpn, -n => diagmn)
    return J
end

function finalise_solution(z, tau, step, contResult)
    n = div(length(z.u), 2)
    printstyled(color=:red, "--> Solution constant = ", norm(diff(z.u[1:n])), " - ", norm(diff(z.u[n+1:2n])), "\n")
    return true
end

n = 100
####################################################################################################
# test for the Jacobian expression
# using ForwardDiff
# sol0 = rand(2n)
# J0 = ForwardDiff.jacobian(x-> Fbru(x, par_bru), sol0) |> sparse
# J1 = Jbru_sp(sol0, par_bru)
# J0 - J1
####################################################################################################
# different parameters to define the Brusselator model and guess for the stationary solution
par_bru = (α = 2., β = 5.45, D1 = 0.008, D2 = 0.004, l = 0.3)
sol0 = vcat(par_bru.α * ones(n), par_bru.β/par_bru.α * ones(n))
probBif = BifurcationProblem(Fbru!, sol0, par_bru, (@optic _.l);
        J = Jbru_sp,
        plot_solution = (x, p; ax1 = 0, kwargs...) -> (plotsol(x; label="", kwargs... )),
        record_from_solution = (x, p; k...) -> x[div(n,2)]
        )
####################################################################################################
eigls = EigArpack(1.1, :LM)
opts_br_eq = ContinuationPar(dsmin = 0.001, dsmax = 0.02, ds = 0.005, p_max = 1.7, nev = 21, plot_every_step = 50, newton_options = NewtonPar(eigsolver = eigls, tol = 1e-9), n_inversion = 4)

br = @time continuation(
    probBif, PALC(),
    opts_br_eq, verbosity = 0,
    plot = true,
    normC = norminf)
###################################################################################################
# Continuation of Periodic Orbit
M = 10
ind_hopf = 1
nf_hopf = BK.get_normal_form(br, ind_hopf; detailed = Val(false))
pred = predictor(nf_hopf, 1; ampfactor = 22*0.075)
list_of_time_steps = reduce(hcat, [pred.orbit(t) for t in LinRange(0, 2pi, M + 1)[1:M]])
orbitguess_f = vcat(vec(list_of_time_steps), pred.period)
####################################################################################################
# Standard Shooting
import OrdinaryDiffEq as ODE
# ForwardDiff

u0 = sol0 .+ 0.01 .* rand(2n)
par_hopf = (@set par_bru.l = br.specialpoint[1].param + 0.01)
prob = ODE.ODEProblem(Fbru!, u0, (0, 520), par_hopf) # gives 0.68s
####################################################################################################
# this part allows to have AD derive the sparse jacobian for us with very few allocations
import DifferentiationInterface as DI
using SparseConnectivityTracer, SparseMatrixColorings

u0 = sol0 .+ 0.01 .* rand(2n)
par_hopf = (@set par_bru.l = br.specialpoint[1].param + 0.01)
prob = ODE.ODEProblem(Fbru!, u0, (0., 520.), par_hopf) # gives 0.68s
#####
# this part allows to have AD derive the sparse jacobian for us with very few allocations
JlgvfColorsAD(J, u, p, colors = _colors) =  SparseDiffTools.forwarddiff_color_jacobian!(J, (out, x) -> Fbru!(out,x,p), u, colorvec = colors)

const sparse_forward_backend = DI.AutoSparse(
    DI.AutoForwardDiff();  # any object from ADTypes
    sparsity_detector=TracerSparsityDetector(),
    coloring_algorithm=GreedyColoringAlgorithm(),
)

const jac_prep_sparse_nonallocating = DI.prepare_jacobian(Fbru!, zeros(2n), sparse_forward_backend, ones(2n), DI.Constant(par_hopf))
const jac_buffer = similar(sparsity_pattern(jac_prep_sparse_nonallocating), eltype(ones(2n)))

J1 = copy(jac_buffer)

function JlgvfColorsAD(J, x, p)
    DI.jacobian!(Fbru!, zero(x), J, jac_prep_sparse_nonallocating, sparse_forward_backend, x, DI.Constant(p)) 
    J
end

vf = ODE.ODEFunction(Fbru!; jac_prototype = copy(jac_buffer), colorvec = column_colors(jac_prep_sparse_nonallocating))
prob = ODE.ODEProblem(vf,  sol0, (0.0, 520.), par_bru) # gives 0.22s
#####
# solve the Brusselator
using OrdinaryDiffEqBDF
sol = @time ODE.solve(prob, QNDF(); abstol = 1e-10, reltol = 1e-8, progress = true);
####################################################################################################
using OrdinaryDiffEqRosenbrock
M = 10
dM = 3
orbitsection = Array(list_of_time_steps[:, 1:dM:M])

initpo = vcat(vec(orbitsection), 3.1)

sol = @time ODE.solve(ODE.remake(prob, u0=vec(orbitsection[:, end]), tspan = (0,4.)), QNDF(); abstol = 1e-10, reltol = 1e-8, progress = true)

BK.plot_periodic_shooting(initpo[1:end-1], length(1:dM:M));title!("")

probSh = Shooting(prob,
    Rodas4P(),
    [list_of_time_steps[:,ii] for ii=1:dM:M];
    abstol = 1e-11, reltol = 1e-9,
    parallel = false, #pb with LoopVectorization
    lens = (@optic _.l),
    par = par_hopf,
    update_section_every_step = 1,
    jacobian = BK.FiniteDifferencesMF(),
    # jacobian = BK.AutoDiffMF(),
    )

ls = GMRESIterativeSolvers(reltol = 1e-9, N = length(initpo), maxiter = 100, verbose = false)
optn_po = NewtonPar(verbose = true, tol = 1e-9,  max_iterations = 25, linsolver = ls)
# deflationOp = BK.DeflationOperator(2, (x,y) -> dot(x[1:end-1], y[1:end-1]),1.0, [outpo])
outpo = @time newton(probSh,
                    initpo, optn_po;
                    normN = norminf)
plot(initpo[1:end-1], label = "Initial guess")
plot!(outpo.u[1:end-1], label = "solution") |> display
println("--> period = ", BK.getperiod(probSh, outpo.u, par_hopf))

opts_po_cont = ContinuationPar(dsmin = 0.001, dsmax = 0.05, ds= 0.01, p_max = 1.5, max_steps = 500, newton_options = optn_po, nev = 25, tol_stability = 1e-8, detect_bifurcation = 0)

# simplified call
eig = EigKrylovKit(tol= 1e-7, x₀ = rand(2n), verbose = 0, dim = 40)
# eig = DefaultEig()
opts_po_cont_floquet = @set opts_po_cont.newton_options.eigsolver = eig
opts_po_cont_floquet = setproperties(opts_po_cont_floquet; nev = 10, tol_stability = 1e-2, detect_bifurcation = 2, max_steps = 40, ds = 0.03, dsmax = 0.03, p_max = 2.0)

br_po = @time continuation(deepcopy(probSh), outpo.u, PALC(),
    opts_po_cont_floquet;
    verbosity = 3,
    plot = true,
    linear_algo = MatrixFreeBLS(@set ls.N = 1+length(initpo)),
    # finalise_solution = (z, tau, step, contResult; k...) ->
        # (Base.display(contResult.eig[end].eigenvals) ;true),
    callback_newton = BK.cbMaxNorm(1.),
    plot_solution = (x, p; kwargs...) -> BK.plot_periodic_shooting!(x[1:end-1], length(1:dM:M); kwargs...),
    record_from_solution = (u, p; k...) -> u[end], normC = norminf)

####################################################################################################
# automatic branch switching with Shooting
# linear solvers
ls = GMRESIterativeSolvers(reltol = 1e-9, maxiter = 100, verbose = false)
eig = EigKrylovKit(tol= 1e-12, x₀ = rand(2n), verbose = 0, dim = 40)
# newton parameters
optn_po = NewtonPar(verbose = true, tol = 1e-9,  max_iterations = 25, linsolver = ls, eigsolver = eig)
# continuation parameters
opts_po_cont = ContinuationPar(dsmax = 0.03, ds= 0.01, p_max = 1.5, max_steps = 100, newton_options = optn_po, nev = 15, tol_stability = 1e-2, detect_bifurcation = 3, plot_every_step = 2, save_sol_every_step = 2)

Mt = 2
br_po = continuation(
    br, 1,
    # arguments for continuation
    opts_po_cont, 
    Shooting(Mt, prob, Rodas4P(); abstol = 1e-11, reltol = 1e-9, parallel = true,
            jacobian = BK.FiniteDifferencesMF(),
            # jacobian = BK.AutoDiffMF(),
            );
    ampfactor = 1., δp = 0.005,
    verbosity = 3,
    plot = true,
    linear_algo = MatrixFreeBLS(@set ls.N = 2+2n*Mt),
    finalise_solution = (z, tau, step, contResult; k...) -> begin
        BK.haseigenvalues(contResult) && Base.display(contResult.eig[end].eigenvals)
        return true
    end,
    plot_solution = (x, p; kwargs...) -> plot!(x[1:end-1]; label = "", kwargs...),
    normC = norminf)

br_po2 = continuation(deepcopy(br_po), 1, setproperties(br_po.contparams, detect_bifurcation = 0, max_steps = 50, ds = -0.01);
    verbosity = 3, plot = true,
    ampfactor = .2, δp = 0.01,
    linear_algo = MatrixFreeBLS(@set ls.N = 2+2n*Mt),
    # usedeflation = true,
    plot_solution = (x, p; kwargs...) -> begin
        BK.plot_periodic_shooting!(x[1:end-1], Mt; kwargs...)
        plot!(br_po; subplot = 1)
    end,
    callback_newton = BK.cbMaxNorm(20),
    )

plot(br_po, br_po2, legend=false)
####################################################################################################
# Multiple Poincare Shooting with Hyperplane parametrization
dM = 5
Fbru(u,p) = Fbru!(similar(u),u,p)
normals = [Fbru(orbitguess_f2[:,ii], par_hopf)/(norm(Fbru(orbitguess_f2[:,ii], par_hopf))) for ii = 1:dM:M]
centers = [orbitguess_f2[:,ii] for ii = 1:dM:M]

probHPsh = PoincareShooting(prob, QNDF(), normals, centers;
    abstol = 1e-10, reltol = 1e-8,
    parallel = false,
    δ = 1e-8,
    lens = (@optic _.l),
    update_section_every_step = 2,
    par = par_hopf,
    jacobian = BK.FiniteDifferencesMF())

# TODO: handle this change where projection is removed
initpo_bar = reduce(vcat, BK.projection(probHPsh, centers))

ls = GMRESIterativeSolvers(reltol = 1e-7, N = length(vec(initpo_bar)), maxiter = 500, verbose = false)
optn = NewtonPar(verbose = true, tol = 1e-8,  max_iterations = 30, linsolver = ls)
outpo_psh = @time newton(probHPsh, vec(initpo_bar), optn; normN = norminf)

plot(outpo_psh.u, label = "Solution")
plot!(initpo_bar |> vec, label = "Initial guess")

BK.getperiod(probHPsh, outpo_psh.u, par_hopf)

# eigen solver
eig = EigKrylovKit(tol= 1e-12, x₀ = rand(2n-1), verbose = 0, dim = 40)
opts_po_cont_floquet = ContinuationPar(dsmin = 0.0001, dsmax = 0.15, ds= 0.001, p_max = 2.5, max_steps = 500, nev = 10, tol_stability = 1e-5, detect_bifurcation = 3, plot_every_step = 1)
opts_po_cont_floquet = @set opts_po_cont_floquet.newton_options = NewtonPar(linsolver = ls, eigsolver = eig, tol = 1e-7, verbose = true, max_iterations = 15)

br_po = @time continuation(probHPsh, outpo_psh.u, PALC(),
    opts_po_cont_floquet;
    linear_algo = MatrixFreeBLS(@set ls.N = ls.N+1),
    verbosity = 3,
    plot = true,
    finalise_solution = (z, tau, step, contResult; k...) -> begin
        BK.haseigenvalues(contResult) && Base.display(contResult.eig[end].eigenvals)
        return true
    end,
    normC = norminf)

####################################################################################################
# automatic branch switching from Hopf point with Poincare Shooting
# linear solver
using OrdinaryDiffEqBDF
ls = GMRESIterativeSolvers(reltol = 1e-9, maxiter = 100, verbose = false)
# newton parameters
optn_po = NewtonPar(verbose = true, tol = 1e-9,  max_iterations = 25, linsolver = ls, eigsolver = eig = EigKrylovKit(tol= 1e-12, x₀ = rand(2n-1), verbose = 0, dim = 50))
# continuation parameters
opts_po_cont = ContinuationPar(dsmax = 0.03, ds= 0.005, p_max = 1.9, max_steps = 100, newton_options = optn_po, nev = 10, tol_stability = 1e-5, detect_bifurcation = 3, plot_every_step = 2)

Mt = 1
br_po = continuation(
    br, 1,
    # arguments for continuation
    opts_po_cont,
    PoincareShooting(Mt,
                    prob,
                    QNDF(); 
                    abstol = 1e-10,
                    reltol = 1e-8,
                    parallel = false,
                    jacobian = BK.FiniteDifferencesMF());
    linear_algo = MatrixFreeBLS(@set ls.N = (2n-1)*Mt+1),
    ampfactor = 1.0, δp = 0.005,
    verbosity = 3,    plot = true,
    record_from_solution = (x, p; iter, state, k...) -> (period = getperiod(iter, state),),
    finalise_solution = (z, tau, step, contResult; k...) -> begin
        BK.haseigenvalues(contResult) && Base.display(contResult.eig[end].eigenvals)
        return true
    end,
    plot_solution = (x, p; kwargs...) -> BK.plot_periodic_shooting!(x[1:end-1], Mt; kwargs...),
    normC = norminf)

plot(br_po, legend = :bottomright)

br_po2 = continuation(deepcopy(br_po), 1, setproperties(br_po.contparams, detect_bifurcation = 0, max_steps = 10, save_sol_every_step = 1);
    verbosity = 3, plot = true,
    ampfactor = .2, δp = 0.01,
    use_normal_form = false,
    # usedeflation = true,
    linear_algo = MatrixFreeBLS(@set ls.N = (2n-1)*Mt+1),
    record_from_solution = (x, p; iter, state) -> (period = getperiod(iter, state),),
    plot_solution = (x, p; kwargs...) -> begin
        BK.plot_periodic_shooting!(x[1:end-1], Mt; kwargs...)
        plot!(br_po; subplot = 1)
    end,
    )
