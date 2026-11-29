"""
$(TYPEDSIGNATURES)

This event implements the detection of when the parameter values, used during continuation, equals one of the values in `positions`. This state is then saved in the branch.

For example, you can use it like `continuation(args...; event = SaveAtEvent((1., 2., -3.)))`

The keyword `use_newton` controls how the saved state is finalised:

- `use_newton = false` (default): the event point is simply the last continuation state recorded when the parameter crossed the requested value `p`; it is saved without further refinement, so its accuracy is that of the continuation step / event location;
- `use_newton = true`: once the event has been located around a target value `p`, the event point is refined by running a Newton solve of `F(x, p) = 0` at the exact parameter `p`, starting from the event state `event_point.x` and using the `newton_options` of the continuation. If it converges, the state `event_point.x` and parameter `event_point.param` are updated to the refined solution and `event_point.precision` is set to the Newton tolerance. Use this when you need an accurate equilibrium located exactly at the requested parameter values.
"""
function SaveAtEvent(positions::NTuple; use_newton = false) 
    labels = length(positions) == 1 ? ("save",) : ntuple(x -> "save-$x", length(positions))
    finaliser = use_newton ? _finaliser_sae! : default_finalise_event!
    ContinuousEvent(length(positions), (it, state) -> map(x -> x - getp(state), positions), labels; finaliser, data = positions)
end

function _finaliser_sae!(event_point, it, state, success)
    p0 = event_point.param
    ps = it.event.data
    p = oftype(p0, argmin(x -> abs(x - p0), ps))

    prob = getprob(it)
    (;newton_options, ) = getcontparams(it)
    sol = solve(re_make(prob; params = setparam(it, p), u0 = event_point.x),
                            Newton(),
                            newton_options; 
                            normN = it.normC,
                            callback = callback(it),
                            iterationC = 0,
                            p = p)
    if converged(sol)
        _copyto!(event_point.x, sol.u)
        @reset event_point.param = oftype(event_point.param, p)
        @reset event_point.precision = oftype(event_point.precision, newton_options.tol)
        state.z.p = p
    end
    event_point
end
#━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
__fold_event(it, state) = state.τ.p
"""
    `FoldDetectEvent`

This event implements the detection of Fold points based on the p-component of the tangent vector to the continuation curve. It is designed to work with `PALC(tangent = Bordered())` as continuation algorithm. To use it, pass `event = FoldDetectEvent` to `continuation`.
"""
FoldDetectEvent = ContinuousEvent(1, __fold_event, ("fold",))
#━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# detection of codim 1 bifurcation
struct BifEvent{Tcb} <: AbstractDiscreteEvent
    nb::Int
    condition::Tcb
end

compute_eigenelements(::BifEvent) = true
@inline length(eve::BifEvent) = eve.nb
@inline has_custom_labels(::BifEvent) = true

function detect_bifurcation_event(iter, state)
    # note that the computation of eigen-elements should have occurred before events are called
    # state should be thus up to date at this stage
    ~(state.n_unstable[1] >=0) && error("Issue with `detect_bifurcation_event`. Please open an issue on https://github.com/rveltz/BifurcationKit.jl/issues.")
    # put the max because n_unstable is initialized at -1 at the beginning of the continuation
    return convert_to_tuple_eve(max(0, state.n_unstable[1]))
end

"""
    `BifDetectEvent`

This event implements the detection of bifurcations points along a continuation curve. The detection is based on monitoring the number of unstable eigenvalues. More details are given on the website at [Detection of bifurcation points of Equilibria](@ref).
"""
BifDetectEvent = BifEvent(1, detect_bifurcation_event)

function get_event_type(event::BifEvent,
                        iter::AbstractContinuationIterable, 
                        state, 
                        verbosity, 
                        status::Symbol, 
                        interval::Tuple{𝒯, 𝒯}, 
                        ind = :; 
                        typeE = :user) where 𝒯
    return get_bifurcation_type(iter, state, status, interval)
end
