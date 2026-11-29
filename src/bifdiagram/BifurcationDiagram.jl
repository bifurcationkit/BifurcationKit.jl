"""
$(TYPEDSIGNATURES)

Node of the tree encoding a connected component of a bifurcation diagram. The root node holds the initial branch, computed with [`continuation`](@ref); every other node corresponds to a branch computed from a bifurcation point on its parent branch, see [`bifurcationdiagram`](@ref) and [`bifurcationdiagram!`](@ref).

There is usually no need to construct a `BifDiagNode` by hand: it is created and filled in automatically by [`bifurcationdiagram`](@ref). You mostly need the accessor methods below.

# Internal fields

$(TYPEDFIELDS)

# Methods

- `hasbranch(diagram)` returns whether the node stores a branch.
- `get_branch(diagram)` returns the `AbstractBranch` stored in the node.
- `get_branch(diagram, code)` descends the tree along the `Int`-valued tuple `code` and returns the resulting node; `get_branch(diagram, ())` returns `diagram` itself.
- `from(diagram)` returns the bifurcation point from which the branch stored in the node emanates.
- `get_branches_from_BP(diagram, indbif)` returns the children of the root node emanating from the `indbif`-th bifurcation point on the root branch.
- `diagram[code...]` is equivalent to `get_branch(diagram, code)`, e.g. `diagram[1,2,3]` returns `diagram.child[1].child[2].child[3]`. Each entry of `code` selects a child by its position in the `child` list, in the order the branches were computed. This is independent of the `code` field of the node (the index of the bifurcation point from which the branch emanates).
- `level(diagram)` returns the recursion level of the node in the tree.
- `size(diagram)` (or `size(diagram, code)`) returns the number of nodes in the (sub-)tree.
"""
mutable struct BifDiagNode{Tγ, Tc}
    "current recursion level in the tree."
    level::Int64
    "index of the bifurcation point, in the `specialpoint` list of the parent branch, from which `γ` branches off. It is set by [`bifurcationdiagram!`](@ref) and used for display; navigation in the tree uses `get_branch(diagram, code)` which indexes children by position, not by this field."
    code::Int64
    "branch associated to the current node."
    γ::Tγ
    "children of current node. These are the different branches off the bifurcation point in γ."
    child::Tc
end

# getters
@inline level(node::BifDiagNode) = node.level
# hasbranch(::EmptyBranch) = false
hasbranch(::AbstractBranchResult) = true
hasbranch(tree::BifDiagNode) = ~isnothing(tree.γ) && hasbranch(tree.γ)
get_branch(tree::BifDiagNode) = tree.γ
from(tree::BifDiagNode) = from(tree.γ)
add!(tree::BifDiagNode, γ::AbstractBranchResult, level::Int, code::Int) = push!(tree.child, BifDiagNode(level, code, γ, BifDiagNode[]))
add!(tree::BifDiagNode, γ::Vector{ <: AbstractBranchResult}, level::Int, code::Int) = map(x -> add!(tree, x, level, code), γ)
add!(tree::BifDiagNode, γ::Branch{Tk, Tp, <: Vector{ <: ContResult}}, level::Int, code::Int) where {Tk, Tp} = foreach(x -> add!(tree, Branch(x, getfield(γ, :bp)), level, code), getbranches(γ))
add!(::BifDiagNode, ::Nothing, ::Int, ::Int) = nothing
get_contresult(br::ContResult) = br
get_contresult(br::Branch) = br.γ
getalg(tree::BifDiagNode) = getalg(tree.γ)
Base.getindex(tree::BifDiagNode, code...) = get_branch(tree, code)
get_solution(tree::BifDiagNode, ind) = get_solution(tree.γ, ind)
get_normal_form(tree::BifDiagNode, args...; kwargs...) = get_normal_form(tree.γ, args...; kwargs...)

function Base.show(io::IO, tree::BifDiagNode)
    println(io, "[Bifurcation diagram]")
    println(io, " ┌─ From $(tree.code)-th bifurcation point.")
    println(io, " ├─ Number of children: $(length(tree.child))" );
    println(io, " └─ Root (recursion level $(tree.level))")
    show(io, tree.γ; prefix = "      ")
end

# total size of the tree
_size(tree::BifDiagNode) = length(tree.child) > 0 ? 1 + mapreduce(size, +, tree.child) : 1

"""
$(TYPEDSIGNATURES)

Return the size of the bifurcation diagram. The argument `code` is the same as in `get_branch`.
"""
Base.size(tree::BifDiagNode, code = ()) = _size(get_branch(tree, code))

"""
$(TYPEDSIGNATURES)

Return the part of the diagram (bifurcation diagram) by recursively descending down the diagram using the `Int` valued tuple `code`. For example `get_branch(diagram, (1,2,3,))` returns `diagram.child[1].child[2].child[3]`.
"""
function get_branch(diagram::BifDiagNode, code)
    isempty(code) && return diagram
    return get_branch(diagram.child[code[1]], code[2:end])
end

"""
$(TYPEDSIGNATURES)

Return the part of the diagram corresponding to the indbif-th bifurcation point on the root branch.
"""
function get_branches_from_BP(diagram::BifDiagNode, indbif::Int)
    # parameter value at the bp
    p = get_branch(diagram).specialpoint[indbif].param
    return BifDiagNode[br for br in diagram.child if ~isnothing(from(br)) && from(br).p == p]
end

"""
$(TYPEDSIGNATURES)

Compute the bifurcation diagram associated with the problem `F(x, p) = 0` recursively.

# Arguments
- `prob::AbstractBifurcationProblem` bifurcation problem
- `alg` continuation algorithm
- `level` maximum branching (or recursion) level for computing the bifurcation diagram
- `options = (x, p, level) -> contparams` this function allows to change the [`continuation`](@ref) options depending on the branching `level`. The argument `x, p` denotes the current solution to `F(x, p) = 0`.
- `kwargs` optional arguments. Look at [`bifurcationdiagram!`](@ref) for more details.

# Simplified call:

We also provide the method

`bifurcationdiagram(prob, br::ContResult, level::Int, options; kwargs...)`

where `br` is a branch computed after a call to [`continuation`](@ref) from which we want to compute the bifurcating branches recursively.
"""
function bifurcationdiagram(prob::AbstractBifurcationProblem,
                            alg::AbstractContinuationAlgorithm, 
                            level::Int, 
                            options;
                            linear_algo = nothing,
                            kwargs...)
    kwargs_cont = _keep_continuation_options(values(kwargs))
    γ = continuation(prob, alg, options(getu0(prob), getparams(prob), 1); kwargs_cont..., linear_algo)
    bifurcationdiagram(prob, γ, level, options; 
                        code = (0,), 
                        kwargs...)
end

# simplified function where the user does not need to provide a function for the options
function bifurcationdiagram(prob::AbstractBifurcationProblem,
                            alg::AbstractContinuationAlgorithm, 
                            level::Int, 
                            options::ContinuationPar; 
                            kwargs...)
    bifurcationdiagram(prob, alg, level, (args...) -> options; kwargs...)
end

# TODO, BifDiagNode[] makes it type unstable it seems
function bifurcationdiagram(prob::AbstractBifurcationProblem,
                            br::AbstractBranchResult, 
                            maxlevel::Int, 
                            options; 
                            verbosediagram = false, 
                            kwargs...)
    verbose = (get(kwargs, :verbosity, 0) > 0) || verbosediagram
    verbose && printstyled(color = :magenta, "━"^50 * "\n───▶ Automatic computation of bifurcation diagram\n\n")
    bifurcationdiagram!(prob, BifDiagNode(1, 0, br, BifDiagNode[]), maxlevel, options; code = "0", verbosediagram, kwargs...)
end

# convenient function for branching
function _lets_branch_from_bif_point(br::AbstractBranchResult,
                                    _id::Int,
                                    _pt,
                                    _level::Int,
                                    options; 
                                    _dsfactor = 1,
                                    _ampfactor = 1,
                                    kwargs...)
    optscont = options(_pt.x, _pt.param, _level + 1)
    @reset optscont.ds *= _dsfactor
    continuation(get_contresult(br), _id, optscont;
                normal_form_kwargs = (nev = optscont.nev,),
                kwargs...,
                ampfactor = _ampfactor,
    )
end

filter_bif_points_defaults(prob, γ, bp) = true

"""
$(TYPEDSIGNATURES)

Similar to [`bifurcationdiagram`](@ref) but you pass a previously computed `node` from which you want to further compute the bifurcated branches. It is usually used with `node = get_branch(diagram, code)` from a previously computed bifurcation `diagram`.

# Arguments
- `node::BifDiagNode` a node in the bifurcation diagram
- `maxlevel` required maximal level of recursion.
- `options = (x, p, level; k...) -> ::ContinuationPar` this function allows to change the [`continuation`](@ref) options depending on the branching `level`. The argument `x, p` denotes the current solution to `F(x, p)=0`.

# Optional arguments
- `code = "0"` code used to display iterations
- `usedeflation = false`
- `halfbranch = false` for Pitchfork / Transcritical bifurcations, compute only half of the branch. Can be useful when there are symmetries.
- `verbosediagram` verbose specific to bifurcation diagram. Print information about the branches as they are being computed.
- `filter_bif_points = filter_bif_points_defaults` a predicate `(prob, γ, bp) -> Bool` called on each detected bifurcation point `bp` before computing the bifurcated branch. Return `false` to skip it. See [`filter_bif_points_defaults`](@ref).
- `kwargs` optional arguments as for [`continuation`](@ref) but also for the different versions listed in [Continuation](https://bifurcationkit.github.io/BifurcationKitDocs.jl/dev/library/#Continuation-1).
"""
function bifurcationdiagram!(prob::AbstractBifurcationProblem,
                              node::BifDiagNode,
                              maxlevel::Int,
                              options;
                              code = "0",
                              halfbranch = false,
                              verbosediagram = false,
                              filter_bif_points = filter_bif_points_defaults,
                              kwargs...)
    if node.level >= maxlevel || isnothing(node.γ)
        return node
    end
    verbose = (get(kwargs, :verbosity, 0) > 0) || verbosediagram
    # current level of recursion
    level = node.level
    γ0 = get_branch(node)

    for (id, pt) in pairs(γ0.specialpoint)
        # We put the following condition in case the specialpoint at step = 0 corresponds to the one we are branching from. 
        # If we remove this, we may keep computing the same branch.
        try
            if pt.step > 1 && (pt.type in (:bp, :nd, :pd)) && filter_bif_points(prob, γ0, pt)
                if verbose
                    print("─"^80*"\n──▶ New branch, level = $(level+1), dim(Kernel) = ", 
                                    kernel_dimension(pt), 
                                    ", code = $code, from bp #", id,
                                    " at p = ", pt.param, 
                                    ", type = ", type(pt))
                end
                γ = _lets_branch_from_bif_point(γ0, id, pt, level, options; kwargs...)
                add!(node, γ, level+1, id)

                if verbose && ~isnothing(γ) 
                    ~isnothing(from(γ)) && printstyled(color = :green, "-", type(from(γ)))
                end
                verbose && (println();_show(stdout, γ0.specialpoint[id], id))

                # for Transcritical / Pitchfork bifurcation, we compute the other branch
                if ~isnothing(γ) && hasbranch(γ) && ~halfbranch && ~(γ isa Branch{<: Any, <: Any, <: Vector{ <: ContResult}})
                    bp = from(γ)
                    if bp isa Transcritical
                        γ = _lets_branch_from_bif_point(γ0, id, pt, level, options; _dsfactor = -1, kwargs...)
                        add!(node, γ, level+1, id)
                    elseif (bp isa Pitchfork) #|| (bp isa PeriodDoublingPO)
                        γ = _lets_branch_from_bif_point(γ0, id, pt, level, options; _ampfactor = -1, kwargs...)
                        add!(node, γ, level+1, id)
                    end
                end
            end
            
        catch ex
            @error "Failed to compute new branch at p = $(pt.param)" exception = ex
        end
    end
    for (ii, nd) in pairs(node.child)
        bifurcationdiagram!(prob, 
                            nd, 
                            maxlevel, 
                            options; 
                            code = (code..., ii), 
                            verbosediagram, 
                            filter_bif_points,
                            kwargs...)
    end
    return node
end

function bifurcationdiagram!(prob::AbstractBifurcationProblem,
                              node::BifDiagNode,
                              maxlevel::Int,
                              options::ContinuationPar;
                              kwargs...)
    bifurcationdiagram!(prob, node, maxlevel, (args...) -> options; kwargs...)
end