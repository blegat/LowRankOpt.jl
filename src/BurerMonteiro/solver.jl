struct Solver{S,T,D,JTB,ST} <: SolverCore.AbstractOptimizationSolver
    model::Model{S,T,D,JTB}
    solver::ST
    stats::SolverCore.GenericExecutionStats{T,Vector{T},Vector{T},Any}
end

"""
    Solver(model; sub_solver, maxrank, ranks, square_scalars, kws...)

Burer-Monteiro solver using `sub_solver` to solve the nonlinear formulation.
The rank of the factor of each matrix is at most `maxrank(m, n)`, see
[`LRO.MaxRank`](@ref). The vector `ranks` contains the rank with which the solver
starts, it is only useful for `sub_solver`s updating it. By default, it is
the maximal rank.
"""
function Solver(
    src::Union{LRO.Model,LRO.DualModel};
    sub_solver,
    maxrank = LRO.default_maxrank,
    ranks = nothing,
    square_scalars = false,
    dense_condition = nothing,
    kws...,
)
    if src isa LRO.Model && !iszero(LRO.num_second_order_cones(src))
        throw(
            ArgumentError(
                "Burer–Monteiro requires second-order cones to be bridged.",
            ),
        )
    end
    dual = LRO.dual_model(src)
    maxranks = Int64[
        maxrank(_num_constraints(dual, i), LRO.side_dimension(dual, i)) for
        i in LRO.matrix_indices(dual)
    ]
    if isnothing(ranks)
        ranks = maxranks
    end
    model = Model{square_scalars}(dual, ranks, maxranks)
    solver = sub_solver(model; kws...)
    stats = SolverCore.GenericExecutionStats(model)
    return Solver(model, solver, stats)
end

# Number of constraints involving the matrix `i`
function _num_constraints(model::LRO.DualModel, i::LRO.MatrixIndex)
    constraints = BitSet()
    LRO._foreach_column(model.A, i.value) do values, slot
        for (j, _) in LRO._stored_column(values, slot)
            push!(constraints, j)
        end
        return
    end
    return length(constraints)
end

function SolverCore.solve!(
    solver::Solver,
    model::NLPModels.AbstractNLPModel; # Same as `solver.model.model`
    kws...,
)
    return SolverCore.solve!(solver.solver, solver.model, solver.stats; kws...)
end

function MOI.get(solver::Solver, attr::MOI.SolverName)
    return "BurerMonteiro with " * MOI.get(solver.solver, attr)
end

function MOI.get(solver::Solver, ::LRO.ConvexTerminationStatus)
    return NLPModelsJuMP.TERMINATION_STATUS[solver.stats.status]
    # TODO if the dual is feasible, we can still claim that we found the optimal
    #      and turn `LOCALLY_SOLVED` into `OPTIMAL`
end

function MOI.get(solver::Solver, ::LRO.DualSolution)
    return Solution(solver.stats.solution, solver.model.dim)
end

function MOI.get(solver::Solver, ::LRO.Factor, i::LRO.MatrixIndex)
    return Matrix(MOI.get(solver, LRO.DualSolution())[i].factor)
end

function MOI.get(solver::Solver{true}, ::LRO.Factor, ::Type{LRO.ScalarIndex})
    solution = MOI.get(solver, LRO.DualSolution())
    return LRO.left_factor(solution, LRO.ScalarIndex)
end

# Burer-Monteiro solves the explicitly dualized model.
MOI.get(solver::Solver, ::LRO.PrimalSolution) = solver.stats.multipliers
MOI.get(solver::Solver, ::LRO.DualObjective) = -solver.stats.objective
