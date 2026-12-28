# Copyright (c) 2024: Benoît Legat and contributors
#
# Use of this source code is governed by an MIT-style license that can be found
# in the LICENSE.md file or at https://opensource.org/licenses/MIT.

module TestBurerMonteiroAttributes

using Test
using LinearAlgebra
using JuMP
using Dualization
import Random
import Percival
import LowRankOpt as LRO

include(joinpath(dirname(@__DIR__), "examples", "maxcut.jl"))

const WEIGHTS = [0 5 7 6; 5 0 0 1; 7 0 0 1; 6 1 1 0]

function _set_solver(model)
    Random.seed!(0)
    set_attribute(model, "solver", LRO.BurerMonteiro.Solver)
    set_attribute(model, "sub_solver", Percival.PercivalSolver)
    set_silent(model)
    return
end

function _classic_maxcut()
    model = Model(dual_optimizer(LRO.Optimizer))
    _set_solver(model)
    @variable(model, X[1:4, 1:4], PSD)
    @constraint(model, diag(X) .== 1)
    @objective(model, Max, dot(maxcut_objective(WEIGHTS), X))
    return model, X
end

function test_factor()
    model, X = _classic_maxcut()
    @test MOI.supports(backend(model), LRO.MaxRank())
    @test get_attribute(model, LRO.MaxRank()) === LRO.default_maxrank
    # The rank is updated even if the model is already copied to the optimizer
    for r in 3:-1:1
        if r != 3 # The default is 3
            maxrank(m, n) = (@test (m, n) == (4, 4); r)
            set_attribute(model, LRO.MaxRank(), maxrank)
            @test get_attribute(model, LRO.MaxRank()) === maxrank
        end
        optimize!(model)
        @test termination_status(model) == MOI.LOCALLY_SOLVED
        F = MOI.get(model, LRO.Factor(), VariableInSetRef(X))
        @test F isa Matrix{Float64}
        @test size(F) == (4, r)
        @test F * F' ≈ value(X)
        # With rank 1, it may converge to a spurious stationary point
        if r > 1
            @test objective_value(model) ≈ 18 rtol = 1e-5
        end
    end
    return
end

function test_inner_factor()
    model = maxcut(WEIGHTS, dual_optimizer(LRO.Optimizer))
    _set_solver(model)
    set_attribute(model, LRO.MaxRank(), (m, n) -> 2)
    optimize!(model)
    set = model[:dot_prod_set]
    attr = LRO.InnerAttribute(LRO.Factor())
    F = MOI.get(model, attr, VariableInSetRef(set))
    @test size(F) == (4, 2)
    X = F * F'
    @test diag(X) ≈ ones(4) rtol = 1e-5
    @test dot(maxcut_objective(WEIGHTS), X) ≈ objective_value(model) rtol = 1e-5
    return
end

function test_ranks()
    model, X = _classic_maxcut()
    ranks = [1]
    set_attribute(model, "ranks", ranks)
    set_attribute(model, LRO.MaxRank(), (m, n) -> 2)
    optimize!(model)
    @test size(MOI.get(model, LRO.Factor(), VariableInSetRef(X))) == (4, 1)
    optimizer = unsafe_backend(model).dual_problem.dual_model.model.optimizer
    bm = optimizer.solver.model
    @test bm.maxranks == [2]
    LRO.BurerMonteiro.set_rank!(bm, LRO.MatrixIndex(1), 2)
    @test bm.dim.ranks == [2]
    # The vector given by the user is not modified
    @test ranks == [1]
    return
end

# Each matrix is only involved in some of the constraints
function test_num_constraints()
    model = Model(dual_optimizer(LRO.Optimizer))
    _set_solver(model)
    @variable(model, X[1:3, 1:3], PSD)
    @variable(model, Y[1:2, 1:2], PSD)
    @constraint(model, diag(X) .== 1)
    @constraint(model, X[1, 2] + Y[1, 2] == 0)
    @constraint(model, tr(Y) == 2)
    @objective(model, Min, X[1, 3] + Y[1, 1])
    calls = Tuple{Int,Int}[]
    function maxrank(m, n)
        push!(calls, (m, n))
        return n
    end
    set_attribute(model, LRO.MaxRank(), maxrank)
    optimize!(model)
    @test sort(calls) == [(2, 2), (4, 3)]
    return
end

function test_scalar_factor()
    for square_scalars in [false, true]
        model = Model(dual_optimizer(LRO.Optimizer))
        _set_solver(model)
        set_attribute(model, "square_scalars", square_scalars)
        @variable(model, x[1:2] in Nonnegatives())
        @constraint(model, x[1] + 2x[2] == 2)
        @objective(model, Min, x[1] + x[2])
        optimize!(model)
        @test value.(x) ≈ [0, 1] atol = 1e-4
        cone = VariableInSetRef(x)
        if square_scalars
            f = MOI.get(model, LRO.Factor(), cone)
            @test f .^ 2 ≈ value.(x)
        else
            @test_throws(
                MOI.GetAttributeNotAllowed{LRO.Factor},
                MOI.get(model, LRO.Factor(), cone),
            )
        end
    end
    return
end

function runtests()
    for name in names(@__MODULE__; all = true)
        if startswith("$name", "test_")
            @testset "$(name)" begin
                getfield(@__MODULE__, name)()
            end
        end
    end
end

end

TestBurerMonteiroAttributes.runtests()
