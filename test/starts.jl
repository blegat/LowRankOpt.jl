# Copyright (c) 2024: Benoît Legat and contributors
#
# Use of this source code is governed by an MIT-style license that can be found
# in the LICENSE.md file or at https://opensource.org/licenses/MIT.

module TestStarts

using Test
using JuMP
import LowRankOpt as LRO
import SolverCore

struct StartSolver{S} <: SolverCore.AbstractOptimizationSolver
    stats::S
end

function StartSolver(model::LRO.Model)
    return StartSolver(SolverCore.GenericExecutionStats(model))
end

const CONES = Union{MOI.Zeros,MOI.SecondOrderCone,MOI.RotatedSecondOrderCone}
LRO.support_cone(::Type{StartSolver}, ::Type{<:CONES}) = true

SolverCore.solve!(::StartSolver, ::LRO.Model) = nothing

function start_model(sense)
    model =
        Model(optimizer_with_attributes(LRO.Optimizer, "solver" => StartSolver))
    @variable(model, x[1:3])
    @objective(model, sense, sum(x))
    e1, e2 = LRO.one_hot(Float64, 1, 2), LRO.one_hot(Float64, 2, 2)
    set = LRO.LinearCombinationInSet{LRO.WITH_SET}(
        MOI.PositiveSemidefiniteConeTriangle(2),
        LRO.TriangleVectorization.(
            LRO.positive_semidefinite_factorization.([e1, e2]),
        ),
    )
    cons = (
        lower = @constraint(model, x[1] >= 1),
        upper = @constraint(model, x[2] <= 1),
        nonneg = @constraint(model, [x[1], x[3]] in Nonnegatives()),
        zero = @constraint(model, x[1] + x[2] == 1),
        soc = @constraint(model, [x[1], x[2], x[3]] in SecondOrderCone()),
        rsoc = @constraint(
            model,
            [x[3], x[2], x[1]] in RotatedSecondOrderCone()
        ),
        psd = @constraint(model, [x[1] x[2]; x[2] x[3]] in PSDCone()),
        factors = @constraint(model, AffExpr[x[1], x[2], -1, 0.5, -1] in set,),
    )
    return model, x, cons
end

start(opt) = LRO.VectorizedConeVector(-opt.model.meta.y0, opt.model.dim)

@testset "$sense" for sense in (MIN_SENSE, MAX_SENSE)
    model, x, cons = start_model(sense)
    optimize!(model)
    opt = unsafe_backend(model)
    @test iszero(opt.model.meta.x0)
    @test iszero(opt.model.meta.y0)
    function set_starts(model)
        set_start_value.(x, [1, 2, 3])
        set_dual_start_value(cons.lower, 4)
        set_dual_start_value(cons.upper, -5)
        set_dual_start_value(cons.nonneg, [6, 7])
        set_dual_start_value(cons.zero, 8)
        set_dual_start_value(cons.soc, [9, 1, 2])
        set_dual_start_value(cons.rsoc, [10, 3, 4])
        set_dual_start_value(cons.psd, [2 1; 1 3])
        # The dot products with the factors, then the triangle
        set_dual_start_value(cons.factors, [4, 6, 4, 5, 6])
        return
    end
    function check_starts(opt)
        @test opt.model.meta.x0 == 1:3
        dual = start(opt)
        # The bridges transform the scalar constraints and `upper` is negated
        @test sort(dual[LRO.ScalarIndex]) == 4:8
        for i in LRO.second_order_indices(opt.model)
            expected = LRO.is_rotated(opt.model, i) ? [10, 3, 4] : [9, 1, 2]
            @test dual[i] == expected
        end
        matrices = [Matrix(dual[i]) for i in LRO.matrix_indices(opt.model)]
        @test sort(matrices; by = first) == [[2 1; 1 3], [4 5; 5 6]]
        # There is one row for each value with the multiplier of the right row
        f(value) =
            opt.model.jacobian[findfirst(==(-value), opt.model.meta.y0), :]
        @test f(4) == [1, 0, 0]
        @test f(5) == [0, -1, 0]
        @test f(8) == [1, 1, 0]
        return
    end
    @testset "Set after the model is copied" begin
        set_starts(model)
        check_starts(opt)
    end
    @testset "Copied with the model" begin
        set_optimizer(
            model,
            optimizer_with_attributes(LRO.Optimizer, "solver" => StartSolver),
        )
        optimize!(model)
        check_starts(unsafe_backend(model))
    end
    @testset "Unset" begin
        opt = unsafe_backend(model)
        set_start_value(x[1], nothing)
        @test opt.model.meta.x0 == [0, 2, 3]
        for c in (cons.psd, cons.soc, cons.nonneg)
            MOI.set(model, MOI.ConstraintDualStart(), c, nothing)
        end
        @test count(!iszero, opt.model.meta.y0) == 3 + 3 + 4
    end
end

@testset "Slack start with $sense" for sense in (MIN_SENSE, MAX_SENSE)
    model, x, cons = start_model(sense)
    optimize!(model)
    @test iszero(unsafe_backend(model).model.slack_start)
    function set_starts()
        set_start_value(cons.lower, 4)
        set_start_value(cons.upper, -5)
        set_start_value(cons.nonneg, [6, 7])
        set_start_value(cons.zero, 9)
        set_start_value(cons.soc, [9, 1, 2])
        set_start_value(cons.rsoc, [10, 3, 4])
        set_start_value(cons.psd, [2 1; 1 3])
        # `Diagonal([1, 2]) + [4 5; 5 6]`
        set_start_value(cons.factors, [1, 2, 4, 5, 6])
        return
    end
    function check_starts(opt)
        slack = LRO.VectorizedConeVector(opt.model.slack_start, opt.model.dim)
        # `x[1] - 1 = 3`, `1 - x[2] = 6` and `x[1] + x[2] - 1 = 8`
        @test sort(slack[LRO.ScalarIndex]) == [3, 6, 6, 7, 8]
        for i in LRO.second_order_indices(opt.model)
            expected = LRO.is_rotated(opt.model, i) ? [10, 3, 4] : [9, 1, 2]
            @test slack[i] == expected
        end
        matrices = [Matrix(slack[i]) for i in LRO.matrix_indices(opt.model)]
        @test sort(matrices; by = first) == [[2 1; 1 3], [5 5; 5 8]]
        return
    end
    set_starts()
    check_starts(unsafe_backend(model))
    @testset "Copied with the model" begin
        set_optimizer(
            model,
            optimizer_with_attributes(LRO.Optimizer, "solver" => StartSolver),
        )
        optimize!(model)
        check_starts(unsafe_backend(model))
    end
    MOI.set(model, MOI.ConstraintPrimalStart(), cons.factors, nothing)
    opt = unsafe_backend(model)
    @test count(!iszero, opt.model.slack_start) == 5 + 3 + 3 + 4
end

@testset "Slack start from the values of the factors only" begin
    vectors = LRO.TriangleVectorization.(
        LRO.positive_semidefinite_factorization.([[1.0, 2.0], [0.0, 1.0]]),
    )
    set = LRO.LinearCombinationInSet{LRO.WITHOUT_SET}(
        MOI.PositiveSemidefiniteConeTriangle(2),
        vectors,
    )
    @test LRO._cone_value(set, [3.0, -1.0]) == [3, 6, 11]
end

@testset "No dual start without the matrix" begin
    F = MOI.VectorAffineFunction{Float64}
    for (W, expected) in (LRO.WITH_SET => true, LRO.WITHOUT_SET => false)
        S = LRO.LinearCombinationInSet{W,MOI.PositiveSemidefiniteConeTriangle}
        @test MOI.supports(
            LRO.Optimizer(),
            MOI.ConstraintDualStart(),
            MOI.ConstraintIndex{F,S},
        ) == expected
    end
end

end
