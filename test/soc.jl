module TestSOC
using Test, LinearAlgebra, SparseArrays
import LowRankOpt as LRO
import NLPModels

@testset "Native SOC model" begin
    model = LRO.Model(
        Matrix{Float64}[],
        (),
        [-1.0, 2.0],
        sparsevec([1.0]),
        sparse(ones(2, 1)),
        Int[];
        objective_constant = 7,
    )
    J = sparse([1.0 0; 0 1; 1 -1])
    c = [2.0, 1, 0]
    LRO.append_second_order_constraints!(model, J, c, [3])
    @test model.meta.nvar == 2
    @test model.meta.ncon == 4
    @test LRO.num_second_order_cones(model) == 1
    @test LRO.num_matrices(model) == 0
    @test model.meta.lcon == [0, -Inf, -Inf, -Inf]
    @test NLPModels.cons(model, [1.0, 2]) ≈ [-2; c+J*[1, 2]]
    @test_throws ArgumentError LRO.dual_model(model)
    g = c + J * [0.2, 0.3]
    @test LRO.rotate_soc(LRO.rotate_soc(g)) ≈ g
    @test dot(LRO.rotate_soc(g), LRO.rotate_soc(g)) ≈ dot(g, g)
end

@testset "SOC vector order" begin
    dim = LRO.ConeDimensions(1, [3], [2], [4, 8])
    flat = collect(1.0:8)
    vector = LRO.VectorizedConeVector(flat, dim)
    # GPU array views require native Int ranges, including on 32-bit Julia.
    @test Base.to_index(vector, LRO.ScalarIndex) === Base.OneTo(1)
    @test Base.to_index(vector, LRO.SOCIndex(1)) === 2:4
    @test Base.to_index(vector, LRO.MatrixIndex(1)) === 5:8
    shaped = LRO.ShapedConeVector([1.0], [[2.0, 3, 4]], [[5.0 7; 6 8]])
    @test only(LRO.second_order_indices(vector)) == LRO.SOCIndex(1)
    @test getindex.((vector, shaped), LRO.SOCIndex(1)) == ([2, 3, 4], [2, 3, 4])
    @test vector[LRO.MatrixIndex(1)] == [5 7; 6 8]
    @test collect(shaped) == flat
    @test -shaped == -flat
    @test dot(shaped, shaped) ≈ dot(flat, flat)
    @test LRO.num_second_order_cones(shaped) == 1
    @test LRO.num_matrices(shaped) == 1
end

@testset "Rotated cones keep their coordinates" begin
    model = LRO.Model(
        Matrix{Float64}[],
        (),
        [1.0],
        spzeros(0),
        spzeros(1, 0),
        Int[],
    )
    J = sparse([1.0; 0; 0;;])
    # `2x ≥ 3² + 4²` for the first cone and `x ≥ 1` for the second one
    LRO.append_second_order_constraints!(
        model,
        [J; sparse([0.0; 1;;])],
        [0.0, 1, 3, 1, 0],
        [3, 2],
        [true, false],
    )
    @test LRO.is_rotated.(Ref(model), LRO.second_order_indices(model)) ==
          [true, false]
    @test LRO.is_rotated(
        LRO.VectorizedConeVector(zeros(5), model.dim),
        LRO.SOCIndex(1),
    )
    @test LRO.constraint_violation(model, [1.0]) ≈
          LRO._soc_violation(LRO.rotate_soc([1.0, 1, 3]), false)
    @test LRO._soc_violation([1.0, 1, 3], true) > 0
    @test LRO._soc_violation([4.5, 1, 3], true) ≈ 0 atol = 1e-12
    @test LRO._soc_violation([5.0, 1, 3], true) < 0
end

@testset "SOC rows precede existing PSD rows" begin
    model = LRO.Model(
        [fill(3.0, 1, 1)],
        reshape([fill(2.0, 1, 1)], 1, 1),
        [0.0],
        spzeros(0),
        spzeros(1, 0),
        [1],
    )
    LRO.append_second_order_constraints!(
        model,
        sparse([1.0; -1;;]),
        [2.0, 0],
        [2],
    )
    values = LRO.VectorizedConeVector(NLPModels.cons(model, [0.5]), model.dim)
    @test values[LRO.SOCIndex(1)] == [2.5, -0.5]
    @test values[LRO.MatrixIndex(1)] == fill(2.0, 1, 1)
end

end
