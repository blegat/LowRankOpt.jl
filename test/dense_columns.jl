module TestDenseColumns

using Test, LinearAlgebra, SparseArrays
import LowRankOpt as LRO
import NLPModels

function _model()
    A = reshape(
        [
            spdiagm([1.0, 2.0]),
            spzeros(3, 3),
            sparse([0.0 1; 1 0]),
            sparse([1.0 0 1; 0 0 0; 1 0 2]),
            spzeros(2, 2),
            sparse([0.0 0 0; 0 3 0; 0 0 0]),
        ],
        2,
        3,
    )
    model = LRO.Model(
        [spdiagm([3.0, 4.0]), sparse([2.0 1 0; 1 2 0; 0 0 1])],
        A,
        [-1.0, 2.0, 0.5],
        sparse([2.0]),
        sparse(reshape([1.0, -2.0, 0.0], 3, 1)),
        [2, 3],
    )
    LRO.append_second_order_constraints!(
        model,
        sparse([1.0 0 0; 0 1 0; 1 -1 0]),
        [3.0, 0, 0],
        [3],
    )
    return model, A
end

@testset "Dense column coefficients" begin
    model, A = _model()
    workspace = LRO.ModelWorkspace(model; schur = false, dense_columns = true)
    reference = LRO.ModelWorkspace(model; schur = false)
    for i in LRO.matrix_indices(model)
        J = LRO.dense_columns(workspace, i)
        d = LRO.side_dimension(model, i)
        @test J.columns == findall(j -> !iszero(A[i.value, j]), 1:3)
        for (k, j) in enumerate(J.columns)
            @test reshape(J.A[:, k], d, d) == A[i.value, j]
        end
        @test_throws ArgumentError LRO.dense_columns(reference, i)
    end
    x, v = [0.2, 0.3, -0.1], [-0.4, 0.7, 0.2]
    multipliers = collect(range(-1.0, 2.0; length = model.meta.ncon))
    result, adjoint = zeros(model.meta.ncon), zeros(model.meta.nvar)
    LRO.jprod!(workspace, v, result)
    @test result ≈ model.jacobian * v
    LRO.jtprod!(workspace, multipliers, adjoint)
    @test adjoint ≈ model.jacobian' * multipliers
    LRO.cons!(workspace, x, result)
    @test result ≈ NLPModels.cons(model, x)
    function product_allocations(w, x, v, multipliers, result, adjoint)
        return @allocated begin
            LRO.jprod!(w, v, result)
            LRO.jtprod!(w, multipliers, adjoint)
            LRO.cons!(w, x, result)
        end
    end
    product_allocations(workspace, x, v, multipliers, result, adjoint)
    @test product_allocations(workspace, x, v, multipliers, result, adjoint) ==
          0
end

@testset "Dense columns reconfiguration" begin
    model, _ = _model()
    @test_throws ArgumentError LRO.ModelWorkspace(model; dense_columns = true)
    @test_throws ArgumentError LRO.ModelWorkspace(
        model;
        schur = false,
        jacobian = false,
        dense_columns = true,
    )
    sparse_workspace = LRO.ModelWorkspace(model; schur = false)
    dense = LRO.ModelWorkspace(
        sparse_workspace;
        schur = false,
        dense_columns = true,
    )
    @test dense !== sparse_workspace
    @test LRO.dense_columns(dense, LRO.MatrixIndex(1)) isa
          LRO.DenseColumnCoefficients
    @test LRO.ModelWorkspace(dense; schur = false, dense_columns = true) ===
          dense
    back = LRO.ModelWorkspace(dense; schur = false)
    @test !(back.coefficient_buffer[1] isa LRO.DenseColumnCoefficients)
    lean = LRO.ModelWorkspace(dense; schur = false, jacobian = false)
    @test isnothing(lean.coefficient_buffer)
end

end
