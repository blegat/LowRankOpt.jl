# Copyright (c) 2026: Benoît Legat and contributors
#
# Use of this source code is governed by an MIT-style license that can be found
# in the LICENSE.md file or at https://opensource.org/licenses/MIT.

"""
    DenseModelWorkspace(model::Model, array_type)

Copy the affine conic model to dense storage of the given array type. For
example, `DenseModelWorkspace(model, CUDA.CuArray)` keeps the coefficients,
constants and objective vector on the GPU. The block dimensions stay on the
host. Use arrays on the same device for inputs and outputs.

Use [`cons!`](@ref), [`jprod!`](@ref) and [`jtprod!`](@ref) on full vectors,
or pass a `MatrixIndex` or `ScalarIndex` for a block. A block product
accepts `β` to accumulate into its destination: `result = J*v + β*result`
(or `J' * v + β*result` for the adjoint). PSD coefficient columns
use full column-major vectorization and are available through
[`buffer_for_coefficients`](@ref). This representation needs one coefficient
per constraint row and free variable, including zeros.
"""
struct DenseModelWorkspace{V,M}
    b::V
    C::Vector{M}
    coefficient_buffer::Vector{M}
    scalar_constant::V
    scalar_coefficients::M
    dim::ConeDimensions
end

function DenseModelWorkspace(model::Model, array_type)
    if !iszero(num_second_order_cones(model))
        throw(
            ArgumentError("Array workspaces do not support native SOC blocks."),
        )
    end
    ns = num_scalars(model)
    # Slice the assembled native Jacobian to include every coefficient
    # representation, including overlapping components and rank-one terms.
    coefficients = map(matrix_indices(model)) do i
        rows = (model.dim.offsets[i.value]+1):model.dim.offsets[i.value+1]
        return array_type(Matrix(-model.jacobian[rows, :]))
    end
    return DenseModelWorkspace(
        array_type(model.b),
        [array_type(Matrix(c)) for c in model.C],
        coefficients,
        array_type(model.constant[1:ns]),
        array_type(Matrix(-model.jacobian[1:ns, :])),
        model.dim,
    )
end

num_scalars(w::DenseModelWorkspace) = w.dim.num_scalars
num_matrices(w::DenseModelWorkspace) = length(w.C)
matrix_indices(w::DenseModelWorkspace) = matrix_indices(w.dim)
side_dimension(w::DenseModelWorkspace, i::MatrixIndex) = size(w.C[i.value], 1)

function buffer_for_coefficients(w::DenseModelWorkspace, i::MatrixIndex)
    return w.coefficient_buffer[i.value]
end
function buffer_for_coefficients(w::DenseModelWorkspace, ::Type{ScalarIndex})
    return w.scalar_coefficients
end

_constant(w::DenseModelWorkspace, i::MatrixIndex) = w.C[i.value]
_constant(w::DenseModelWorkspace, ::Type{ScalarIndex}) = w.scalar_constant

# The native Jacobian is the negative of the positive coefficient columns.
function jprod!(w::DenseModelWorkspace, v, result, i, β = false)
    LinearAlgebra.mul!(vec(result), buffer_for_coefficients(w, i), v, -1, β)
    return result
end

function cons!(w::DenseModelWorkspace, x, result, i)
    copyto!(result, _constant(w, i))
    return jprod!(w, x, result, i, true)
end

function jtprod!(w::DenseModelWorkspace, v, result, i, β = false)
    return LinearAlgebra.mul!(
        result,
        buffer_for_coefficients(w, i)',
        vec(v),
        -1,
        β,
    )
end

function add_jtprod!(w::DenseModelWorkspace, v, result, i)
    return jtprod!(w, v, result, i, true)
end

function _dense_blocks!(f, w, x, result)
    cone = _cone_vector(result, w.dim)
    if num_scalars(w) > 0
        f(w, x, cone[ScalarIndex], ScalarIndex)
    end
    for i in matrix_indices(w)
        f(w, x, cone[i], i)
    end
    return result
end

function cons!(w::DenseModelWorkspace, x, result)
    return _dense_blocks!(cons!, w, x, result)
end

function jprod!(w::DenseModelWorkspace, v, result)
    return _dense_blocks!(jprod!, w, v, result)
end

function jtprod!(w::DenseModelWorkspace, v, result)
    cone = _cone_vector(v, w.dim)
    fill!(result, zero(eltype(result)))
    if num_scalars(w) > 0
        add_jtprod!(w, cone[ScalarIndex], result, ScalarIndex)
    end
    for i in matrix_indices(w)
        add_jtprod!(w, cone[i], result, i)
    end
    return result
end
