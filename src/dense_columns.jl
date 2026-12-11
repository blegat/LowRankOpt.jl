"""
    struct DenseColumnCoefficients{T}
        columns::Vector{Int}
        A::Matrix{T}
    end

Replaces the sparse `𝐀ᵢ` of [`buffer_for_coefficients`](@ref) by its
nonzero columns stored densely: `A[:, k] = vec(Aᵢⱼ)` for
`j = columns[k]`. The products are dense BLAS calls on `A` after gathering
or scattering the entries of `columns`. Solvers building their own KKT
systems read `A` with [`dense_columns`](@ref) instead of storing a copy.
"""
struct DenseColumnCoefficients{T}
    columns::Vector{Int}
    A::Matrix{T}
    # Workspace of length `length(columns)`
    gathered::Vector{T}
end

function DenseColumnCoefficients(model::Model{T}, i::MatrixIndex) where {T}
    d = side_dimension(model, i)
    first = model.dim.offsets[i.value] + 1
    # The native Jacobian rows of the block are `-vec(Aᵢⱼ)`.
    J = model.jacobian[first:(first+d^2-1), :]
    columns = findall(j -> !isempty(SparseArrays.nzrange(J, j)), axes(J, 2))
    return DenseColumnCoefficients(
        columns,
        -Matrix(J[:, columns]),
        zeros(T, length(columns)),
    )
end

"""
    dense_columns(workspace::ModelWorkspace, i::MatrixIndex)

Return the [`DenseColumnCoefficients`](@ref) of the `i`th PSD block of a
workspace built with `dense_columns = true`. Do not mutate it.
"""
function dense_columns(workspace::ModelWorkspace, i::MatrixIndex)
    _require_jacobian(workspace)
    J = workspace.coefficient_buffer[i.value]
    if !(J isa DenseColumnCoefficients)
        throw(ArgumentError("Use `dense_columns = true` in `ModelWorkspace`."))
    end
    return J
end

function _mul_coefficients!(buffer, J::DenseColumnCoefficients, y, α)
    for (k, j) in enumerate(J.columns)
        J.gathered[k] = y[j]
    end
    return LinearAlgebra.mul!(_vec(buffer), J.A, J.gathered, α, false)
end

function _add_coefficient_adjoint!(
    V,
    Jv::AbstractVector,
    J::DenseColumnCoefficients,
    α = true,
)
    LinearAlgebra.mul!(J.gathered, J.A', _vec(V))
    for (k, j) in enumerate(J.columns)
        Jv[j] += α * J.gathered[k]
    end
    return Jv
end
