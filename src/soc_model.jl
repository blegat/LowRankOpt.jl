"Orthogonal, self-inverse conversion between rotated and standard SOC coordinates."
function rotate_soc(vector::AbstractVector{T}) where {T}
    result = collect(vector)
    result[1] = (vector[1]+vector[2])/sqrt(T(2))
    result[2] = (vector[1]-vector[2])/sqrt(T(2))
    return result
end

# Violation `‖x₂‖ - x₁` of the second-order cone, after rotation if `rotated`.
function _soc_violation(vector, rotated::Bool)
    if rotated
        return _soc_violation(rotate_soc(vector), false)
    end
    return LinearAlgebra.norm(view(vector, 2:length(vector))) - vector[1]
end

function append_second_order_constraints!(
    model::Model{T},
    J,
    c,
    dimensions,
    rotated = fill(false, length(dimensions)),
) where {T}
    before = num_scalars(model) + sum(model.dim.second_order_dimensions)
    model.jacobian =
        vcat(model.jacobian[1:before, :], J, model.jacobian[(before+1):end, :])
    model.constant =
        vcat(model.constant[1:before], c, model.constant[(before+1):end])
    lower = vcat(
        model.meta.lcon[1:before],
        fill(T(-Inf), length(c)),
        model.meta.lcon[(before+1):end],
    )
    upper = vcat(
        model.meta.ucon[1:before],
        fill(T(Inf), length(c)),
        model.meta.ucon[(before+1):end],
    )
    soc = vcat(model.dim.second_order_dimensions, dimensions)
    model.dim = ConeDimensions(
        num_scalars(model),
        soc,
        vcat(model.dim.rotated, rotated),
        model.dim.side_dimensions,
        cumsum([num_scalars(model)+sum(soc); model.dim.side_dimensions .^ 2]),
    )
    model.jac_rows, model.jac_cols, _ = SparseArrays.findnz(model.jacobian)
    m = length(model.constant)
    model.slack_start = zeros(T, m)
    model.meta = NLPModels.NLPModelMeta{T,Vector{T}}(
        model.meta.nvar;
        x0 = copy(model.meta.x0),
        ncon = m,
        lcon = lower,
        ucon = upper,
        nnzj = length(model.jac_rows),
        nnzh = 0,
        lin_nnzj = length(model.jac_rows),
        nln_nnzj = 0,
        lin = collect(1:m),
    )
    return model
end
