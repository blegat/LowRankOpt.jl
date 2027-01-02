import SolverCore
import NLPModelsJuMP

const VAF{T} = MOI.VectorAffineFunction{T}
const NNG = MOI.Nonnegatives
const ZRO = MOI.Zeros
const PSD = MOI.PositiveSemidefiniteConeTriangle
const LOW{W} = LinearCombinationInSet{W,PSD}

MOI.Utilities.@product_of_sets(LinearCones, NNG, ZRO)

const OptimizerCache{T} = MOI.Utilities.GenericModel{
    T,
    MOI.Utilities.ObjectiveContainer{T},
    MOI.Utilities.VariablesContainer{T},
    MOI.Utilities.MatrixOfConstraints{
        T,
        MOI.Utilities.MutableSparseMatrixCSC{
            T,
            Int64,
            MOI.Utilities.OneBasedIndexing,
        },
        Vector{T},
        LinearCones{T},
    },
}

mutable struct Optimizer{T} <: MOI.AbstractOptimizer
    solver::Union{Nothing,SolverCore.AbstractOptimizationSolver}
    model::Union{Nothing,Model{T}}
    soc_id::Dict{MOI.ConstraintIndex{VAF{T}},Int64}
    lmi_id::Dict{MOI.ConstraintIndex{VAF{T}},Int64}
    # Needed to get the matrix from the value of the constraint
    lmi_sets::Dict{MOI.ConstraintIndex{VAF{T}},LOW}
    lin_cones::Union{Nothing,LinearCones{T}}
    constraint_sets::Vector{Type}
    max_sense::Bool
    objective_constant::T
    silent::Bool
    options::Dict{String,Any}

    function Optimizer{T}() where {T}
        return new{T}(
            nothing,
            nothing,
            Dict{MOI.ConstraintIndex{VAF{T}},Int64}(),
            Dict{MOI.ConstraintIndex{VAF{T}},Int64}(),
            Dict{MOI.ConstraintIndex{VAF{T}},LOW}(),
            nothing,
            Type[],
            false,
            0.0,
            false,
            Dict{String,Any}(),
        )
    end
end

Optimizer() = Optimizer{Float64}()

function MOI.default_cache(::Optimizer, ::Type{T}) where {T}
    return MOI.Utilities.UniversalFallback(OptimizerCache{T}())
end

MOI.is_empty(optimizer::Optimizer) = isnothing(optimizer.model)

function MOI.empty!(optimizer::Optimizer)
    optimizer.solver = nothing
    optimizer.model = nothing
    optimizer.lin_cones = nothing
    empty!(optimizer.constraint_sets)
    empty!(optimizer.lmi_id)
    empty!(optimizer.lmi_sets)
    empty!(optimizer.soc_id)
    optimizer.objective_constant = NaN
    return
end

# /!\ FIXME type piracy
function MOI.get(
    solver::SolverCore.AbstractOptimizationSolver,
    ::MOI.SolverName,
)
    return string(parentmodule(typeof(solver)))
end

function MOI.get(optimizer::Optimizer, attr::MOI.SolverName)
    if isnothing(optimizer.solver)
        return "LowRankOpt with no solver loaded yet"
    else
        return MOI.get(optimizer.solver, attr)
    end
end

# MOI.RawOptimizerAttribute

function MOI.supports(::Optimizer, param::MOI.RawOptimizerAttribute)
    return true
end

function MOI.set(optimizer::Optimizer, param::MOI.RawOptimizerAttribute, value)
    if !isempty(optimizer.constraint_sets)
        options = merge(optimizer.options, Dict(param.name => value))
        solver = cone_solver(get(options, "solver", nothing), options)
        for S in optimizer.constraint_sets
            if !support_cone(solver, S)
                throw(
                    MOI.SetAttributeNotAllowed(
                        param,
                        "The copied model contains $S constraints. Select the solver configuration before copying so MOI can bridge them.",
                    ),
                )
            end
        end
    end
    optimizer.options[param.name] = value
    if param.name in SOLVER_OPTIONS
        # These are given to the constructor so the solver has to be rebuilt
        optimizer.solver = nothing
    end
    return
end

function MOI.get(optimizer::Optimizer, param::MOI.RawOptimizerAttribute)
    return optimizer.options[param.name]
end

# MaxRank

MOI.supports(::Optimizer, ::MaxRank) = true

function MOI.set(optimizer::Optimizer, ::MaxRank, value)
    MOI.set(optimizer, MOI.RawOptimizerAttribute("maxrank"), value)
    return
end

function MOI.get(optimizer::Optimizer, ::MaxRank)
    return get(optimizer.options, "maxrank", default_maxrank)
end

# MOI.Silent

MOI.supports(::Optimizer, ::MOI.Silent) = true

function MOI.set(optimizer::Optimizer, ::MOI.Silent, value::Bool)
    optimizer.silent = value
    return
end

MOI.get(optimizer::Optimizer, ::MOI.Silent) = optimizer.silent

# MOI.supports

function MOI.supports(
    ::Optimizer,
    ::Union{
        MOI.ObjectiveSense,
        MOI.ObjectiveFunction{MOI.ScalarAffineFunction{T}},
    },
) where {T}
    return true
end

const SOC = Union{MOI.SecondOrderCone,MOI.RotatedSecondOrderCone}
const SUPPORTED_CONES = Union{NNG,ZRO,PSD,LOW,SOC}

"""
    support_cone(solver, S)

Return whether the solver accepts vector affine constraints in the MOI set
type `S`. Solvers accept nonnegative and PSD blocks by default. Opt into
equality blocks by defining `support_cone(::Type{MySolver}, ::Type{MOI.Zeros})`.
"""
support_cone(solver, S) = S <: Union{NNG,PSD,LOW}

"""
    cone_solver(solver, options)

Return the solver or component whose type determines cone support. The
default returns the solver constructor. A configurable solver can select
its component using its raw optimizer attributes before MOI chooses bridges.
"""
cone_solver(solver, options) = solver

function MOI.supports_constraint(
    optimizer::Optimizer{T},
    ::Type{VAF{T}},
    S::Type{<:SUPPORTED_CONES},
) where {T}
    options = optimizer.options
    return support_cone(
        cone_solver(get(options, "solver", nothing), options),
        S,
    )
end

const SOLVER_OPTIONS =
    ["solver", "sub_solver", "ranks", "maxrank", "square_scalars"]

# Options consumed while building the `Model` in `copy_to`; they must not be
# forwarded to the solver constructor nor to `solve!`.
const MODEL_OPTIONS = ["detect_rank_one", "detect_one_hot", "dense_condition"]

function _build_solver!(dest::Optimizer)
    options = Dict{Symbol,Any}(
        Symbol(key) => dest.options[key] for key in keys(dest.options) if
        key in SOLVER_OPTIONS && key != "solver"
    )
    if haskey(dest.options, "dense_condition")
        options[:dense_condition] = dest.options["dense_condition"]
    end
    dest.solver = dest.options["solver"](dest.model; options...)
    return
end

function MOI.optimize!(model::Optimizer)
    if isnothing(model.solver)
        _build_solver!(model)
    end
    options = Dict{Symbol,Any}(
        Symbol(key) => model.options[key] for key in keys(model.options) if
        !(key in SOLVER_OPTIONS) && !(key in MODEL_OPTIONS)
    )
    if model.silent
        options[:verbose] = 0
    end
    SolverCore.solve!(model.solver, model.model; options...)
    return
end

mutable struct _MatrixBuilder{T}
    I::Vector{Int}
    J::Vector{Int}
    V::Vector{T}
    d::Int64
    # TODO If both sparse and dense are added, we should keep them separate from each other
    fact::Union{Nothing,Factorization{T}}
    function _MatrixBuilder{T}(d) where {T}
        return new{T}(Int[], Int[], T[], d, nothing)
    end
end

function _instantiate(A::_MatrixBuilder{T}) where {T}
    if isnothing(A.fact)
        if isempty(A.I)
            return FillArrays.Zeros{T}(A.d, A.d)
        end
        return SparseArrays.sparse(A.I, A.J, A.V, A.d, A.d)
    else
        @assert isempty(A.I) # error("Sum of sparse and low-rank is not supported yet")
        return A.fact
    end
end

function _matrix_builder!(
    blocks::Vector{Dict{Int,_MatrixBuilder{T}}},
    i,
    j,
    d,
) where {T}
    return get!(blocks[i], j) do
        return _MatrixBuilder{T}(d)
    end
end

function _coefficient_component(
    ::Type{M},
    entries,
    n,
    msizes,
) where {M<:AbstractMatrix}
    # The entries are sorted by block then by variable.
    ids = unique(first(entry) for entry in entries)
    T = eltype(M)
    rowval = [Int[] for _ in ids]
    nzval = [M[] for _ in ids]
    for (i, j, matrix) in entries
        slot = searchsortedfirst(ids, i)
        push!(rowval[slot], j)
        push!(nzval[slot], matrix::M)
    end
    values = SparseBlockCoefficients(
        rowval,
        nzval,
        _ZerosMatrix{T}[
            FillArrays.Zeros{T}(Int(msizes[i]), Int(msizes[i])) for i in ids
        ],
        Int(n),
    )
    return BlockColumns(ids, values, length(msizes))
end

# Build homogeneous block columns directly from present MOI coefficients.
# Missing variables need no matrix builder or per-entry zero matrix.
function _coefficient_data(
    blocks::Vector{Dict{Int,_MatrixBuilder{T}}},
    msizes,
    n,
) where {T}
    costs = AbstractMatrix{T}[]
    types = DataType[]
    entries = Dict{DataType,Vector{Tuple{Int,Int,AbstractMatrix{T}}}}()
    for (i, builders) in enumerate(blocks)
        constant = get(builders, 1, nothing)
        push!(
            costs,
            isnothing(constant) ? FillArrays.Zeros{T}(msizes[i], msizes[i]) :
            _instantiate(constant),
        )
        # Visit the variables in increasing order so that the entries are
        # sorted by block then by variable, as needed by
        # `_coefficient_component`. This also allocates the matrices in the
        # order in which the products visit them.
        for j in sort!(collect(keys(builders)))
            if j == 1
                continue
            end
            matrix = _instantiate(builders[j])
            if _matrix_iszero(matrix)
                continue
            end
            M = typeof(matrix)
            if !haskey(entries, M)
                push!(types, M)
                entries[M] = Tuple{Int,Int,AbstractMatrix{T}}[]
            end
            push!(entries[M], (i, j-1, matrix))
        end
    end
    if isempty(costs)
        typed_costs = _ZerosMatrix{T}[]
    else
        typed_costs = convert(Vector{Union{unique(typeof.(costs))...}}, costs)
    end
    components =
        Tuple(_coefficient_component(M, entries[M], n, msizes) for M in types)
    return typed_costs, components
end

function __add!(A::_MatrixBuilder, i, j, v)
    push!(A.I, i)
    push!(A.J, j)
    push!(A.V, v)
    return
end

function _add!(A::_MatrixBuilder, i, j, v)
    __add!(A, i, j, v)
    if i != j
        __add!(A, j, i, v)
    end
    return
end

function _add!(A::_MatrixBuilder, f::Factorization)
    if isnothing(A.fact)
        A.fact = f
    else
        A.fact = _add_by_cat(A.fact, f)
    end
    return
end

_scale(coef, scaling::AbstractArray{<:Any,0}) = coef * scaling[]
_scale(coef, scaling::AbstractVector) = coef * scaling

function _add!(A::_MatrixBuilder, row, coef, ::PSD)
    return _add!(A, MOI.Utilities.inverse_trimap(row)..., coef)
end

function _add!(
    A::_MatrixBuilder,
    row,
    coef,
    set::LinearCombinationInSet{W},
) where {W}
    if row > length(set.vectors)
        @assert W == WITH_SET
        _add!(A, row - length(set.vectors), coef, set.set)
    else
        if iszero(coef)
            return
        end
        vectorized = set.vectors[row]::TriangleVectorization
        matrix = vectorized.matrix
        if !isone(coef)
            matrix = Factorization(matrix.factor, _scale(coef, matrix.scaling))
        end
        _add!(A, matrix)
    end
end

function _add_constraints(
    ::Optimizer{T},
    _,
    _,
    _,
    ::Type{VAF{T}},
    ::Type{<:Union{NNG,ZRO,SOC}},
) where {T}
    return
end

# Whether `set` is a PSD cone and each variable of `func` appears in only
# one entry of the matrix and this entry is on the diagonal.
function _is_one_hot(func::VAF, set)
    if !(set isa PSD)
        return false
    end
    rows = Set{MOI.VariableIndex}()
    for term in func.terms
        i, j = MOI.Utilities.inverse_trimap(term.output_index)
        if i != j || term.scalar_term.variable in rows
            return false
        end
        push!(rows, term.scalar_term.variable)
    end
    return true
end

# Adds the same `one_hot` factorization as the one of a
# `LinearCombinationInSet` constraint with explicit one-hot structure.
function _add_one_hot!(A::_MatrixBuilder{T}, row, coef, ::PSD) where {T}
    i, _ = MOI.Utilities.inverse_trimap(row)
    return _add!(A, Factorization(one_hot(T, i, A.d), coef))
end

# Replaces the sparse matrix of `A` by a rank-one `Factorization` if it is
# rank one. The matrices given as factorizations already have an explicit
# structure so they are not modified.
function _detect_rank_one!(A::_MatrixBuilder)
    if !isnothing(A.fact) || isempty(A.I)
        return
    end
    f = rank_one(_instantiate(A))
    if !isnothing(f)
        empty!(A.I)
        empty!(A.J)
        empty!(A.V)
        A.fact = f
    end
    return
end

function _add_constraints(
    dest::Optimizer{T},
    src,
    A,
    msizes,
    ::Type{VAF{T}},
    ::Type{S},
) where {T,S}
    for ci in MOI.get(src, MOI.ListOfConstraintIndices{VAF{T},S}())
        # No need to map with `index_map` since we have the same indices thanks to
        # the `MatrixOfConstraints`
        func = MOI.get(src, MOI.CanonicalConstraintFunction(), ci)
        set = MOI.get(src, MOI.ConstraintSet(), ci)
        d = MOI.side_dimension(set)
        push!(msizes, d)
        lmi_id = length(msizes)
        dest.lmi_id[ci] = lmi_id
        if set isa LOW
            dest.lmi_sets[ci] = set
        end
        A[lmi_id] = Dict{Int,_MatrixBuilder{T}}()
        for row in eachindex(func.constants)
            if !iszero(func.constants[row])
                _add!(
                    _matrix_builder!(A, lmi_id, 1, d),
                    row,
                    func.constants[row],
                    set,
                )
            end
        end
        # If the structure is one-hot, we treat the constraint as if it was
        # given explicitly as `LinearCombinationInSet` with `one_hot`
        # factors, see the "Explicit structure" section of the docstring of
        # `one_hot`.
        one_hot =
            get(dest.options, "detect_one_hot", true) && _is_one_hot(func, set)
        for term in func.terms
            scalar = term.scalar_term
            col = 1 + scalar.variable.value
            row, coef = term.output_index, -scalar.coefficient
            if one_hot
                _add_one_hot!(
                    _matrix_builder!(A, lmi_id, col, d),
                    row,
                    coef,
                    set,
                )
            else
                _add!(_matrix_builder!(A, lmi_id, col, d), row, coef, set)
            end
        end
        # Same as for `one_hot`, the rank-one structure is then the same as
        # if the matrices were given as rank-one factorizations, see the
        # "Explicit structure" section of the docstring of `one_hot`.
        if !one_hot && get(dest.options, "detect_rank_one", true)
            for (col, builder) in A[lmi_id]
                if col != 1
                    _detect_rank_one!(builder)
                end
            end
        end
    end
    return
end

function _nlmi(src, ::Type{F}, ::Type{S}) where {F,S}
    if !(S <: Union{PSD,LOW})
        return 0
    else
        return MOI.get(src, MOI.NumberOfConstraints{F,S}())
    end
end

function MOI.copy_to(
    dest::Optimizer{T},
    src::MOI.Utilities.UniversalFallback{OptimizerCache{T}},
) where {T}
    MOI.empty!(dest)
    Cd_lin = src.model.constraints
    SM = SparseArrays.SparseMatrixCSC{T,Int64}
    C_lin = convert(SM, Cd_lin.coefficients)
    C_lin = -convert(SM, C_lin')
    n_ineq = MOI.Utilities.num_rows(Cd_lin.sets, NNG)
    eq = (n_ineq+1):size(C_lin, 2)
    C_eq = C_lin[:, eq]
    if !isempty(eq)
        C_lin = C_lin[:, 1:n_ineq]
    end
    n = MOI.get(src, MOI.NumberOfVariables())
    constraint_types = MOI.get(src, MOI.ListOfConstraintTypesPresent())
    nlmi = sum(constraint_types; init = 0) do (F, S)
        return _nlmi(src, F, S)
    end
    A = Vector{Dict{Int,_MatrixBuilder{T}}}(undef, nlmi)
    empty!(dest.lmi_id)
    msizes = Int64[]
    for (F, S) in constraint_types
        if !MOI.supports_constraint(dest, F, S)
            throw(MOI.UnsupportedConstraint{F,S}())
        end
        _add_constraints(dest, src, A, msizes, F, S)
    end
    dest.max_sense = MOI.get(src, MOI.ObjectiveSense()) == MOI.MAX_SENSE
    obj = MOI.get(src, MOI.ObjectiveFunction{MOI.ScalarAffineFunction{T}}())
    dest.objective_constant = MOI.constant(obj)
    b0 = zeros(T, n)
    for term in obj.terms
        b0[term.variable.value] += term.coefficient
    end
    b = dest.max_sense ? b0 : -b0

    costs, coefficients = _coefficient_data(A, msizes, n)
    dest.model = Model(
        costs,
        coefficients,
        b,
        SparseArrays.sparsevec(view(Cd_lin.constants, 1:n_ineq)),
        C_lin,
        msizes;
        d_eq = SparseArrays.sparsevec(view(Cd_lin.constants, eq)),
        C_eq,
        objective_constant = dest.max_sense ? -dest.objective_constant :
                             dest.objective_constant,
    )
    _copy_soc_constraints!(dest, src)
    # FIXME this does not work if one of `MODEL_OPTIONS` is changed between `MOI.copy_to` and `MOI.optimize!`
    dest.lin_cones = deepcopy(Cd_lin.sets)
    append!(dest.constraint_sets, S for (_, S) in constraint_types)
    _build_solver!(dest)
    index_map = MOI.Utilities.identity_index_map(src)
    vis_src = MOI.get(src, MOI.ListOfVariableIndices())
    # Just to throw a nice error saying we don't support such attributes
    # Filter them out since we already took care of them
    no_obj = MOI.Utilities.ModelFilter(
        attr -> !(
            attr isa MOI.ObjectiveFunction || attr isa MOI.ObjectiveSense
        ),
        src,
    )
    # We error for the rest, except the starting values which are set in `dest.model`
    MOI.Utilities.pass_attributes(dest, no_obj, index_map)
    MOI.Utilities.pass_attributes(dest, src, index_map, vis_src)
    for (F, S) in constraint_types
        cis_src = MOI.get(src, MOI.ListOfConstraintIndices{F,S}())
        MOI.Utilities.pass_attributes(dest, src, index_map, cis_src)
    end
    return index_map
end

function MOI.copy_to(dest::Optimizer{T}, src::MOI.ModelLike) where {T}
    cache = MOI.Utilities.UniversalFallback(OptimizerCache{T}())
    index_map = MOI.copy_to(cache, src)
    MOI.copy_to(dest, cache)
    return index_map
end

# Starting values
#
# They are set in `meta.x0`, `meta.y0` and `slack_start` of the model. As the values
# that are not given are zero there, `nothing` is zero as well.

function MOI.supports(
    ::Optimizer,
    ::MOI.VariablePrimalStart,
    ::Type{MOI.VariableIndex},
)
    return true
end

function MOI.set(
    optimizer::Optimizer{T},
    ::MOI.VariablePrimalStart,
    vi::MOI.VariableIndex,
    value::Union{Nothing,Real},
) where {T}
    optimizer.model.meta.x0[vi.value] = something(value, zero(T))
    return
end

# The dual of `LinearCombinationInSet{WITHOUT_SET}` does not determine the matrix
const _WITH_DUAL_START = Union{NNG,ZRO,PSD,LOW{WITH_SET},SOC}

function MOI.supports(
    ::Optimizer{T},
    ::MOI.ConstraintDualStart,
    ::Type{MOI.ConstraintIndex{VAF{T},S}},
) where {T,S<:_WITH_DUAL_START}
    return true
end

# The value of the constraint gives the one of the cone
function MOI.supports(
    ::Optimizer{T},
    ::MOI.ConstraintPrimalStart,
    ::Type{MOI.ConstraintIndex{VAF{T},S}},
) where {T,S<:SUPPORTED_CONES}
    return true
end

# The multipliers are minus the dual
function MOI.set(
    optimizer::Optimizer{T},
    ::MOI.ConstraintDualStart,
    ci::MOI.ConstraintIndex{VAF{T},<:_WITH_DUAL_START},
    value::Union{Nothing,AbstractVector},
) where {T}
    start = _cone_start(optimizer, optimizer.model.meta.y0, ci)
    _set_start!(start, isnothing(value) ? value : -value)
    return
end

function MOI.set(
    optimizer::Optimizer{T},
    ::MOI.ConstraintPrimalStart,
    ci::MOI.ConstraintIndex{VAF{T},S},
    value::Union{Nothing,AbstractVector},
) where {T,S<:SUPPORTED_CONES}
    if S <: LOW && !isnothing(value)
        value = _cone_value(optimizer.lmi_sets[ci], value)
    end
    _set_start!(_cone_start(optimizer, optimizer.model.slack_start, ci), value)
    return
end

# Triangle of the matrix `∑ value[i] * set.vectors[i]`, plus the one at the end of
# `value` with `WITH_SET`
function _cone_value(set::LOW{W}, value) where {W}
    n = length(set.vectors)
    if W == WITH_SET
        triangle = value[(n+1):end]
    else
        triangle = zeros(eltype(value), MOI.dimension(set.set))
    end
    for i in 1:n
        triangle .+= value[i] .* set.vectors[i]
    end
    return triangle
end

# View of the part of `x` corresponding to the constraint
function _cone_start(
    optimizer,
    x,
    ci::MOI.ConstraintIndex{<:VAF,<:Union{NNG,ZRO}},
)
    return view(x, MOI.Utilities.rows(optimizer.lin_cones, ci))
end

function _cone_start(optimizer, x, ci::MOI.ConstraintIndex{<:VAF,<:SOC})
    cones = VectorizedConeVector(x, optimizer.model.dim)
    return cones[SOCIndex(optimizer.soc_id[ci])]
end

function _cone_start(
    optimizer,
    x,
    ci::MOI.ConstraintIndex{<:VAF,<:Union{PSD,LOW}},
)
    cones = VectorizedConeVector(x, optimizer.model.dim)
    return cones[MatrixIndex(optimizer.lmi_id[ci])]
end

function _set_start!(start::AbstractArray, ::Nothing)
    fill!(start, 0)
    return
end

function _set_start!(start::AbstractVector, value::AbstractVector)
    copyto!(start, value)
    return
end

# With `LinearCombinationInSet{WITH_SET}`, the triangle is at the end
function _set_start!(start::AbstractMatrix, value::AbstractVector)
    offset = length(value) - MOI.dimension(PSD(size(start, 1)))
    for j in axes(start, 2), i in 1:j
        offset += 1
        start[i, j] = start[j, i] = value[offset]
    end
    return
end

function MOI.get(optimizer::Optimizer, ::MOI.SolveTimeSec)
    return optimizer.solver.stats.elapsed_time
end

function MOI.get(optimizer::Optimizer, ::MOI.BarrierIterations)
    return Int64(optimizer.solver.stats.iter)
end

function MOI.get(optimizer::Optimizer, ::MOI.RawStatusString)
    return SolverCore.STATUSES[optimizer.solver.stats.status]
end

struct RawStatus <: MOI.AbstractModelAttribute
    name::Symbol
end

MOI.is_set_by_optimize(::RawStatus) = true

function MOI.get(optimizer::Optimizer, attr::RawStatus)
    return getfield(optimizer.solver.stats, attr.name)
end

# From the point of view of the solver, only a local solution is found.
# However, this this is a convex problem, this is actually a global minimum!
# We define this function instead of hard-coding `MOI.OPTIMAL` so that
# `BurerMonteiro` can override it since it is solving a non-convex formulation.
struct ConvexTerminationStatus <: MOI.AbstractModelAttribute end
MOI.is_set_by_optimize(::ConvexTerminationStatus) = true

function MOI.get(
    solver::SolverCore.AbstractOptimizationSolver,
    ::ConvexTerminationStatus,
)
    status = NLPModelsJuMP.TERMINATION_STATUS[solver.stats.status]
    if status == MOI.LOCALLY_SOLVED
        status = MOI.OPTIMAL
    elseif status == MOI.LOCALLY_INFEASIBLE
        status = MOI.INFEASIBLE
    elseif status == MOI.NORM_LIMIT
        status = MOI.DUAL_INFEASIBLE
    end
    return status
end

function MOI.get(optimizer::Optimizer, attr::ConvexTerminationStatus)
    if isnothing(optimizer.solver)
        return MOI.OPTIMIZE_NOT_CALLED
    end
    return MOI.get(optimizer.solver, attr)
end

function MOI.get(optimizer::Optimizer, ::MOI.TerminationStatus)
    return MOI.get(optimizer, ConvexTerminationStatus())
end

function MOI.get(model::Optimizer, ::MOI.ResultCount)
    if MOI.get(model, MOI.TerminationStatus()) == MOI.OPTIMIZE_NOT_CALLED
        return 0
    else
        return 1
    end
end

function MOI.get(optimizer::Optimizer, attr::MOI.PrimalStatus)
    if attr.result_index > MOI.get(optimizer, MOI.ResultCount())
        return MOI.NO_SOLUTION
    elseif get(
        optimizer.solver.stats.solver_specific,
        :primal_certificate,
        false,
    )
        return MOI.INFEASIBILITY_CERTIFICATE
    elseif MOI.get(optimizer, MOI.TerminationStatus()) in
           [MOI.OPTIMAL, MOI.LOCALLY_SOLVED]
        return MOI.FEASIBLE_POINT
    elseif MOI.get(optimizer, MOI.TerminationStatus()) in
           [MOI.INFEASIBLE, MOI.LOCALLY_INFEASIBLE]
        return MOI.INFEASIBLE_POINT
    else
        # TODO
        return MOI.UNKNOWN_RESULT_STATUS
    end
end

function MOI.get(optimizer::Optimizer{T}, attr::MOI.ObjectiveValue) where {T}
    MOI.check_result_index_bounds(optimizer, attr)
    val = NLPModels.obj(
        optimizer.model,
        MOI.get(optimizer.solver, PrimalSolution()),
    )
    if get(optimizer.solver.stats.solver_specific, :primal_certificate, false)
        val -= optimizer.model.objective_constant
    end
    return optimizer.max_sense ? -val : val
end

function MOI.get(
    optimizer::Optimizer,
    attr::MOI.VariablePrimal,
    vi::MOI.VariableIndex,
)
    MOI.check_result_index_bounds(optimizer, attr)
    return MOI.get(optimizer.solver, PrimalSolution())[vi.value]
end

function MOI.get(
    optimizer::Optimizer{T},
    attr::MOI.DualObjectiveValue,
) where {T}
    MOI.check_result_index_bounds(optimizer, attr)
    val = MOI.get(optimizer.solver, DualObjective())
    if !get(optimizer.solver.stats.solver_specific, :dual_certificate, false)
        val += optimizer.model.objective_constant
    end
    return optimizer.max_sense ? -val : val
end

function MOI.get(optimizer::Optimizer, attr::MOI.DualStatus)
    if attr.result_index > MOI.get(optimizer, MOI.ResultCount())
        return MOI.NO_SOLUTION
    elseif MOI.get(optimizer, MOI.TerminationStatus()) in
           [MOI.OPTIMAL, MOI.LOCALLY_SOLVED]
        return MOI.FEASIBLE_POINT
    elseif get(optimizer.solver.stats.solver_specific, :dual_certificate, false)
        return MOI.INFEASIBILITY_CERTIFICATE
    elseif MOI.get(optimizer, MOI.TerminationStatus()) == MOI.DUAL_INFEASIBLE
        return MOI.INFEASIBLE_POINT
    else
        # TODO
        return MOI.UNKNOWN_RESULT_STATUS
    end
end

struct PrimalSolution <: MOI.AbstractModelAttribute end
struct DualSolution <: MOI.AbstractModelAttribute end
struct DualObjective <: MOI.AbstractModelAttribute end
MOI.is_set_by_optimize(::PrimalSolution) = true
MOI.is_set_by_optimize(::DualSolution) = true
MOI.is_set_by_optimize(::DualObjective) = true
function MOI.get(
    optimizer::Optimizer,
    attr::Union{PrimalSolution,DualSolution,DualObjective},
)
    return MOI.get(optimizer.solver, attr)
end
function MOI.get(
    solver::SolverCore.AbstractOptimizationSolver,
    ::PrimalSolution,
)
    return solver.stats.solution
end
function MOI.get(solver::SolverCore.AbstractOptimizationSolver, ::DualObjective)
    return get(solver.stats.solver_specific, :dual_objective, NaN)
end

function MOI.get(
    optimizer::Optimizer{T},
    attr::MOI.ConstraintDual,
    ci::MOI.ConstraintIndex{VAF{T},PSD},
) where {T}
    MOI.check_result_index_bounds(optimizer, attr)
    lmi_id = optimizer.lmi_id[ci]
    sol = MOI.get(optimizer, DualSolution())
    return TriangleVectorization(sol[MatrixIndex(lmi_id)])
end

function MOI.get(
    optimizer::Optimizer{T},
    attr::MOI.ConstraintDual,
    ci::MOI.ConstraintIndex{VAF{T},S},
) where {T,S<:Union{NNG,ZRO}}
    MOI.check_result_index_bounds(optimizer, attr)
    rows = MOI.Utilities.rows(optimizer.lin_cones, ci)
    scalars = MOI.get(optimizer, DualSolution())[ScalarIndex]
    # With squared scalars, it is a `VectorLazyMap` which can only be indexed by
    # integers
    return [scalars[i] for i in rows]
end

"""
    MOI.get(solver, attr::Factor, i::Union{MatrixIndex,Type{ScalarIndex}})

Return the [`Factor`](@ref) of the `i`th positive semidefinite matrix or of all
the nonnegative scalars.
"""
function MOI.get(
    ::SolverCore.AbstractOptimizationSolver,
    attr::Factor,
    ::Union{MatrixIndex,Type{ScalarIndex}},
)
    msg = "The solver does not factorize this cone."
    return throw(MOI.GetAttributeNotAllowed(attr, msg))
end

function MOI.get(
    optimizer::Optimizer{T},
    attr::Factor,
    ci::MOI.ConstraintIndex{VAF{T},<:Union{PSD,LOW}},
) where {T}
    i = MatrixIndex(optimizer.lmi_id[ci])
    return MOI.get(optimizer.solver, attr, i)
end

function MOI.get(
    optimizer::Optimizer{T},
    attr::Factor,
    ci::MOI.ConstraintIndex{VAF{T},NNG},
) where {T}
    rows = MOI.Utilities.rows(optimizer.lin_cones, ci)
    return MOI.get(optimizer.solver, attr, ScalarIndex)[rows]
end

function _copy_soc_constraints!(dest::Optimizer{T}, src) where {T}
    rows, cols, values = Int[], Int[], T[]
    constants, dimensions, rotated = T[], Int[], Bool[]
    for S in (MOI.SecondOrderCone, MOI.RotatedSecondOrderCone),
        ci in MOI.get(src, MOI.ListOfConstraintIndices{VAF{T},S}())

        func = MOI.get(src, MOI.CanonicalConstraintFunction(), ci)
        offset = length(constants)
        push!(dimensions, length(func.constants))
        push!(rotated, S == MOI.RotatedSecondOrderCone)
        dest.soc_id[ci] = length(dimensions)
        append!(constants, func.constants)
        for term in func.terms
            push!(rows, offset + term.output_index)
            push!(cols, term.scalar_term.variable.value)
            push!(values, term.scalar_term.coefficient)
        end
    end
    if !isempty(dimensions)
        J = SparseArrays.sparse(
            rows,
            cols,
            values,
            length(constants),
            dest.model.meta.nvar,
        )
        append_second_order_constraints!(
            dest.model,
            J,
            constants,
            dimensions,
            rotated,
        )
    end
    return
end

function MOI.get(
    optimizer::Optimizer{T},
    attr::MOI.ConstraintDual,
    ci::MOI.ConstraintIndex{VAF{T},<:SOC},
) where {T}
    MOI.check_result_index_bounds(optimizer, attr)
    vector = MOI.get(optimizer, DualSolution())[SOCIndex(optimizer.soc_id[ci])]
    return collect(vector)
end
