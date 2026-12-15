# Copyright (c) 2024: Benoît Legat and contributors
#
# Use of this source code is governed by an MIT-style license that can be found
# in the LICENSE.md file or at https://opensource.org/licenses/MIT.

using Test

# Loading JLArrays changes CPU copyto! allocations under coverage on Julia 1.10.
# Run the allocation tests before loading it.
array_tests = ("array_schur.jl", "array_workspace.jl")
for file in sort(readdir(@__DIR__); by = f -> f in array_tests)
    if isdir(joinpath(@__DIR__, file))
        include(joinpath(@__DIR__, file, "runtests.jl"))
    end
    if !endswith(file, ".jl") || file == "runtests.jl"
        continue
    end
    @testset "$(file)" begin
        include(joinpath(@__DIR__, file))
    end
end
