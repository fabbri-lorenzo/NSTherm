# Batched runs: parallel map over threads with per-item error capture.

"""
    BatchError(index, exception)

Placeholder returned by [`batch_map`](@ref) for an item whose evaluation threw.
"""
struct BatchError
    index::Int
    exception::Any
end
Base.show(io::IO, e::BatchError) = print(io, "BatchError(", e.index, ", ", typeof(e.exception), ")")

"""
    batch_map(f, xs; threads = true, catch_errors = true) -> Vector

`map(f, xs)` evaluated on all Julia threads (start Julia with `-t N` or
`JULIA_NUM_THREADS`); results keep the order of `xs`. With `catch_errors`, an
item that throws gives a [`BatchError`](@ref) instead of stopping the batch.
Thread-safe for NSTherm models: each item builds and solves its own problem.
"""
function batch_map(f, xs; threads::Bool = true, catch_errors::Bool = true)
    items = collect(xs)
    out = Vector{Any}(undef, length(items))
    g(i) = catch_errors ? (try f(items[i]) catch e; BatchError(i, e) end) : f(items[i])
    if threads && Threads.nthreads() > 1
        Threads.@threads :dynamic for i in eachindex(items)
            out[i] = g(i)
        end
    else
        for i in eachindex(items)
            out[i] = g(i)
        end
    end
    T = mapreduce(typeof, typejoin, out; init = Union{})
    return convert(Vector{T}, out)
end

"""
    batch_evolve(models; threads = true, kw...) -> Vector

[`evolve`](@ref) for every model of `models` in parallel; keywords are passed
to `evolve` (e.g. `ages_yr`, `energy_check = false`).
"""
batch_evolve(models; threads::Bool = true, kw...) = batch_map(m -> evolve(m; kw...), models; threads)
