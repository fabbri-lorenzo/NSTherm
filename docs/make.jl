# Build the HTML documentation (API reference from the docstrings):
#
#   julia --project=docs -e 'using Pkg; Pkg.develop(path = "."); Pkg.instantiate()'
#   julia --project=docs docs/make.jl
#
# The pages are written to docs/build/. In GitHub Actions (push to main or a
# tag) they are also deployed to the gh-pages branch of the repository.
using Documenter
using NSTherm

DocMeta.setdocmeta!(NSTherm, :DocTestSetup, :(using NSTherm); recursive = true)

# source links need a git remote; build without them in a plain folder
const IN_GIT = isdir(joinpath(@__DIR__, "..", ".git"))

makedocs(;
    sitename = "NSTherm",
    authors = "Lorenzo Fabbri",
    modules = [NSTherm],
    checkdocs = :exports,
    doctest = false,
    format = Documenter.HTML(; prettyurls = get(ENV, "CI", "false") == "true",
                             edit_link = nothing, size_threshold = 400_000),
    (IN_GIT ? (;) : (; remotes = nothing))...,
    pages = [
        "Home" => "index.md",
        "Equation of state, structure, grid" => "eos.md",
        "Microphysics" => "physics.md",
        "Axions" => "axions.md",
        "Solver and output" => "solver.md",
        "Inference" => "inference.md",
        "Utilities" => "utilities.md",
        "Internals" => "internals.md",
    ])

if get(ENV, "GITHUB_ACTIONS", "false") == "true" && haskey(ENV, "GITHUB_REPOSITORY")
    deploydocs(; repo = "github.com/$(ENV["GITHUB_REPOSITORY"]).git", devbranch = "main",
               push_preview = false)
end
