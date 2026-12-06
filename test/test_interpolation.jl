@testset "Steffen interpolation" begin
    # exact for linear data
    x = collect(0.0:0.5:5.0)
    itp = SteffenInterpolant(x, 2 .* x .+ 1)
    q = 0:0.1:5
    @test maximum(abs.(itp.(q) .- (2 .* q .+ 1))) < 1e-12

    # monotone data: monotone interpolant, no overshoot, passes through nodes
    xs = [0.0, 1, 2, 3, 4, 5]
    ys = [0.0, 0, 1, 1, 1, 2]
    itp2 = SteffenInterpolant(xs, ys)
    v = itp2.(range(0, 5; length = 501))
    @test all(diff(v) .>= -1e-14)
    @test minimum(v) >= -1e-14 && maximum(v) <= 2 + 1e-14
    @test maximum(abs.(itp2.(xs) .- ys)) < 1e-14

    # C¹: derivative continuous at interior nodes
    for xi in xs[2:end-1]
        @test isapprox(derivative(itp2, xi - 1e-9), derivative(itp2, xi + 1e-9); atol = 1e-6)
    end

    # accuracy on a smooth monotone function
    xf = range(0, 2; length = 40)
    itp3 = SteffenInterpolant(xf, exp.(xf))
    qf = range(0, 2; length = 777)
    @test maximum(abs.(itp3.(qf) .- exp.(qf))) < 1e-4

    # dual numbers pass through
    @test isapprox(ForwardDiff.derivative(itp3, 1.0), exp(1.0); rtol = 1e-3)
    @test ForwardDiff.derivative(itp3, 1.0) ≈ derivative(itp3, 1.0)

    @test_throws ArgumentError SteffenInterpolant([0.0, 0.0, 1.0], [1.0, 2.0, 3.0])
end
