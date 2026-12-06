@testset "grid" begin
    g = GRID
    @test ncells(g) == 120
    @test g.a_face[1] == 0 && issorted(g.a_face) && allunique(g.a_face)
    @test all(g.a_face[1:end-1] .< g.a_cell .< g.a_face[2:end])
    @test isapprox(sum(g.dV), g.V_face[end]; rtol = 1e-12)
    @test all(g.dV .> 0) && all(g.gface .> 0) && g.gsurf > 0

    # core cells first, then crust: no cell straddles the transition
    k = findlast(iscore, g.zones)
    @test all(iscore, g.zones[1:k]) && all(iscrust, g.zones[k+1:end])
    Pcc = crust_core_pressure(EOS)
    @test g.zones[k].P > Pcc > g.zones[k+1].P

    # outer boundary
    @test 1e10 < g.zones[end].rho < 1.5e10
    @test 0 < g.ephi_b < g.ephi_R < 1          # Φ increases outwards
    @test g.gs > 1e14

    @test_throws ArgumentError make_grid(STAR; rho_b = 1e20)
    @test_throws ArgumentError make_grid(STAR; rho_b = 1.0)
end
