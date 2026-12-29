using Test
using DolphinSpeaker

@testset "using DolphinSpeaker loads" begin
    @test isdefined(DolphinSpeaker, :process_folder)
    @test isdefined(DolphinSpeaker, :run_contiguous_folders)
end
