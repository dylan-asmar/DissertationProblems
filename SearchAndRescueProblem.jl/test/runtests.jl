using Test
using POMDPs
using POMDPTools
using MOMDPs
using SearchAndRescueProblem
using LinearAlgebra
using Graphs
using MetaGraphs

@testset "SearchAndRescueProblem.jl" begin
    @testset "Types and Constructors" begin
        include("test_types.jl")
    end

    @testset "States" begin
        include("test_states.jl")
    end

    @testset "Actions" begin
        include("test_actions.jl")
    end

    @testset "Observations" begin
        include("test_observations.jl")
    end

    @testset "Rewards" begin
        include("test_rewards.jl")
    end

    @testset "Transitions" begin
        include("test_transitions.jl")
    end

    @testset "Integration Tests" begin
        include("test_integration.jl")
    end
end
