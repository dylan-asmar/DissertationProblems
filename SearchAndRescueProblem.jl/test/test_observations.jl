# Test observation-related functions

@testset "Observation Functions" begin
    @testset "Basic Observation Functions - No Ask" begin
        pomdp = SAR_MOMDP(
            map_str = """ooo
                         ooo
                         ooo""",
            robot_init_pos = 1,
            ask_allowed = false,
            adj_no_detection_prob = 0.1,
            same_cell_detection_prob = 0.9,
            fp_same = 0.0,
            fp_win_1 = 0.0
        )
        
        @testset "observations" begin
            obs_list = observations(pomdp)
            @test isa(obs_list, Vector{Int})
            @test length(obs_list) == 6  # No ask observations
            @test obs_list == [1, 2, 3, 4, 5, 6]
        end
        
        @testset "num_observations" begin
            @test SearchAndRescueProblem.num_observations(pomdp) == 6
        end
        
        @testset "obsindex" begin
            for o in 1:6
                @test obsindex(pomdp, o) == o
            end
            
            # Test invalid observation indices
            @test_throws ErrorException obsindex(pomdp, 0)
            @test_throws ErrorException obsindex(pomdp, 7)
            @test_throws ErrorException obsindex(pomdp, 13)
        end
    end
    
    @testset "Basic Observation Functions - With Ask" begin
        pomdp = SAR_MOMDP(
            map_str = """ooo
                         ooo
                         ooo""",
            robot_init_pos = 1,
            ask_allowed = true,
            adj_no_detection_prob = 0.1,
            same_cell_detection_prob = 0.9,
            fp_same = 0.0,
            fp_win_1 = 0.0
        )
        
        @testset "observations" begin
            obs_list = observations(pomdp)
            @test isa(obs_list, Vector{Int})
            @test length(obs_list) == 12  # With ask observations
            @test obs_list == [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]
        end
        
        @testset "num_observations" begin
            @test SearchAndRescueProblem.num_observations(pomdp) == 12
        end
        
        @testset "obsindex" begin
            for o in 1:12
                @test obsindex(pomdp, o) == o
            end
            
            # Test invalid observation indices
            @test_throws ErrorException obsindex(pomdp, 0)
            @test_throws ErrorException obsindex(pomdp, 13)
        end
    end
end

@testset "Observation Generation" begin
    @testset "Terminal State Observations" begin
        pomdp = SAR_MOMDP(ask_allowed = false)
        
        # Terminal state should always give observation 1
        terminal_state = (SAR_XState(0, 0), SAR_YState(1, 1.0))
        
        for action in 1:6
            obs_dist = observation(pomdp, action, terminal_state)
            @test isa(obs_dist, SparseCat)
            @test obs_dist.vals == [1]
            @test obs_dist.probs == [1.0]
        end
    end
    
    @testset "Same Cell Detection" begin
        pomdp = SAR_MOMDP(
            map_str = """ooo
                         ooo
                         ooo""",
            robot_init_pos = 1,
            same_cell_detection_prob = 0.8,
            adj_no_detection_prob = 0.0,
            fp_same = 0.0,
            fp_win_1 = 0.0
        )
        
        # Robot and target in same position
        same_pos_state = (SAR_XState(5, 10), SAR_YState(5, 1.0))  # Both at position 5
        
        for action in 1:6
            obs_dist = observation(pomdp, action, same_pos_state)
            @test isa(obs_dist, SparseCat)
            
            # Should give observation 1 (not detected) or 2 (same cell)
            @test all(o ∈ [1, 2] for o in obs_dist.vals)
            
            # Probabilities should sum to 1
            @test isapprox(sum(obs_dist.probs), 1.0, atol=1e-6)
            
            # Should include observation 2 with probability same_cell_detection_prob
            obs_2_idx = findfirst(obs_dist.vals .== 2)
            if obs_2_idx !== nothing
                @test isapprox(obs_dist.probs[obs_2_idx], pomdp.same_cell_detection_prob, atol=1e-6)
            end
        end
    end
    
    @testset "Adjacent Cell Detection" begin
        pomdp = SAR_MOMDP(
            map_str = """ooo
                         ooo
                         ooo""",
            robot_init_pos = 1,
            adj_no_detection_prob = 0.2,
            same_cell_detection_prob = 1.0,
            fp_same = 0.0,
            fp_win_1 = 0.0
        )
        
        # Find two adjacent positions
        robot_pos = 5  # Center position
        adjacent_positions = collect(neighbors(pomdp.mg, robot_pos))
        
        if !isempty(adjacent_positions)
            target_pos = adjacent_positions[1]
            adjacent_state = (SAR_XState(robot_pos, 10), SAR_YState(target_pos, 1.0))
            
            for action in 1:6
                obs_dist = observation(pomdp, action, adjacent_state)
                @test isa(obs_dist, SparseCat)
                
                # Should give observations 1, 3, 4, 5, or 6 (directional + no detection)
                @test all(o ∈ [1, 3, 4, 5, 6] for o in obs_dist.vals)
                
                # Probabilities should sum to 1
                @test isapprox(sum(obs_dist.probs), 1.0, atol=1e-6)
            end
        end
    end
    
    @testset "Far Away Detection" begin
        pomdp = SAR_MOMDP(
            map_str = """ooooo
                         ooooo
                         ooooo
                         ooooo
                         ooooo""",
            robot_init_pos = 1,
            adj_no_detection_prob = 0.1,
            fp_same = 0.0,
            fp_win_1 = 0.0
        )
        
        # Robot and target far apart
        far_state = (SAR_XState(1, 10), SAR_YState(25, 1.0))  # Corners of 5x5 grid
        
        for action in 1:6
            obs_dist = observation(pomdp, action, far_state)
            @test isa(obs_dist, SparseCat)
            
            # Should only give observation 1 (not detected)
            @test obs_dist.vals == [1]
            @test obs_dist.probs == [1.0]
        end
    end
    
    
    # Now with false positives
    @testset "Same Cell Detection w FP" begin
        pomdp = SAR_MOMDP(
            map_str = """ooo
                         ooo
                         ooo""",
            robot_init_pos = 1,
            same_cell_detection_prob = 0.6,
            adj_no_detection_prob = 0.7,
            fp_same = 0.02,
            fp_win_1 = 0.05
        )
        
        # Robot and target in same position
        same_pos_state = (SAR_XState(5, 10), SAR_YState(5, 1.0))  # Both at position 5
        same_pos_state_corner = (SAR_XState(1, 10), SAR_YState(1, 1.0))  # Both at position 1
        
        for action in 1:6
            obs_dist = observation(pomdp, action, same_pos_state)
            @test isa(obs_dist, SparseCat)
            
            # Should give observation 1 (not detected) or 2 (same cell), or 3-6 (false positives)
            @test all(o ∈ [1, 2, 3, 4, 5, 6] for o in obs_dist.vals)
            
            # Probabilities should sum to 1
            @test isapprox(sum(obs_dist.probs), 1.0, atol=1e-6)
            
            # Should include observation 2 with probability same_cell_detection_prob
            obs_2_idx = findfirst(obs_dist.vals .== 2)
            @test !isnothing(obs_2_idx)
            @test isapprox(obs_dist.probs[obs_2_idx], pomdp.same_cell_detection_prob, atol=1e-6)
            
            # Should include observation 3-6 with probability fp_win_1 / 4
            for o in 3:6
                obs_idx = findfirst(obs_dist.vals .== o)
                @test !isnothing(obs_idx)
                @test isapprox(obs_dist.probs[obs_idx], pomdp.fp_win_1 / 4, atol=1e-6)
            end
            
            # Should include observation 1 with probability 1.0 - same_cell_detection_prob - fp_win_1
            obs_1_idx = findfirst(obs_dist.vals .== 1)
            @test !isnothing(obs_1_idx)
            @test isapprox(obs_dist.probs[obs_1_idx], 1.0 - pomdp.same_cell_detection_prob - pomdp.fp_win_1, atol=1e-6)
            
            
            # Similar but at corner
            obs_dist = observation(pomdp, action, same_pos_state_corner)
            @test isa(obs_dist, SparseCat)
            @test all(o ∈ [1, 2, 4, 5] for o in obs_dist.vals)
            @test isapprox(sum(obs_dist.probs), 1.0, atol=1e-6)
            
            # Same should still be same_cell_detection_prob
            obs_2_idx = findfirst(obs_dist.vals .== 2)
            @test !isnothing(obs_2_idx)
            @test isapprox(obs_dist.probs[obs_2_idx], pomdp.same_cell_detection_prob, atol=1e-6)

            # 4 and 5 should be fp_win_1 / 2
            for o in 4:5
                obs_idx = findfirst(obs_dist.vals .== o)
                @test !isnothing(obs_idx)
                @test isapprox(obs_dist.probs[obs_idx], pomdp.fp_win_1 / 2, atol=1e-6)
            end

            # 1 should be 1.0 - same_cell_detection_prob - fp_win_1
            obs_1_idx = findfirst(obs_dist.vals .== 1)
            @test !isnothing(obs_1_idx)
            @test isapprox(obs_dist.probs[obs_1_idx], 1.0 - pomdp.same_cell_detection_prob - pomdp.fp_win_1, atol=1e-6)
        end
    end
    
    @testset "Adjacent Cell Detection w FP" begin
        pomdp = SAR_MOMDP(
            map_str = """ooo
                         ooo
                         ooo""",
            robot_init_pos = 1,
            same_cell_detection_prob = 0.6,
            adj_no_detection_prob = 0.7,
            fp_same = 0.02,
            fp_win_1 = 0.05
        )
        
        robot_pos = 5  # Center position
        target_pos = 6 # To the east
        
        adjacent_state = (SAR_XState(robot_pos, 10), SAR_YState(target_pos, 1.0))
        
        for action in 1:6
            obs_dist = observation(pomdp, action, adjacent_state)
            @test isa(obs_dist, SparseCat)
            
            # Should give observations 1, 2, 3, 4, 5 
            @test all(o ∈ [1, 2, 3, 4, 5] for o in obs_dist.vals)
            
            # Probabilities should sum to 1
            @test isapprox(sum(obs_dist.probs), 1.0, atol=1e-6)
            
            # Same cell should be fp_same
            obs_2_idx = findfirst(obs_dist.vals .== 2)
            @test isapprox(obs_dist.probs[obs_2_idx], pomdp.fp_same, atol=1e-6)

            # 4 should be (1 - adj_no_detection_prob) * 0.5
            obs_4_idx = findfirst(obs_dist.vals .== 4)
            @test isapprox(obs_dist.probs[obs_4_idx], (1.0 - pomdp.adj_no_detection_prob) * 0.5, atol=1e-6)

            # 3 should be (1 - adj_no_detection_prob) * 0.25
            obs_3_idx = findfirst(obs_dist.vals .== 3)
            @test isapprox(obs_dist.probs[obs_3_idx], (1.0 - pomdp.adj_no_detection_prob) * 0.25, atol=1e-6)

            obs_5_idx = findfirst(obs_dist.vals .== 5)
            @test isapprox(obs_dist.probs[obs_5_idx], (1.0 - pomdp.adj_no_detection_prob) * 0.25, atol=1e-6)
            
            # 1 should be 1.0 - fp_same - (1 - adj_no_detection_prob)
            obs_1_idx = findfirst(obs_dist.vals .== 1)
            @test isapprox(obs_dist.probs[obs_1_idx], 1.0 - pomdp.fp_same - (1.0 - pomdp.adj_no_detection_prob), atol=1e-6)
        end
        
        # Now test with robot in corner
        robot_pos = 1 # top left 
        target_pos = 4 # to south
        
        adjacent_state = (SAR_XState(robot_pos, 10), SAR_YState(target_pos, 1.0))
        
        for action in 1:6
           obs_dist = observation(pomdp, action, adjacent_state)
           @test isa(obs_dist, SparseCat)
           @test all(o ∈ [1, 2, 4, 5] for o in obs_dist.vals)
           @test isapprox(sum(obs_dist.probs), 1.0, atol=1e-6)

           # Same cell should be fp_same
           obs_2_idx = findfirst(obs_dist.vals .== 2)
           @test isapprox(obs_dist.probs[obs_2_idx], pomdp.fp_same, atol=1e-6)
           
           # 5 should be (1 - adj_no_detection_prob) * 0.5
           obs_5_idx = findfirst(obs_dist.vals .== 5)
           @test isapprox(obs_dist.probs[obs_5_idx], (1.0 - pomdp.adj_no_detection_prob) * 0.5, atol=1e-6)

           # 4 should be (1 - adj_no_detection_prob) * 0.25
           obs_4_idx = findfirst(obs_dist.vals .== 4)
           @test isapprox(obs_dist.probs[obs_4_idx], (1.0 - pomdp.adj_no_detection_prob) * 0.25, atol=1e-6)
           
           # 1 should be 1.0 - fp_same - (1 - adj_no_detection_prob) * 0.75
           obs_1_idx = findfirst(obs_dist.vals .== 1)
           @test isapprox(obs_dist.probs[obs_1_idx], 1.0 - pomdp.fp_same - (1.0 - pomdp.adj_no_detection_prob) * 0.75, atol=1e-6)
        end
        
    end
    
    @testset "Far Away Detection w FP" begin
        pomdp = SAR_MOMDP(
            map_str = """ooooo
                         ooooo
                         ooooo
                         ooooo
                         ooooo""",
            robot_init_pos = 1,
            same_cell_detection_prob = 0.6,
            adj_no_detection_prob = 0.7,
            fp_same = 0.02,
            fp_win_1 = 0.05
        )
        
        robot_pos = 7
        target_pos = 25
        far_state = (SAR_XState(robot_pos, 10), SAR_YState(target_pos, 1.0))  
        
        for action in 1:6
            obs_dist = observation(pomdp, action, far_state)
            @test isa(obs_dist, SparseCat)
            
            # All are possible (no detection + false positives)
            @test all(o ∈ [1, 2, 3, 4, 5, 6] for o in obs_dist.vals)
            @test isapprox(sum(obs_dist.probs), 1.0, atol=1e-6)

            # 2 should be fp_same
            obs_2_idx = findfirst(obs_dist.vals .== 2)
            @test isapprox(obs_dist.probs[obs_2_idx], pomdp.fp_same, atol=1e-6)
            
            # 3-6 should be fp_win_1 / 4
            for o in 3:6
                obs_idx = findfirst(obs_dist.vals .== o)
                @test isapprox(obs_dist.probs[obs_idx], pomdp.fp_win_1 / 4, atol=1e-6)
            end

            # 1 should be 1.0 - fp_same - fp_win_1
            obs_1_idx = findfirst(obs_dist.vals .== 1)
            @test isapprox(obs_dist.probs[obs_1_idx], 1.0 - pomdp.fp_same - pomdp.fp_win_1, atol=1e-6)
        end
        
        robot_pos = 5 # top right
        target_pos = 25
        far_state = (SAR_XState(robot_pos, 10), SAR_YState(target_pos, 1.0))  
        
        for action in 1:6
            obs_dist = observation(pomdp, action, far_state)
            @test isa(obs_dist, SparseCat)
            
            # Possible observations are 1, 2, 5, 6
            @test all(o ∈ [1, 2, 5, 6] for o in obs_dist.vals)
            @test isapprox(sum(obs_dist.probs), 1.0, atol=1e-6)

            # 2 should be fp_same
            obs_2_idx = findfirst(obs_dist.vals .== 2)
            @test isapprox(obs_dist.probs[obs_2_idx], pomdp.fp_same, atol=1e-6)
            
            # 5, 6 should be fp_win_1 / 2
            for o in 5:6
                obs_idx = findfirst(obs_dist.vals .== o)
                @test isapprox(obs_dist.probs[obs_idx], pomdp.fp_win_1 / 2, atol=1e-6)
            end

            # 1 should be 1.0 - fp_same - fp_win_1
            obs_1_idx = findfirst(obs_dist.vals .== 1)
            @test isapprox(obs_dist.probs[obs_1_idx], 1.0 - pomdp.fp_same - pomdp.fp_win_1, atol=1e-6)
        end
    end
    
    
end

@testset "Ask Action Observations" begin
    @testset "Ask Action with Different Suggestion Types" begin
        pomdp = SAR_MOMDP(
            ask_allowed = true,
            sugg_types = [1.0, 2.0],
            map_str = """oooo
                         oooo""",
            robot_init_pos = 1,
            max_batt = 5
        )
        
        x_state = SAR_XState(2, 3)
        y_state = SAR_YState(4, 2.0)  # sugg_type = 2.0
        state = (x_state, y_state)
        
        ask_action = SearchAndRescueProblem.ACTIONS_DICT[:ask]
        obs_dist = observation(pomdp, ask_action, state)
        
        @test isa(obs_dist, SparseCat)
        
        # Ask observations should be in range 7-12
        @test all(o ∈ 7:12 for o in obs_dist.vals)
        
        # Probabilities should sum to 1
        @test isapprox(sum(obs_dist.probs), 1.0, atol=1e-6)
        
        # All observation values should be different
        @test length(unique(obs_dist.vals)) == length(obs_dist.vals)
    end
    
    @testset "Ask Action Error When Not Allowed" begin
        pomdp = SAR_MOMDP(ask_allowed = false)
        
        state = (SAR_XState(2, 5), SAR_YState(3, 1.0))
        ask_action = SearchAndRescueProblem.ACTIONS_DICT[:ask]
        
        @test_throws AssertionError observation(pomdp, ask_action, state)
    end
end

@testset "Observation Symbol Interface" begin
    pomdp = SAR_MOMDP(ask_allowed = true)
    
    @testset "Symbol to Integer Action Conversion" begin
        state = (SAR_XState(2, 5), SAR_YState(3, 1.0))
        
        # Test that symbol actions work
        obs_dist_sym = observation(pomdp, :north, state)
        obs_dist_int = observation(pomdp, 1, state)
        
        @test obs_dist_sym.vals == obs_dist_int.vals
        @test obs_dist_sym.probs == obs_dist_int.probs
        
        # Test other symbols
        for (sym, idx) in SearchAndRescueProblem.ACTIONS_DICT
            if sym == :ask && !pomdp.ask_allowed
                continue
            end
            obs_sym = observation(pomdp, sym, state)
            obs_int = observation(pomdp, idx, state)
            @test obs_sym.vals == obs_int.vals
            @test obs_sym.probs == obs_int.probs
        end
    end
end

@testset "Observation Probability Distributions" begin
    @testset "No Detection Probability" begin
        no_det_probs = [0.3, 0.7]
        
        for ndp in no_det_probs
            pomdp = SAR_MOMDP(
                map_str = """ooo
                             ooo
                             ooo""",
                adj_no_detection_prob = ndp,
                same_cell_detection_prob = 1.0 - ndp,
                ask_allowed = false,
                fp_same = 0.0,
                fp_win_1 = 0.0
            )
            
            # Same cell case
            same_cell_state = (SAR_XState(5, 10), SAR_YState(5, 1.0))
            obs_dist = observation(pomdp, 1, same_cell_state)
            
            # Check that no detection probability is respected
            no_det_idx = findfirst(obs_dist.vals .== 1)
            @test !isnothing(no_det_idx)
            expected_prob = 1.0 - (1.0 - ndp) # No FP, so only TP or no detection
            @test isapprox(obs_dist.probs[no_det_idx], expected_prob, atol=1e-6)
        end
    end
    
    @testset "Same Cell Detection Probability" begin
        same_cell_probs = [0.0, 0.5, 1.0]
        
        for scp in same_cell_probs
            pomdp = SAR_MOMDP(
                map_str = """ooo
                             ooo
                             ooo""",
                adj_no_detection_prob = 0.0,
                same_cell_detection_prob = scp,
                ask_allowed = false
            )
            
            # Same cell case
            same_cell_state = (SAR_XState(5, 10), SAR_YState(5, 1.0))
            obs_dist = observation(pomdp, 1, same_cell_state)
            
            # Check that same cell detection probability is respected
            same_cell_idx = findfirst(obs_dist.vals .== 2)
            if same_cell_idx !== nothing
                @test isapprox(obs_dist.probs[same_cell_idx], scp, atol=1e-6)
            end
        end
    end
end

@testset "Observation Consistency" begin
    @testset "Observation Space Size Consistency" begin
        pomdp_no_ask = SAR_MOMDP(ask_allowed = false)
        pomdp_with_ask = SAR_MOMDP(ask_allowed = true)
        
        # Test that observation space sizes are correct
        @test length(observations(pomdp_no_ask)) == SearchAndRescueProblem.num_observations(pomdp_no_ask)
        @test length(observations(pomdp_with_ask)) == SearchAndRescueProblem.num_observations(pomdp_with_ask)
        
        # Test that ask_allowed affects the size correctly
        @test SearchAndRescueProblem.num_observations(pomdp_with_ask) == SearchAndRescueProblem.num_observations(pomdp_no_ask) + 6
        
        # Test that all observations are unique
        @test length(unique(observations(pomdp_no_ask))) == length(observations(pomdp_no_ask))
        @test length(unique(observations(pomdp_with_ask))) == length(observations(pomdp_with_ask))
    end
    
    @testset "Valid Observation Ranges" begin
        pomdp_no_ask = SAR_MOMDP(ask_allowed = false)
        pomdp_with_ask = SAR_MOMDP(ask_allowed = true)
        
        # Test observation ranges
        @test minimum(observations(pomdp_no_ask)) == 1
        @test maximum(observations(pomdp_no_ask)) == 6
        
        @test minimum(observations(pomdp_with_ask)) == 1
        @test maximum(observations(pomdp_with_ask)) == 12
        
        # Test that observations cover the expected range
        @test observations(pomdp_no_ask) == collect(1:6)
        @test observations(pomdp_with_ask) == collect(1:12)
    end
end 
