# Test state-related functions

@testset "State Space Functions" begin
    # Create test POMDP
    pomdp = SAR_MOMDP(map_str = """ooo
                                   ooo
                                   ooo""",
                      robot_init_pos = 1,
                      max_batt = 5)
    
    num_grid_pos = get_prop(pomdp.mg, :num_grid_pos)
    
    @testset "states_x" begin
        x_states = states_x(pomdp)
        expected_num_states = (num_grid_pos * (pomdp.max_batt + 1)) + 1
        
        @test length(x_states) == expected_num_states
        @test isa(x_states, Vector{SAR_XState})
        
        # Test that terminal state is at the end
        @test x_states[end] == SAR_XState(0, 0)
        
        # Test that we have states for all positions and battery levels
        non_terminal_states = x_states[1:end-1]
        positions = [s.r_pos for s in non_terminal_states]
        battery_levels = [s.batt_level for s in non_terminal_states]
        
        @test minimum(positions) == 1
        @test maximum(positions) == num_grid_pos
        @test minimum(battery_levels) == 0
        @test maximum(battery_levels) == pomdp.max_batt
        
        # Test that we have exactly the right number of states for each position
        for pos in 1:num_grid_pos
            states_at_pos = sum(s.r_pos == pos for s in non_terminal_states)
            @test states_at_pos == pomdp.max_batt + 1  # 0 to max_batt inclusive
        end
    end
    
    @testset "states_y" begin
        y_states = states_y(pomdp)
        expected_num_states = num_grid_pos * length(pomdp.sugg_types)
        
        @test length(y_states) == expected_num_states
        @test isa(y_states, Vector{SAR_YState})
        
        positions = [s.t_pos for s in y_states]
        sugg_types = [s.sugg_type for s in y_states]
        
        @test minimum(positions) == 1
        @test maximum(positions) == num_grid_pos
        @test all(st ∈ pomdp.sugg_types for st in sugg_types)
        
        # Test that we have the right number of states for each position
        for pos in 1:num_grid_pos
            states_at_pos = sum(s.t_pos == pos for s in y_states)
            @test states_at_pos == length(pomdp.sugg_types)
        end
    end
end

@testset "State Indexing" begin
    pomdp = SAR_MOMDP(map_str = """oooo
                                   oooo""",
                      robot_init_pos = 1,
                      max_batt = 3,
                      sugg_types = [1.0, 2.0])
    
    num_grid_pos = get_prop(pomdp.mg, :num_grid_pos)
    
    @testset "stateindex_x" begin
        # Test with full state
        x_state = SAR_XState(2, 1)
        y_state = SAR_YState(3, 1.0)
        full_state = (x_state, y_state)
        
        idx = stateindex_x(pomdp, full_state)
        @test isa(idx, Int)
        @test idx > 0
        @test idx <= length(states_x(pomdp))
        
        # Test with just x_state
        idx2 = stateindex_x(pomdp, x_state)
        @test idx2 == idx  # Should be the same
        
        # Test terminal state
        terminal_state = (SAR_XState(0, 0), y_state)
        terminal_idx = stateindex_x(pomdp, terminal_state)
        @test terminal_idx == length(states_x(pomdp))  # Should be last index
        
        # Test consistency with states_x
        x_states = states_x(pomdp)
        for (i, x_st) in enumerate(x_states[1:end-1])  # Exclude terminal for this test
            dummy_y = SAR_YState(1, 1.0)
            computed_idx = stateindex_x(pomdp, (x_st, dummy_y))
            @test computed_idx == i
        end
        
        # Test invalid states
        @test_throws AssertionError stateindex_x(pomdp, (SAR_XState(-1, 1), y_state))
        @test_throws AssertionError stateindex_x(pomdp, (SAR_XState(num_grid_pos + 1, 1), y_state))
        @test_throws AssertionError stateindex_x(pomdp, (SAR_XState(1, -1), y_state))
        @test_throws AssertionError stateindex_x(pomdp, (SAR_XState(1, pomdp.max_batt + 2), y_state))
    end
    
    @testset "stateindex_y" begin
        # Test with full state
        x_state = SAR_XState(2, 1)
        y_state = SAR_YState(3, 2.0)
        full_state = (x_state, y_state)
        
        idx = stateindex_y(pomdp, full_state)
        @test isa(idx, Int)
        @test idx > 0
        @test idx <= length(states_y(pomdp))
        
        # Test with just y_state
        idx2 = stateindex_y(pomdp, y_state)
        @test idx2 == idx  # Should be the same
        
        # Test consistency with states_y
        y_states = states_y(pomdp)
        for (i, y_st) in enumerate(y_states)
            dummy_x = SAR_XState(1, 1)
            computed_idx = stateindex_y(pomdp, (dummy_x, y_st))
            @test computed_idx == i
        end
        
        # Test with different suggestion types
        for (i, sugg_type) in enumerate(pomdp.sugg_types)
            y_test = SAR_YState(1, sugg_type)
            idx = stateindex_y(pomdp, y_test)
            @test idx > 0
        end
    end
end

@testset "Terminal States" begin
    pomdp = SAR_MOMDP(max_batt = 3)
    
    @testset "isterminal" begin
        # Terminal state
        terminal_state = (SAR_XState(0, 0), SAR_YState(1, 1.0))
        @test isterminal(pomdp, terminal_state) == true
        
        # Non-terminal states
        non_terminal1 = (SAR_XState(1, 3), SAR_YState(2, 1.0))
        @test isterminal(pomdp, non_terminal1) == false
        
        non_terminal2 = (SAR_XState(5, 0), SAR_YState(3, 1.0))
        @test isterminal(pomdp, non_terminal2) == false
        
        # Edge case: robot position 0 but battery not 0 (shouldn't happen normally)
        edge_case = (SAR_XState(0, 1), SAR_YState(1, 1.0))
        @test isterminal(pomdp, edge_case) == true  # Based on implementation, checks r_pos == 0
    end
end

@testset "Initial State Distributions" begin
    pomdp = SAR_MOMDP(robot_init_pos = 5, max_batt = 10, sugg_types = [1.0, 2.0])
    
    @testset "initialstate_x" begin
        init_x_dist = initialstate_x(pomdp)
        @test isa(init_x_dist, Deterministic{SAR_XState})
        
        init_x_state = rand(init_x_dist)
        @test init_x_state.r_pos == pomdp.robot_init_pos
        @test init_x_state.batt_level == pomdp.max_batt
        
        # Test that it's always the same
        for _ in 1:10
            @test rand(init_x_dist) == init_x_state
        end
    end
    
    @testset "initialstate_y" begin
        init_y_dist = initialstate_y(pomdp)
        @test isa(init_y_dist, SparseCat)
        @test isapprox(sum(init_y_dist.probs), 1.0, atol=1e-6)
        
        # Test that all states in distribution are valid
        for y_state in init_y_dist.vals
            @test y_state.t_pos != pomdp.robot_init_pos  # Target shouldn't start at robot position
            @test y_state.sugg_type ∈ pomdp.sugg_types
        end
        
        # Test with x_state parameter (should be same)
        dummy_x = SAR_XState(1, 1)
        init_y_dist2 = initialstate_y(pomdp, dummy_x)
        @test init_y_dist.vals == init_y_dist2.vals
        @test init_y_dist.probs == init_y_dist2.probs
    end
    
    @testset "Custom Initial Distribution" begin
        # Create custom initial Y distribution
        custom_y_states = [SAR_YState(1, 1.0), SAR_YState(2, 1.0)]
        custom_probs = [0.7, 0.3]
        custom_init_y = SparseCat(custom_y_states, custom_probs)
        
        custom_pomdp = SAR_MOMDP(
            robot_init_pos = 3,
            initial_state_y_dist = custom_init_y
        )
        
        init_y_dist = initialstate_y(custom_pomdp)
        @test init_y_dist.vals == custom_y_states
        @test init_y_dist.probs == custom_probs
    end
end

@testset "State Space Properties" begin
    pomdp = SAR_MOMDP(max_batt = 5, sugg_types = [1.0, 2.0, 3.0])
    
    @testset "X State Space Size" begin
        x_states = states_x(pomdp)
        num_grid_pos = get_prop(pomdp.mg, :num_grid_pos)
        expected_size = (num_grid_pos * (pomdp.max_batt + 1)) + 1
        
        @test length(x_states) == expected_size
        
        # Check uniqueness
        @test length(unique(x_states)) == length(x_states)
    end
    
    @testset "Y State Space Size" begin
        y_states = states_y(pomdp)
        num_grid_pos = get_prop(pomdp.mg, :num_grid_pos)
        expected_size = num_grid_pos * length(pomdp.sugg_types)
        
        @test length(y_states) == expected_size
        
        # Check uniqueness
        @test length(unique(y_states)) == length(y_states)
    end
end 
