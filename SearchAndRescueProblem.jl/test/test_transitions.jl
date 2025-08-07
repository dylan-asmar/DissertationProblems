# Test transition functions

@testset "X State Transitions" begin
    @testset "Basic Movement Transitions" begin
        pomdp = SAR_MOMDP(
            map_str = """ooo
                         ooo
                         ooo""",
            robot_init_pos = 5,  # Center position
            max_batt = 10
        )
        
        # Test movement from center position
        initial_state = (SAR_XState(5, 5), SAR_YState(1, 1.0))
        
        @testset "Movement Actions" begin
            for (action_sym, action_idx) in SearchAndRescueProblem.ACTIONS_DICT
                if action_sym == :ask || action_sym == :found
                    continue  # Skip non-movement actions
                end
                
                # Test integer action
                transition_dist = transition_x(pomdp, initial_state, action_idx)
                @test isa(transition_dist, SparseCat)
                @test length(transition_dist.vals) == 1  # Deterministic
                @test transition_dist.probs[1] == 1.0
                
                new_x_state = transition_dist.vals[1]
                @test new_x_state.batt_level == 4  # 5 - 1 = 4
                
                # Test symbol action
                transition_dist_sym = transition_x(pomdp, initial_state, action_sym)
                @test transition_dist_sym.vals == transition_dist.vals
                @test transition_dist_sym.probs == transition_dist.probs
            end
        end
        
        @testset "Stay Action" begin
            stay_transition = transition_x(pomdp, initial_state, :stay)
            new_x_state = stay_transition.vals[1]
            
            @test new_x_state.r_pos == 5  # Should stay in same position
            @test new_x_state.batt_level == 4  # Battery decreases
        end
    end
    
    @testset "Battery Depletion" begin
        pomdp = SAR_MOMDP(max_batt = 5)
        
        # Test transition from low battery state
        low_battery_state = (SAR_XState(5, 1), SAR_YState(3, 1.0))
        transition_dist = transition_x(pomdp, low_battery_state, :north)
        
        new_x_state = transition_dist.vals[1]
        @test new_x_state.batt_level == 0  # 1 - 1 = 0
        
        # Test transition from zero battery state
        zero_battery_state = (SAR_XState(5, 0), SAR_YState(3, 1.0))
        terminal_transition = transition_x(pomdp, zero_battery_state, :north)
        
        terminal_x_state = terminal_transition.vals[1]
        @test terminal_x_state.r_pos == 0
        @test terminal_x_state.batt_level == 0
    end
    
    @testset "Terminal State Transitions" begin
        pomdp = SAR_MOMDP()
        
        terminal_state = (SAR_XState(0, 0), SAR_YState(1, 1.0))
        
        # All actions from terminal state should stay terminal
        for action in 1:SearchAndRescueProblem.num_actions(pomdp)
            transition_dist = transition_x(pomdp, terminal_state, action)
            @test transition_dist.vals[1] == SAR_XState(0, 0)
        end
    end
    
    @testset "Found Action Transitions" begin
        pomdp = SAR_MOMDP(terminate_on_find = true)
        
        # Found action when robot and target are at same position
        found_state = (SAR_XState(5, 10), SAR_YState(5, 1.0))
        found_transition = transition_x(pomdp, found_state, :found)
        
        terminal_x_state = found_transition.vals[1]
        @test terminal_x_state.r_pos == 0
        @test terminal_x_state.batt_level == 0
        
        # Found action when robot and target are at different positions
        not_found_state = (SAR_XState(5, 10), SAR_YState(3, 1.0))
        not_found_transition = transition_x(pomdp, not_found_state, :found)
        
        new_x_state = not_found_transition.vals[1]
        @test new_x_state.batt_level == 9  # Battery decreases normally
        @test new_x_state.r_pos == 5  # Position doesn't change
    end
end

@testset "Y State Transitions" begin
    @testset "Static Target (No Movement)" begin
        pomdp = SAR_MOMDP(
            rescuee_move_probability = 0.0,
            sugg_trans_prob = 0.0
        )
        
        initial_state = (SAR_XState(1, 10), SAR_YState(5, 1.0))
        
        # Target should not move
        y_transition = transition_y(pomdp, initial_state, 1, SAR_XState(2, 9))
        
        @test length(y_transition.vals) == 1
        @test y_transition.vals[1].t_pos == 5  # Same position
        @test y_transition.vals[1].sugg_type == 1.0  # Same suggestion type
        @test y_transition.probs[1] == 1.0
    end
    
    @testset "Suggestion Type Transitions" begin
        pomdp = SAR_MOMDP(
            rescuee_move_probability = 0.0,
            sugg_trans_prob = 0.3,
            sugg_types = [1.0, 2.0, 3.0]
        )
        
        initial_state = (SAR_XState(1, 10), SAR_YState(5, 2.0))
        
        y_transition = transition_y(pomdp, initial_state, 1, SAR_XState(2, 9))
        
        # Should have transitions for all suggestion types
        @test length(y_transition.vals) == 3
        
        # Check that probabilities sum to 1
        @test isapprox(sum(y_transition.probs), 1.0, atol=1e-6)
        
        # Check that staying in same suggestion type has higher probability
        same_type_idx = findfirst(y -> y.sugg_type == 2.0, y_transition.vals)
        @test y_transition.probs[same_type_idx] == 1 - pomdp.sugg_trans_prob
        
        # Check that other types have equal probability
        other_probs = [p for (i, p) in enumerate(y_transition.probs) if i != same_type_idx]
        expected_other_prob = pomdp.sugg_trans_prob / (length(pomdp.sugg_types) - 1)
        for p in other_probs
            @test isapprox(p, expected_other_prob, atol=1e-6)
        end
    end
    
    @testset "Target Movement - Random" begin
        pomdp = SAR_MOMDP(
            map_str = """ooo
                         ooo
                         ooo""",
            rescuee_move_probability = 0.4,
            rescuee_move_locations = Int[],  # Empty means random movement
            sugg_trans_prob = 0.0
        )
        
        # Target at center position (has neighbors)
        initial_state = (SAR_XState(1, 10), SAR_YState(5, 1.0))
        
        y_transition = transition_y(pomdp, initial_state, 1, SAR_XState(2, 9))
        
        # Should have multiple possible positions (current + neighbors)
        @test length(y_transition.vals) > 1
        
        # Check that probabilities sum to 1
        @test isapprox(sum(y_transition.probs), 1.0, atol=1e-6)
        
        # Check that staying in place has higher probability
        stay_idx = findfirst(y -> y.t_pos == 5, y_transition.vals)
        expected_stay_prob = 1 - pomdp.rescuee_move_probability
        @test isapprox(y_transition.probs[stay_idx], expected_stay_prob, atol=1e-6)
    end
    
    @testset "Target Movement - When Robot and Target Same Position" begin
        pomdp = SAR_MOMDP(
            rescuee_move_probability = 0.5,
            sugg_trans_prob = 0.0
        )
        
        # Robot and target at same position
        same_pos_state = (SAR_XState(5, 10), SAR_YState(5, 1.0))
        
        y_transition = transition_y(pomdp, same_pos_state, 1, SAR_XState(5, 9))
        
        # Target should not move when at same position as robot
        @test length(y_transition.vals) == 1
        @test y_transition.vals[1].t_pos == 5
        @test y_transition.probs[1] == 1.0
    end
    
    @testset "Terminal State Y Transitions" begin
        pomdp = SAR_MOMDP()
        
        terminal_state = (SAR_XState(0, 0), SAR_YState(5, 1.0))
        
        y_transition = transition_y(pomdp, terminal_state, 1, SAR_XState(0, 0))
        
        # Y state should remain unchanged in terminal state
        @test length(y_transition.vals) == 1
        @test y_transition.vals[1].t_pos == 5
        @test y_transition.vals[1].sugg_type == 1.0
        @test y_transition.probs[1] == 1.0
    end
end

@testset "Movement Direction Function" begin
    @testset "Valid Movements" begin
        pomdp = SAR_MOMDP(
            map_str = """ooo
                         ooo
                         ooo"""
        )
        
        center_pos = 5  # Center of 3x3 grid
        
        # Test that move_direction returns valid adjacent positions
        for (action_sym, action_idx) in SearchAndRescueProblem.ACTIONS_DICT
            if action_sym ∈ [:north, :east, :south, :west]
                new_pos = SearchAndRescueProblem.move_direction(pomdp, center_pos, action_idx)
                
                # New position should be different from current (unless blocked)
                # and should be a valid node in the graph
                @test new_pos > 0
                @test new_pos <= get_prop(pomdp.mg, :num_grid_pos)
                
                # Check that it's actually a neighbor or the same position (if blocked)
                neighbors_list = collect(neighbors(pomdp.mg, center_pos))
                @test new_pos == center_pos || new_pos ∈ neighbors_list
            elseif action_sym == :stay
                new_pos = SearchAndRescueProblem.move_direction(pomdp, center_pos, action_idx)
                @test new_pos == center_pos  # Stay should return same position
            end
        end
    end
    
    @testset "Edge Position Movements" begin
        pomdp = SAR_MOMDP(
            map_str = """ooo
                         ooo
                         ooo"""
        )
        
        # Test corner position (position 1)
        corner_pos = 1
        
        for (action_sym, action_idx) in SearchAndRescueProblem.ACTIONS_DICT
            if action_sym ∈ [:north, :east, :south, :west, :stay]
                new_pos = SearchAndRescueProblem.move_direction(pomdp, corner_pos, action_idx)
                
                # Should either move to a valid neighbor or stay in place
                neighbors_list = collect(neighbors(pomdp.mg, corner_pos))
                @test new_pos == corner_pos || new_pos ∈ neighbors_list
            end
        end
    end
    
    @testset "Invalid Actions" begin
        pomdp = SAR_MOMDP()
        
        pos = 5
        
        # Found and ask actions should return the same position
        found_new_pos = SearchAndRescueProblem.move_direction(pomdp, pos, SearchAndRescueProblem.ACTIONS_DICT[:found])
        @test found_new_pos == pos
        
        if pomdp.ask_allowed
            ask_new_pos = SearchAndRescueProblem.move_direction(pomdp, pos, SearchAndRescueProblem.ACTIONS_DICT[:ask])
            @test ask_new_pos == pos
        end
    end
end

@testset "Transition Consistency" begin
    @testset "Battery Consistency" begin
        pomdp = SAR_MOMDP(max_batt = 5, allow_charging = false)
        
        # Test that battery decreases by 1 for all but terminal states and at home when 
        # charging is allowed and the stay action is taken
        for batt_level in 1:5
            state = (SAR_XState(3, batt_level), SAR_YState(2, 1.0))
            
            for action in 1:6  # Test all non-ask actions
                x_transition = transition_x(pomdp, state, action)
                new_x_state = x_transition.vals[1]
                
                if new_x_state.r_pos != 0  # Not terminal
                    @test new_x_state.batt_level == batt_level - 1
                end
            end
        end
        
        batt_level = 2
        state = (SAR_XState(1, batt_level), SAR_YState(2, 1.0))
        
        x_transition = transition_x(pomdp, state, SearchAndRescueProblem.ACTIONS_DICT[:stay])
        new_x_state = x_transition.vals[1]
        @test new_x_state.batt_level == batt_level - 1
        
        pomdp = SAR_MOMDP(max_batt = 5, allow_charging = true)
        
        x_transition = transition_x(pomdp, state, SearchAndRescueProblem.ACTIONS_DICT[:east])
        new_x_state = x_transition.vals[1]
        @test new_x_state.batt_level == batt_level - 1
        
        x_transition = transition_x(pomdp, state, SearchAndRescueProblem.ACTIONS_DICT[:stay])
        new_x_state = x_transition.vals[1]
        @test new_x_state.batt_level > batt_level
        
        state = (SAR_XState(1, pomdp.max_batt), SAR_YState(2, 1.0))
        x_transition = transition_x(pomdp, state, SearchAndRescueProblem.ACTIONS_DICT[:stay])
        new_x_state = x_transition.vals[1]
        @test new_x_state.batt_level == pomdp.max_batt
        
    end
    
    @testset "Deterministic X Transitions" begin
        pomdp = SAR_MOMDP()
        
        # All X transitions should be deterministic
        state = (SAR_XState(5, 10), SAR_YState(3, 1.0))
        
        for action in 1:SearchAndRescueProblem.num_actions(pomdp)
            x_transition = transition_x(pomdp, state, action)
            @test length(x_transition.vals) == 1
            @test x_transition.probs[1] == 1.0
        end
    end
    
    @testset "Symbol vs Integer Action Consistency" begin
        pomdp = SAR_MOMDP(ask_allowed = true)
        
        state = (SAR_XState(5, 8), SAR_YState(3, 1.0))
        next_x = SAR_XState(6, 7)
        
        for (sym, idx) in SearchAndRescueProblem.ACTIONS_DICT
            if sym == :ask && !pomdp.ask_allowed
                continue
            end
            
            # Test X transitions
            x_trans_sym = transition_x(pomdp, state, sym)
            x_trans_int = transition_x(pomdp, state, idx)
            @test x_trans_sym.vals == x_trans_int.vals
            @test x_trans_sym.probs == x_trans_int.probs
            
            # Test Y transitions
            y_trans_sym = transition_y(pomdp, state, idx, next_x)
            y_trans_int = transition_y(pomdp, state, idx, next_x)
            @test y_trans_sym.vals == y_trans_int.vals
            @test y_trans_sym.probs == y_trans_int.probs
        end
    end
end

@testset "Complex Transition Scenarios" begin
    @testset "Low Battery Near Terminal" begin
        pomdp = SAR_MOMDP(max_batt = 3)
        
        # Test transition that leads to terminal state due to battery
        almost_dead_state = (SAR_XState(5, 1), SAR_YState(3, 1.0))
        
        x_transition = transition_x(pomdp, almost_dead_state, :north)
        new_x_state = x_transition.vals[1]
        
        @test new_x_state.batt_level == 0
        
        # Next transition should go to terminal
        zero_batt_state = (new_x_state, SAR_YState(3, 1.0))
        terminal_transition = transition_x(pomdp, zero_batt_state, :north)
        terminal_x_state = terminal_transition.vals[1]
        
        @test terminal_x_state.r_pos == 0
        @test terminal_x_state.batt_level == 0
    end
    
    @testset "Found Action Success and Failure" begin
        pomdp = SAR_MOMDP(terminate_on_find = true)
        
        # Success case
        success_state = (SAR_XState(7, 5), SAR_YState(7, 1.0))
        success_transition = transition_x(pomdp, success_state, :found)
        @test success_transition.vals[1] == SAR_XState(0, 0)
        
        # Failure case
        failure_state = (SAR_XState(7, 5), SAR_YState(8, 1.0))
        failure_transition = transition_x(pomdp, failure_state, :found)
        failure_x_state = failure_transition.vals[1]
        @test failure_x_state.r_pos == 7
        @test failure_x_state.batt_level == 4
    end
    
    @testset "Complex Y State Transitions" begin
        pomdp = SAR_MOMDP(
            rescuee_move_probability = 0.3,
            sugg_trans_prob = 0.2,
            sugg_types = [1.0, 2.0],
            map_str = """oooo
                         oooo"""
        )
        
        initial_state = (SAR_XState(1, 10), SAR_YState(3, 1.0))
        
        y_transition = transition_y(pomdp, initial_state, 1, SAR_XState(2, 9))
        
        # Should have transitions for both suggestion types and multiple positions
        expected_positions = length(neighbors(pomdp.mg, 3)) + 1  # neighbors + current
        expected_transitions = expected_positions * length(pomdp.sugg_types)
        
        @test length(y_transition.vals) <= expected_transitions
        @test isapprox(sum(y_transition.probs), 1.0, atol=1e-6)
        
        # Check that all suggestion types are represented
        sugg_types_in_transition = unique([y.sugg_type for y in y_transition.vals])
        @test length(sugg_types_in_transition) == length(pomdp.sugg_types)
    end
end 
