# Test reward functions

@testset "Basic Reward Function" begin
    @testset "Terminal State Rewards" begin
        pomdp = SAR_MOMDP()
        
        terminal_state = (SAR_XState(0, 0), SAR_YState(1, 1.0))
        
        # Terminal states should always give 0 reward
        for action in 1:SearchAndRescueProblem.num_actions(pomdp)
            @test reward(pomdp, terminal_state, action) == 0.0
        end
        
        # Test with symbol actions too
        for (sym, _) in SearchAndRescueProblem.ACTIONS_DICT
            if sym == :ask && !pomdp.ask_allowed
                continue
            end
            @test reward(pomdp, terminal_state, sym) == 0.0
        end
    end
    
    @testset "Basic Running Rewards" begin
        pomdp = SAR_MOMDP(
            reward_locs = [5, 10],
            reward_vals = [100.0, 200.0],
            reward_find = 1000.0,
            run_out_of_battery_penalty = -500.0,
            false_found_penalty = -800.0,
            ask_cost = -10.0,
            robot_init_pos = 1
        )
        
        # Test basic state with no special conditions
        basic_state = (SAR_XState(3, 15), SAR_YState(7, 1.0))
        
        for action in 1:5  # Movement actions
            reward_val = reward(pomdp, basic_state, action)
            @test reward_val == 0.0  # No special conditions
        end
    end
end

@testset "Reward Location Bonuses" begin
    @testset "Single Reward Location" begin
        pomdp = SAR_MOMDP(
            reward_locs = [5],
            reward_vals = [50.0],
            robot_init_pos = 1
        )
        
        # Robot at reward location
        reward_state = (SAR_XState(5, 10), SAR_YState(3, 1.0))
        basic_state = (SAR_XState(3, 10), SAR_YState(5, 1.0))
        
        for action in 1:5
            @test reward(pomdp, reward_state, action) == 50.0
            @test reward(pomdp, basic_state, action) == 0.0
        end
    end
    
    @testset "Multiple Reward Locations" begin
        pomdp = SAR_MOMDP(
            reward_locs = [2, 5, 8],
            reward_vals = [10.0, 25.0, 40.0],
            robot_init_pos = 1
        )
        
        # Test each reward location
        for (i, (loc, val)) in enumerate(zip(pomdp.reward_locs, pomdp.reward_vals))
            reward_state = (SAR_XState(loc, 10), SAR_YState(1, 1.0))
            @test reward(pomdp, reward_state, 1) == val
        end
        
        # Test non-reward location
        non_reward_state = (SAR_XState(1, 10), SAR_YState(5, 1.0))
        @test reward(pomdp, non_reward_state, 1) == 0.0
    end
end

@testset "Found Action Rewards" begin
    @testset "Correct Found Action" begin
        pomdp = SAR_MOMDP(
            reward_find = 500.0,
            false_found_penalty = -200.0,
            robot_init_pos = 1
        )
        
        # Robot and target at same position
        correct_state = (SAR_XState(5, 10), SAR_YState(5, 1.0))
        found_action = SearchAndRescueProblem.ACTIONS_DICT[:found]
        
        reward_val = reward(pomdp, correct_state, found_action)
        @test reward_val == pomdp.reward_find
        
        # Test with symbol action
        reward_val_sym = reward(pomdp, correct_state, :found)
        @test reward_val_sym == pomdp.reward_find
        
    end
    
    @testset "Incorrect Found Action" begin
        pomdp = SAR_MOMDP(
            reward_find = 500.0,
            false_found_penalty = -200.0,
            robot_init_pos = 1
        )
        
        # Robot and target at different positions
        incorrect_state = (SAR_XState(5, 10), SAR_YState(7, 1.0))
        found_action = SearchAndRescueProblem.ACTIONS_DICT[:found]
        
        reward_val = reward(pomdp, incorrect_state, found_action)
        @test reward_val == pomdp.false_found_penalty
        
        # Test with symbol action
        reward_val_sym = reward(pomdp, incorrect_state, :found)
        @test reward_val_sym == pomdp.false_found_penalty
        
        # Test with found + reward location
        pomdp = SAR_MOMDP(
            reward_locs = [5],
            reward_vals = [30.0],
            reward_find = 500.0,
            false_found_penalty = -200.0,
            robot_init_pos = 1
        )
        incorrect_state = (SAR_XState(5, 10), SAR_YState(7, 1.0))
        reward_val = reward(pomdp, incorrect_state, :found)
        expected_reward = pomdp.false_found_penalty + pomdp.reward_vals[1]
        @test reward_val == expected_reward
    end
    
    @testset "Found Action with Reward Location" begin
        pomdp = SAR_MOMDP(
            reward_locs = [5],
            reward_vals = [30.0],
            reward_find = 500.0,
            false_found_penalty = -200.0,
            robot_init_pos = 1
        )
        
        # Robot and target at same position, which is also a reward location
        correct_state = (SAR_XState(5, 10), SAR_YState(5, 1.0))
        found_action = SearchAndRescueProblem.ACTIONS_DICT[:found]
        
        reward_val = reward(pomdp, correct_state, found_action)
        expected_reward = pomdp.reward_find + pomdp.reward_vals[1]
        @test reward_val == expected_reward
        
        # Incorrect found at reward location
        incorrect_state = (SAR_XState(5, 10), SAR_YState(7, 1.0))
        reward_val_incorrect = reward(pomdp, incorrect_state, found_action)
        expected_reward_incorrect = pomdp.false_found_penalty + pomdp.reward_vals[1]
        @test reward_val_incorrect == expected_reward_incorrect
    end
end

@testset "Battery Penalties" begin
    @testset "Run Out of Battery Away from Home" begin
        pomdp = SAR_MOMDP(
            run_out_of_battery_penalty = -300.0,
            robot_init_pos = 1,
            max_batt = 10
        )
        
        # Robot out of battery away from starting position
        out_of_battery_state = (SAR_XState(5, 0), SAR_YState(3, 1.0))
        
        for action in 1:5
            reward_val = reward(pomdp, out_of_battery_state, action)
            @test reward_val == pomdp.run_out_of_battery_penalty
        end
    end
    
    @testset "Run Out of Battery at Home" begin
        pomdp = SAR_MOMDP(
            run_out_of_battery_penalty = -300.0,
            robot_init_pos = 5,
            max_batt = 10
        )
        
        # Robot out of battery at starting position (no penalty)
        at_home_no_battery = (SAR_XState(5, 0), SAR_YState(3, 1.0))
        
        reward_val = reward(pomdp, at_home_no_battery, :stay)
        @test reward_val == 0.0  # No penalty for being home
        
        for a in 1:4
            reward_val = reward(pomdp, at_home_no_battery, a)
            @test reward_val == pomdp.run_out_of_battery_penalty
        end
    end
    
    @testset "Battery Above Zero" begin
        pomdp = SAR_MOMDP(
            run_out_of_battery_penalty = -300.0,
            robot_init_pos = 1,
            max_batt = 10
        )
        
        # Robot with battery remaining
        with_battery_state = (SAR_XState(5, 5), SAR_YState(3, 1.0))
        
        for action in 1:5
            reward_val = reward(pomdp, with_battery_state, action)
            @test reward_val == 0.0  # No battery penalty
        end
    end
    
    @testset "Run Out of Battery but Found Correctly" begin
        pomdp = SAR_MOMDP(
            run_out_of_battery_penalty = -300.0,
            reward_find = 500.0,
            false_found_penalty = -200.0,
            robot_init_pos = 1,
            max_batt = 10
        )
        
        # Test with battery = 0 and found correctly
        correct_state = (SAR_XState(4, 0), SAR_YState(4, 1.0))
        reward_val = reward(pomdp, correct_state, :found)
        expected_reward = pomdp.reward_find + pomdp.run_out_of_battery_penalty
        @test reward_val == expected_reward
        
        # Test with battery = 0 and didn't declare "found"
        for a in 1:5
            incorrect_state = (SAR_XState(4, 0), SAR_YState(4, 1.0))
            reward_val = reward(pomdp, incorrect_state, a)
            expected_reward = pomdp.run_out_of_battery_penalty
            @test reward_val == expected_reward
        end
        
        # Incorrect found + out of battery
        incorrect_state = (SAR_XState(4, 0), SAR_YState(6, 1.0))
        reward_val = reward(pomdp, incorrect_state, :found)
        expected_reward = pomdp.false_found_penalty + pomdp.run_out_of_battery_penalty
        @test reward_val == expected_reward
    end
end

@testset "Ask Action Costs" begin
    @testset "Ask Action Cost" begin
        pomdp = SAR_MOMDP(
            ask_allowed = true,
            ask_cost = -15.0,
            robot_init_pos = 1
        )
        
        state = (SAR_XState(3, 10), SAR_YState(5, 1.0))
        ask_action = SearchAndRescueProblem.ACTIONS_DICT[:ask]
        
        reward_val = reward(pomdp, state, ask_action)
        @test reward_val == pomdp.ask_cost
        
        # Test with symbol action
        reward_val_sym = reward(pomdp, state, :ask)
        @test reward_val_sym == pomdp.ask_cost
    end
    
    @testset "Ask Action Cost with Other Rewards" begin
        pomdp = SAR_MOMDP(
            ask_allowed = true,
            ask_cost = -5.0,
            reward_locs = [3],
            reward_vals = [20.0],
            robot_init_pos = 1
        )
        
        # Ask action at reward location
        state = (SAR_XState(3, 10), SAR_YState(5, 1.0))
        ask_action = SearchAndRescueProblem.ACTIONS_DICT[:ask]
        
        reward_val = reward(pomdp, state, ask_action)
        expected_reward = pomdp.ask_cost + pomdp.reward_vals[1]
        @test reward_val == expected_reward
    end
    
    @testset "Ask Not Allowed" begin
        pomdp = SAR_MOMDP(
            ask_allowed = false,
            ask_cost = -5.0,
            robot_init_pos = 1
        )
        
        # We can't directly test the ask action when not allowed since
        # it would be caught by action validation, but this shows the cost isn't applied
        state = (SAR_XState(3, 10), SAR_YState(5, 1.0))
        
        for action in 1:5  # Non-ask actions
            reward_val = reward(pomdp, state, action)
            @test reward_val == 0.0  # No ask cost applied
        end
    end
end

@testset "Combined Reward Scenarios" begin
    @testset "Multiple Reward Components" begin
        pomdp = SAR_MOMDP(
            reward_locs = [5],
            reward_vals = [25.0],
            reward_find = 400.0,
            run_out_of_battery_penalty = -100.0,
            false_found_penalty = -150.0,
            ask_allowed = true,
            ask_cost = -8.0,
            robot_init_pos = 1
        )
        
        # Scenario 1: Correct found at reward location with battery
        state1 = (SAR_XState(5, 5), SAR_YState(5, 1.0))
        reward1 = reward(pomdp, state1, :found)
        expected1 = pomdp.reward_find + pomdp.reward_vals[1]  # 425.0
        @test reward1 == expected1
        
        # Scenario 2: Out of battery at reward location (not home)
        state2 = (SAR_XState(5, 0), SAR_YState(3, 1.0))
        reward2 = reward(pomdp, state2, :north)
        expected2 = pomdp.run_out_of_battery_penalty + pomdp.reward_vals[1]  # -75.0
        @test reward2 == expected2
        
        # Scenario 3: Ask action at reward location
        state3 = (SAR_XState(5, 10), SAR_YState(3, 1.0))
        reward3 = reward(pomdp, state3, :ask)
        expected3 = pomdp.ask_cost + pomdp.reward_vals[1]  # 17.0
        @test reward3 == expected3
        
        # Scenario 4: False found with out of battery
        state4 = (SAR_XState(3, 0), SAR_YState(5, 1.0))
        reward4 = reward(pomdp, state4, :found)
        expected4 = pomdp.false_found_penalty + pomdp.run_out_of_battery_penalty  # -250.0
        @test reward4 == expected4
    end
end

@testset "Symbol vs Integer Action Consistency" begin
    pomdp = SAR_MOMDP(
        ask_allowed = true,
        reward_locs = [3, 7],
        reward_vals = [15.0, 30.0],
        reward_find = 300.0,
        ask_cost = -6.0
    )
    
    @testset "All Actions Give Same Reward" begin
        state = (SAR_XState(5, 8), SAR_YState(2, 1.0))
        
        for (sym, idx) in SearchAndRescueProblem.ACTIONS_DICT
            if sym == :ask && !pomdp.ask_allowed
                continue
            end
            
            reward_sym = reward(pomdp, state, sym)
            reward_int = reward(pomdp, state, idx)
            @test reward_sym == reward_int
        end
    end
end

@testset "Edge Cases and Boundary Conditions" begin
    @testset "Zero Rewards and Penalties" begin
        pomdp = SAR_MOMDP(
            reward_find = 0.0,
            false_found_penalty = 0.0,
            run_out_of_battery_penalty = 0.0,
            ask_cost = 0.0,
            reward_locs = Int[],
            reward_vals = Float64[]
        )
        
        # All rewards should be zero
        states = [
            (SAR_XState(5, 10), SAR_YState(3, 1.0)),  # Normal state
            (SAR_XState(5, 0), SAR_YState(3, 1.0)),   # No battery
            (SAR_XState(5, 5), SAR_YState(5, 1.0)),   # Found position
        ]
        
        for state in states
            for action in 1:6
                @test reward(pomdp, state, action) == 0.0
            end
        end
    end
    
    @testset "Extreme Values" begin
        pomdp = SAR_MOMDP(
            reward_find = 1e6,
            false_found_penalty = -1e6,
            run_out_of_battery_penalty = -1e3,
            ask_cost = -1e2,
            reward_locs = [5],
            reward_vals = [1e4]
        )
        
        # Test extreme positive reward
        state_found = (SAR_XState(5, 10), SAR_YState(5, 1.0))
        extreme_positive = reward(pomdp, state_found, :found)
        @test extreme_positive == 1e6 + 1e4
        
        # Test extreme negative reward
        state_false = (SAR_XState(3, 0), SAR_YState(5, 1.0))
        extreme_negative = reward(pomdp, state_false, :found)
        @test extreme_negative == -1e6 - 1e3
    end
end 
