# Integration tests for complete POMDP interface and consistency

@testset "POMDP Interface Compliance" begin
    @testset "Basic Interface Requirements" begin
        pomdp = SAR_MOMDP(ask_allowed = true, max_batt = 5)
        
        # Test that it's properly identified as a MOMDP
        @test isa(pomdp, SAR_MOMDP)
        @test isa(pomdp, MOMDP)
        
        # Test basic interface functions exist and return correct types
        @test isa(states_x(pomdp), Vector{SAR_XState})
        @test isa(states_y(pomdp), Vector{SAR_YState})
        @test isa(actions(pomdp), Vector{Int})
        @test isa(observations(pomdp), Vector{Int})
        
        # Test that initial states work
        init_x = initialstate_x(pomdp)
        init_y = initialstate_y(pomdp)
        @test isa(init_x, Deterministic{SAR_XState})
        @test isa(init_y, SparseCat)
        
        # Test discount factor
        @test 0.0 < pomdp.discount_factor <= 1.0
    end
    
    @testset "State Space Consistency" begin
        pomdp = SAR_MOMDP(max_batt = 3, sugg_types = [1.0, 2.0])
        
        x_states = states_x(pomdp)
        y_states = states_y(pomdp)
        
        # Test that all states can be indexed
        for (i, x_state) in enumerate(x_states)
            computed_index = stateindex_x(pomdp, x_state)
            @test computed_index == i
        end
        
        for (i, y_state) in enumerate(y_states)
            computed_index = stateindex_y(pomdp, y_state)
            @test computed_index == i
        end
        
        # Test that state indexing is consistent
        dummy_y = SAR_YState(1, 1.0)
        dummy_x = SAR_XState(1, 1)
        
        for x_state in x_states[1:min(10, end)]  # Test subset for efficiency
            full_state = (x_state, dummy_y)
            @test stateindex_x(pomdp, full_state) == stateindex_x(pomdp, x_state)
        end
        
        for y_state in y_states[1:min(10, end)]
            full_state = (dummy_x, y_state)
            @test stateindex_y(pomdp, full_state) == stateindex_y(pomdp, y_state)
        end
    end
    
    @testset "Action Space Consistency" begin
        pomdp_no_ask = SAR_MOMDP(ask_allowed = false)
        pomdp_with_ask = SAR_MOMDP(ask_allowed = true)
        
        # Test action indexing
        for pomdp in [pomdp_no_ask, pomdp_with_ask]
            action_list = actions(pomdp)
            
            for (i, action) in enumerate(action_list)
                @test actionindex(pomdp, action) == action
                @test action == i
            end
        end
        
        # Test symbol to integer consistency
        for (sym, idx) in SearchAndRescueProblem.ACTIONS_DICT
            if sym == :ask
                @test actionindex(pomdp_with_ask, sym) == idx
                @test_throws AssertionError actionindex(pomdp_no_ask, sym)
            else
                @test actionindex(pomdp_no_ask, sym) == idx
                @test actionindex(pomdp_with_ask, sym) == idx
            end
        end
    end
    
    @testset "Observation Space Consistency" begin
        pomdp_no_ask = SAR_MOMDP(ask_allowed = false)
        pomdp_with_ask = SAR_MOMDP(ask_allowed = true)
        
        for pomdp in [pomdp_no_ask, pomdp_with_ask]
            obs_list = observations(pomdp)
            
            for obs in obs_list
                @test obsindex(pomdp, obs) == obs
            end
            
            @test length(obs_list) == SearchAndRescueProblem.num_observations(pomdp)
        end
    end
end

@testset "Transition Model Consistency" begin
    @testset "Probability Distribution Validity" begin
        pomdp = SAR_MOMDP(
            rescuee_move_probability = 0.3,
            sugg_trans_prob = 0.2,
            sugg_types = [1.0, 2.0]
        )
        
        # Test several states and actions
        test_states = [
            (SAR_XState(1, 5), SAR_YState(3, 1.0)),
            (SAR_XState(5, 10), SAR_YState(7, 2.0)),
            (SAR_XState(3, 1), SAR_YState(2, 1.0))
        ]
        
        for state in test_states
            for action in actions(pomdp)
                # Test X transitions
                x_trans = transition_x(pomdp, state, action)
                @test isa(x_trans, SparseCat)
                @test isapprox(sum(x_trans.probs), 1.0, atol=1e-6)
                @test all(p >= 0.0 for p in x_trans.probs)
                
                # Test Y transitions
                next_x = rand(x_trans)
                y_trans = transition_y(pomdp, state, action, next_x)
                @test isa(y_trans, SparseCat)
                @test isapprox(sum(y_trans.probs), 1.0, atol=1e-6)
                @test all(p >= 0.0 for p in y_trans.probs)
            end
        end
    end
    
    @testset "Terminal State Handling" begin
        pomdp = SAR_MOMDP()
        
        terminal_state = (SAR_XState(0, 0), SAR_YState(1, 1.0))
        
        # Test that terminal states are properly identified
        @test isterminal(pomdp, terminal_state)
        
        # Test that transitions from terminal states stay terminal
        for action in actions(pomdp)
            x_trans = transition_x(pomdp, terminal_state, action)
            @test x_trans.vals[1] == SAR_XState(0, 0)
            
            y_trans = transition_y(pomdp, terminal_state, action, SAR_XState(0, 0))
            @test y_trans.vals[1] == SAR_YState(1, 1.0)  # Y state unchanged
        end
        
        # Test that rewards from terminal states are zero
        for action in actions(pomdp)
            @test reward(pomdp, terminal_state, action) == 0.0
        end
    end
    
    @testset "Reachability" begin
        pomdp = SAR_MOMDP(max_batt = 5)
        
        # Test that terminal states are reachable
        # Start with low battery and take actions
        low_battery_state = (SAR_XState(5, 1), SAR_YState(3, 1.0))
        
        # One action should lead to 0 battery
        x_trans1 = transition_x(pomdp, low_battery_state, :north)
        next_state1 = (x_trans1.vals[1], SAR_YState(3, 1.0))
        
        # Another action should lead to terminal
        x_trans2 = transition_x(pomdp, next_state1, :north)
        final_x_state = x_trans2.vals[1]
        
        @test final_x_state == SAR_XState(0, 0)
    end
end

@testset "Observation Model Consistency" begin
    @testset "Observation Probability Validity" begin
        pomdp = SAR_MOMDP(
            ask_allowed = true,
            adj_no_detection_prob = 0.2,
            same_cell_detection_prob = 0.8
        )
        
        test_states = [
            (SAR_XState(1, 5), SAR_YState(1, 1.0)),  # Same position
            (SAR_XState(1, 5), SAR_YState(3, 1.0)),  # Different positions
            (SAR_XState(0, 0), SAR_YState(1, 1.0))   # Terminal
        ]
        
        for state in test_states
            for action in actions(pomdp)
                obs_dist = observation(pomdp, action, state)
                @test isa(obs_dist, SparseCat)
                @test isapprox(sum(obs_dist.probs), 1.0, atol=1e-6)
                @test all(p >= 0.0 for p in obs_dist.probs)
                @test all(o ∈ observations(pomdp) for o in obs_dist.vals)
            end
        end
    end
    
    @testset "Ask Action Observation Consistency" begin
        pomdp = SAR_MOMDP(ask_allowed = true)
        
        state = (SAR_XState(3, 5), SAR_YState(7, 1.0))
        ask_obs = observation(pomdp, :ask, state)
        
        # Ask observations should be in range 7-12
        @test all(o ∈ 7:12 for o in ask_obs.vals)
        @test length(ask_obs.vals) >= 1
    end
end

@testset "Reward Model Consistency" begin
    @testset "Reward Additivity" begin
        pomdp = SAR_MOMDP(
            reward_locs = [5],
            reward_vals = [20.0],
            reward_find = 100.0,
            false_found_penalty = -50.0,
            run_out_of_battery_penalty = -30.0,
            ask_cost = -5.0,
            ask_allowed = true
        )
        
        # Test that multiple reward components add correctly
        state_combo = (SAR_XState(5, 0), SAR_YState(5, 1.0))  # At reward loc, no battery, found target
        
        found_reward = reward(pomdp, state_combo, :found)
        expected_reward = pomdp.reward_find + pomdp.reward_vals[1] + pomdp.run_out_of_battery_penalty
        @test found_reward == expected_reward
        
        # Test ask at reward location with no battery
        ask_reward = reward(pomdp, state_combo, :ask)
        expected_ask = pomdp.ask_cost + pomdp.reward_vals[1] + pomdp.run_out_of_battery_penalty
        @test ask_reward == expected_ask
    end
    
    @testset "Reward Bounds" begin
        pomdp = SAR_MOMDP(
            reward_find = 1000.0,
            false_found_penalty = -1000.0,
            run_out_of_battery_penalty = -500.0,
            ask_cost = -10.0,
            reward_locs = [5],
            reward_vals = [50.0]
        )
        
        # Test that rewards stay within reasonable bounds
        states_to_test = [
            (SAR_XState(5, 10), SAR_YState(5, 1.0)),  # Best case
            (SAR_XState(3, 0), SAR_YState(5, 1.0)),   # Worst case
            (SAR_XState(1, 5), SAR_YState(7, 1.0))    # Normal case
        ]
        
        min_reward = Inf
        max_reward = -Inf
        
        for state in states_to_test
            for action in actions(pomdp)
                r = reward(pomdp, state, action)
                min_reward = min(min_reward, r)
                max_reward = max(max_reward, r)
            end
        end
        
        # Sanity check on reward bounds
        @test min_reward >= -2000.0  # Should not be too negative
        @test max_reward <= 2000.0   # Should not be too positive
        @test max_reward > min_reward
    end
end

@testset "Complete Episode Simulation" begin
    @testset "Episode Termination" begin
        pomdp = SAR_MOMDP(
            max_batt = 5,
            terminate_on_find = true,
            map_str = """ooo
                         ooo
                         ooo"""
        )
        
        # Simulate a short episode
        current_x = rand(initialstate_x(pomdp))
        current_y = rand(initialstate_y(pomdp))
        current_state = (current_x, current_y)
        
        total_reward = 0.0
        steps = 0
        max_steps = 20
        
        while !isterminal(pomdp, current_state) && steps < max_steps
            action = rand(actions(pomdp))
            
            # Get reward
            r = reward(pomdp, current_state, action)
            total_reward += r
            
            # Get next states
            x_trans = transition_x(pomdp, current_state, action)
            next_x = rand(x_trans)
            
            y_trans = transition_y(pomdp, current_state, action, next_x)
            next_y = rand(y_trans)
            
            # Get observation
            next_state = (next_x, next_y)
            obs_dist = observation(pomdp, action, next_state)
            obs = rand(obs_dist)
            
            # Verify observation is valid
            @test obs ∈ observations(pomdp)
            
            current_state = next_state
            steps += 1
        end
        
        # Episode should either terminate naturally or hit step limit
        @test steps <= max_steps
        @test isa(total_reward, Float64)
        
        if isterminal(pomdp, current_state)
            @test current_state[1].r_pos == 0
            @test current_state[1].batt_level == 0
        end
    end
    
    @testset "Policy Simulation" begin
        pomdp = SAR_MOMDP(
            max_batt = 10,
            ask_allowed = false,
            map_str = """oooo
                         oooo"""
        )
        
        # Simple random policy
        function random_policy(pomdp, state, obs)
            return rand(actions(pomdp))
        end
        
        # Run multiple episodes with random policy
        num_episodes = 5
        episode_rewards = Float64[]
        episode_lengths = Int[]
        
        for episode in 1:num_episodes
            current_x = rand(initialstate_x(pomdp))
            current_y = rand(initialstate_y(pomdp))
            current_state = (current_x, current_y)
            
            total_reward = 0.0
            steps = 0
            max_steps = 30
            
            while !isterminal(pomdp, current_state) && steps < max_steps
                # Get observation (for policy - though random policy doesn't use it)
                dummy_action = 1
                obs_dist = observation(pomdp, dummy_action, current_state)
                obs = rand(obs_dist)
                
                # Choose action
                action = random_policy(pomdp, current_state, obs)
                
                # Execute action
                r = reward(pomdp, current_state, action)
                total_reward += r
                
                x_trans = transition_x(pomdp, current_state, action)
                next_x = rand(x_trans)
                
                y_trans = transition_y(pomdp, current_state, action, next_x)
                next_y = rand(y_trans)
                
                current_state = (next_x, next_y)
                steps += 1
            end
            
            push!(episode_rewards, total_reward)
            push!(episode_lengths, steps)
        end
        
        # Verify episodes completed
        @test length(episode_rewards) == num_episodes
        @test length(episode_lengths) == num_episodes
        @test all(length >= 1 for length in episode_lengths)
        @test all(isfinite(reward) for reward in episode_rewards)
    end
end

@testset "Parameter Validation" begin
    @testset "Invalid Parameters" begin
        # Test that invalid parameters are caught
        @test_throws AssertionError SAR_MOMDP(trans_prob = 0.5)  # Non-1.0 trans_prob not supported
        
        # Test mismatched reward arrays
        @test_throws AssertionError SAR_MOMDP(
            reward_locs = [1, 2],
            reward_vals = [10.0]  # Length mismatch
        )
        
        # Test invalid suggestion type distribution
        @test_throws AssertionError SAR_MOMDP(
            sugg_types = [1.0, 2.0],
            init_sugg_type_dist = [0.3, 0.3]  # Doesn't sum to 1
        )
    end
    
    @testset "Edge Case Parameters" begin
        # Test with minimal battery
        pomdp_min_batt = SAR_MOMDP(max_batt = 1)
        @test isa(pomdp_min_batt, SAR_MOMDP)
        @test pomdp_min_batt.max_batt == 1
        
        # Test with single cell map
        pomdp_single = SAR_MOMDP(map_str = "o")
        @test isa(pomdp_single, SAR_MOMDP)
        @test get_prop(pomdp_single.mg, :num_grid_pos) == 1
        
        # Test with extreme probabilities
        pomdp_extreme = SAR_MOMDP(
            adj_no_detection_prob = 1.0,
            same_cell_detection_prob = 0.0,
            rescuee_move_probability = 1.0
        )
        @test isa(pomdp_extreme, SAR_MOMDP)
    end
end 
