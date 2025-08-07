# Test types and constructors

@testset "Basic Types" begin
    @testset "SAR_XState" begin
        x_state = SAR_XState(5, 10)
        @test x_state.r_pos == 5
        @test x_state.batt_level == 10
        
        # Test terminal state
        terminal_x = SAR_XState(0, 0)
        @test terminal_x.r_pos == 0
        @test terminal_x.batt_level == 0
    end
    
    @testset "SAR_YState" begin
        y_state = SAR_YState(3, 1.0)
        @test y_state.t_pos == 3
        @test y_state.sugg_type == 1.0
        
        y_state2 = SAR_YState(7, 2.5)
        @test y_state2.t_pos == 7
        @test y_state2.sugg_type == 2.5
    end
    
    @testset "SAR_MOMDPState" begin
        x_state = SAR_XState(5, 10)
        y_state = SAR_YState(3, 1.0)
        state = (x_state, y_state)
        
        @test state[1] == x_state
        @test state[2] == y_state
        @test state[1].r_pos == 5
        @test state[1].batt_level == 10
        @test state[2].t_pos == 3
        @test state[2].sugg_type == 1.0
    end
end

@testset "Action Constants" begin
    @test SearchAndRescueProblem.ACTIONS_DICT[:north] == 1
    @test SearchAndRescueProblem.ACTIONS_DICT[:east] == 2
    @test SearchAndRescueProblem.ACTIONS_DICT[:south] == 3
    @test SearchAndRescueProblem.ACTIONS_DICT[:west] == 4
    @test SearchAndRescueProblem.ACTIONS_DICT[:stay] == 5
    @test SearchAndRescueProblem.ACTIONS_DICT[:found] == 6
    @test SearchAndRescueProblem.ACTIONS_DICT[:ask] == 7
    
    @test SearchAndRescueProblem.ACTION_NAMES[1] == "North"
    @test SearchAndRescueProblem.ACTION_NAMES[2] == "East"
    @test SearchAndRescueProblem.ACTION_NAMES[3] == "South"
    @test SearchAndRescueProblem.ACTION_NAMES[4] == "West"
    @test SearchAndRescueProblem.ACTION_NAMES[5] == "Stay"
    @test SearchAndRescueProblem.ACTION_NAMES[6] == "Found"
    @test SearchAndRescueProblem.ACTION_NAMES[7] == "Ask"
end

@testset "SAR_MOMDP Constructor" begin
    @testset "Default Constructor" begin
        pomdp = SAR_MOMDP()
        
        @test pomdp.robot_init_pos == 1
        @test pomdp.trans_prob == 1.0
        @test pomdp.reward_find == 1000.0
        @test pomdp.run_out_of_battery_penalty == -900.0
        @test pomdp.false_found_penalty == -1000.0
        @test pomdp.max_batt == 20
        @test pomdp.terminate_on_find == true
        @test pomdp.adj_no_detection_prob == 0.0
        @test pomdp.same_cell_detection_prob == 1.0
        @test pomdp.rescuee_move_probability == 0.0
        @test pomdp.ask_allowed == false
        @test pomdp.ask_cost == -1.0
        @test pomdp.sugg_types == [1.0]
        @test pomdp.sugg_trans_prob == 0.0
        @test pomdp.discount_factor == 0.95
        
        # Test that metagraph was created
        @test isa(pomdp.mg, MetaDiGraph)
        @test get_prop(pomdp.mg, :num_grid_pos) > 0
        
        # Test distance matrix
        @test isa(pomdp.dist_matrix, Matrix{Float64})
        @test size(pomdp.dist_matrix, 1) == size(pomdp.dist_matrix, 2)
        @test size(pomdp.dist_matrix, 1) == get_prop(pomdp.mg, :num_grid_pos)
    end
    
    @testset "Custom Parameters" begin
        custom_map = """oooo
                        oooo
                        oooo"""
        
        pomdp = SAR_MOMDP(
            map_str = custom_map,
            robot_init_pos = 2,
            reward_locs = [5, 8],
            reward_vals = [10.0, 20.0],
            reward_find = 500.0,
            max_batt = 15,
            terminate_on_find = false,
            ask_allowed = true,
            ask_cost = -5.0,
            sugg_types = [1.0, 2.0],
            discount_factor = 0.9
        )
        
        @test pomdp.robot_init_pos == 2
        @test pomdp.reward_locs == [5, 8]
        @test pomdp.reward_vals == [10.0, 20.0]
        @test pomdp.reward_find == 500.0
        @test pomdp.max_batt == 15
        @test pomdp.terminate_on_find == false
        @test pomdp.ask_allowed == true
        @test pomdp.ask_cost == -5.0
        @test pomdp.sugg_types == [1.0, 2.0]
        @test pomdp.discount_factor == 0.9
        
        @test get_prop(pomdp.mg, :num_grid_pos) == 12  # 3x4 grid
    end
    
    @testset "Custom Initial State Distribution" begin
        pomdp = SAR_MOMDP()
        num_grid_pos = get_prop(pomdp.mg, :num_grid_pos)
        
        # Test that initial Y distribution was created properly
        @test isa(pomdp.initial_state_y_dist, SparseCat)
        @test length(pomdp.initial_state_y_dist.vals) == num_grid_pos - 1  # Excluding robot init pos
        @test isapprox(sum(pomdp.initial_state_y_dist.probs), 1.0, atol=1e-6)
        
        # All target positions should be different from robot initial position
        for y_state in pomdp.initial_state_y_dist.vals
            @test y_state.t_pos != pomdp.robot_init_pos
            @test y_state.sugg_type ∈ pomdp.sugg_types
        end
    end
end

@testset "Map Creation" begin
    @testset "Valid Maps" begin
        simple_map = """oo
                        oo"""
        mg = SearchAndRescueProblem.create_metagraph_from_map(simple_map)
        
        @test isa(mg, MetaDiGraph)
        @test get_prop(mg, :num_grid_pos) == 4
        @test get_prop(mg, :nrows) == 2
        @test get_prop(mg, :ncols) == 2
        
        # Test node mappings
        node_mapping = get_prop(mg, :node_mapping)
        node_pos_mapping = get_prop(mg, :node_pos_mapping)
        
        @test length(node_mapping) == 4
        @test length(node_pos_mapping) == 4
        
        # Test that mappings are consistent
        for (pos, node) in node_mapping
            @test node_pos_mapping[node] == pos
        end
    end
    
    @testset "Map with Walls" begin
        map_with_walls = """oxo
                           ooo
                           oxo"""
        mg = SearchAndRescueProblem.create_metagraph_from_map(map_with_walls)
        
        @test get_prop(mg, :num_grid_pos) == 7  # 5 open spaces
        @test get_prop(mg, :nrows) == 3
        @test get_prop(mg, :ncols) == 3
    end
    
    @testset "Invalid Maps" begin
        # Test invalid characters
        map_str_invalid = """ooz"""
        @test_throws ErrorException SAR_MOMDP(map_str = map_str_invalid)
        
        # Test non-rectangular map (this should work but let's verify it doesn't crash)
        # Actually, the current implementation should throw an error for non-rectangular maps
        @test_throws AssertionError SearchAndRescueProblem.create_metagraph_from_map("oo\nooo")
    end
end

@testset "Helper Functions" begin
    @testset "get_init_y_dist" begin
        num_grid_pos = 5
        robot_init_pos = 3
        sugg_types = [1.0, 2.0]
        init_sugg_type_dist = [0.6, 0.4]
        
        y_dist = SearchAndRescueProblem.get_init_y_dist(num_grid_pos, robot_init_pos, sugg_types, init_sugg_type_dist)
        
        @test isa(y_dist, SparseCat)
        @test length(y_dist.vals) == (num_grid_pos - 1) * length(sugg_types)  # Excluding robot pos
        @test isapprox(sum(y_dist.probs), 1.0, atol=1e-6)
        
        # Check that robot initial position is excluded
        for y_state in y_dist.vals
            @test y_state.t_pos != robot_init_pos
            @test y_state.sugg_type ∈ sugg_types
        end
        
        # Test with robot_init_pos = 0 (no exclusion)
        y_dist_no_exclude = SearchAndRescueProblem.get_init_y_dist(num_grid_pos, 0, sugg_types, init_sugg_type_dist)
        @test length(y_dist_no_exclude.vals) == num_grid_pos * length(sugg_types)
    end
end 
