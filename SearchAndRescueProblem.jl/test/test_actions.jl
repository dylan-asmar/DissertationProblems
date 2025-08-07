# Test action-related functions

@testset "Action Functions" begin
    @testset "Basic Action Functions - No Ask" begin
        pomdp = SAR_MOMDP(ask_allowed = false)
        
        @testset "actions" begin
            action_list = actions(pomdp)
            @test isa(action_list, Vector{Int})
            @test length(action_list) == 6  # No ask action
            @test action_list == [1, 2, 3, 4, 5, 6]
        end
        
        @testset "num_actions" begin
            @test SearchAndRescueProblem.num_actions(pomdp) == 6
        end
        
        @testset "actionindex with integers" begin
            for a in 1:6
                @test actionindex(pomdp, a) == a
            end
            
            # Test invalid action indices
            @test_throws AssertionError actionindex(pomdp, 0)
            @test_throws AssertionError actionindex(pomdp, 7)
            @test_throws AssertionError actionindex(pomdp, 8)
        end
        
        @testset "actionindex with symbols" begin
            @test actionindex(pomdp, :north) == 1
            @test actionindex(pomdp, :east) == 2
            @test actionindex(pomdp, :south) == 3
            @test actionindex(pomdp, :west) == 4
            @test actionindex(pomdp, :stay) == 5
            @test actionindex(pomdp, :found) == 6
            
            # Test that ask is not allowed
            @test_throws AssertionError actionindex(pomdp, :ask)
            
            # Test invalid symbols
            @test_throws AssertionError actionindex(pomdp, :invalid)
            @test_throws AssertionError actionindex(pomdp, :up)
        end
    end
    
    @testset "Basic Action Functions - With Ask" begin
        pomdp = SAR_MOMDP(ask_allowed = true)
        
        @testset "actions" begin
            action_list = actions(pomdp)
            @test isa(action_list, Vector{Int})
            @test length(action_list) == 7  # With ask action
            @test action_list == [1, 2, 3, 4, 5, 6, 7]
        end
        
        @testset "num_actions" begin
            @test SearchAndRescueProblem.num_actions(pomdp) == 7
        end
        
        @testset "actionindex with integers" begin
            for a in 1:7
                @test actionindex(pomdp, a) == a
            end
            
            # Test invalid action indices
            @test_throws AssertionError actionindex(pomdp, 0)
            @test_throws AssertionError actionindex(pomdp, 8)
        end
        
        @testset "actionindex with symbols" begin
            @test actionindex(pomdp, :north) == 1
            @test actionindex(pomdp, :east) == 2
            @test actionindex(pomdp, :south) == 3
            @test actionindex(pomdp, :west) == 4
            @test actionindex(pomdp, :stay) == 5
            @test actionindex(pomdp, :found) == 6
            @test actionindex(pomdp, :ask) == 7  # Now allowed
            
            # Test invalid symbols
            @test_throws AssertionError actionindex(pomdp, :invalid)
        end
    end
end

@testset "Action Consistency" begin
    @testset "Symbol-Integer Mapping Consistency" begin
        pomdp_with_ask = SAR_MOMDP(ask_allowed = true)
        pomdp_without_ask = SAR_MOMDP(ask_allowed = false)
        
        # Test basic actions (should be consistent regardless of ask_allowed)
        basic_actions = [:north, :east, :south, :west, :stay, :found]
        for action_sym in basic_actions
            idx_with_ask = actionindex(pomdp_with_ask, action_sym)
            idx_without_ask = actionindex(pomdp_without_ask, action_sym)
            @test idx_with_ask == idx_without_ask
            
            # Test that the mapping is consistent with ACTIONS_DICT
            @test idx_with_ask == SearchAndRescueProblem.ACTIONS_DICT[action_sym]
        end
        
        # Test ask action specifically
        @test actionindex(pomdp_with_ask, :ask) == SearchAndRescueProblem.ACTIONS_DICT[:ask]
    end
    
    @testset "Action Range Validation" begin
        pomdp_no_ask = SAR_MOMDP(ask_allowed = false)
        pomdp_with_ask = SAR_MOMDP(ask_allowed = true)
        
        # Test that all actions in the range are valid
        for a in actions(pomdp_no_ask)
            @test actionindex(pomdp_no_ask, a) == a
        end
        
        for a in actions(pomdp_with_ask)
            @test actionindex(pomdp_with_ask, a) == a
        end
    end
end

@testset "Action Names and Display" begin
    @testset "ACTION_NAMES consistency" begin
        # Test that ACTION_NAMES is consistent with ACTIONS_DICT
        for (sym, idx) in SearchAndRescueProblem.ACTIONS_DICT
            @test haskey(SearchAndRescueProblem.ACTION_NAMES, idx)
            # Test that the name makes sense (basic check)
            @test isa(SearchAndRescueProblem.ACTION_NAMES[idx], String)
            @test length(SearchAndRescueProblem.ACTION_NAMES[idx]) > 0
        end
        
        # Test specific mappings
        @test SearchAndRescueProblem.ACTION_NAMES[SearchAndRescueProblem.ACTIONS_DICT[:north]] == "North"
        @test SearchAndRescueProblem.ACTION_NAMES[SearchAndRescueProblem.ACTIONS_DICT[:east]] == "East"
        @test SearchAndRescueProblem.ACTION_NAMES[SearchAndRescueProblem.ACTIONS_DICT[:south]] == "South"
        @test SearchAndRescueProblem.ACTION_NAMES[SearchAndRescueProblem.ACTIONS_DICT[:west]] == "West"
        @test SearchAndRescueProblem.ACTION_NAMES[SearchAndRescueProblem.ACTIONS_DICT[:stay]] == "Stay"
        @test SearchAndRescueProblem.ACTION_NAMES[SearchAndRescueProblem.ACTIONS_DICT[:found]] == "Found"
        @test SearchAndRescueProblem.ACTION_NAMES[SearchAndRescueProblem.ACTIONS_DICT[:ask]] == "Ask"
    end
end

@testset "Edge Cases and Error Handling" begin
    pomdp_no_ask = SAR_MOMDP(ask_allowed = false)
    pomdp_with_ask = SAR_MOMDP(ask_allowed = true)
    
    @testset "Invalid Action Indices" begin
        # Test boundary conditions
        @test_throws AssertionError actionindex(pomdp_no_ask, -1)
        @test_throws AssertionError actionindex(pomdp_no_ask, 0)
        @test_throws AssertionError actionindex(pomdp_no_ask, 7)  # Ask not allowed
        @test_throws AssertionError actionindex(pomdp_no_ask, 100)
        
        @test_throws AssertionError actionindex(pomdp_with_ask, -1)
        @test_throws AssertionError actionindex(pomdp_with_ask, 0)
        @test_throws AssertionError actionindex(pomdp_with_ask, 8)
        @test_throws AssertionError actionindex(pomdp_with_ask, 100)
    end
    
    @testset "Invalid Action Symbols" begin
        invalid_symbols = [:up, :down, :left, :right, :invalid, :stop, Symbol("")]
        
        for sym in invalid_symbols
            @test_throws AssertionError actionindex(pomdp_no_ask, sym)
            @test_throws AssertionError actionindex(pomdp_with_ask, sym)
        end
    end
    
    @testset "Ask Action Restrictions" begin
        # When ask_allowed = false, asking should throw an error
        @test_throws AssertionError actionindex(pomdp_no_ask, :ask)
        
        # When ask_allowed = true, asking should work
        @test actionindex(pomdp_with_ask, :ask) == 7
    end
end

@testset "Action Space Properties" begin
    @testset "Action Space Size Consistency" begin
        pomdp_no_ask = SAR_MOMDP(ask_allowed = false)
        pomdp_with_ask = SAR_MOMDP(ask_allowed = true)
        
        # Test that action space sizes are correct
        @test length(actions(pomdp_no_ask)) == SearchAndRescueProblem.num_actions(pomdp_no_ask)
        @test length(actions(pomdp_with_ask)) == SearchAndRescueProblem.num_actions(pomdp_with_ask)
        
        # Test that ask_allowed affects the size correctly
        @test SearchAndRescueProblem.num_actions(pomdp_with_ask) == SearchAndRescueProblem.num_actions(pomdp_no_ask) + 1
        
        # Test that all actions are unique
        @test length(unique(actions(pomdp_no_ask))) == length(actions(pomdp_no_ask))
        @test length(unique(actions(pomdp_with_ask))) == length(actions(pomdp_with_ask))
    end
    
    @testset "Action Completeness" begin
        pomdp_no_ask = SAR_MOMDP(ask_allowed = false)
        pomdp_with_ask = SAR_MOMDP(ask_allowed = true)
        
        # Test that actions cover the expected range
        @test minimum(actions(pomdp_no_ask)) == 1
        @test maximum(actions(pomdp_no_ask)) == 6
        
        @test minimum(actions(pomdp_with_ask)) == 1
        @test maximum(actions(pomdp_with_ask)) == 7
        
        # Test that all integers in range are included
        @test actions(pomdp_no_ask) == collect(1:6)
        @test actions(pomdp_with_ask) == collect(1:7)
    end
end 
