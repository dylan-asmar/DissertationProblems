function MOMDPs.transition_x(problem::SAR_MOMDP, s::SAR_MOMDPState, a::Symbol)
    return MOMDPs.transition_x(problem, s, actionindex(problem, a))
end
function MOMDPs.transition_x(problem::SAR_MOMDP, s::SAR_MOMDPState, a::Int)::SparseCat{Vector{SAR_XState}, Vector{Float64}}
    r_pos = s[1].r_pos
    batt_level = s[1].batt_level
    
    if problem.allow_charging && a == ACTIONS_DICT[:stay] && r_pos == problem.robot_init_pos
        new_batt_level = min(problem.max_batt, batt_level + problem.charge_rate)
    else
        new_batt_level = batt_level - 1
    end    
    
    if r_pos == 0 || new_batt_level < 0
        return SparseCat([SAR_XState(0, 0)], [1.0])
    end
    
    if r_pos == s[2].t_pos && a == ACTIONS_DICT[:found]
        return SparseCat([SAR_XState(0, 0)], [1.0])
    end
    
    new_r_pos = move_direction(problem, r_pos, a)
    return SparseCat([SAR_XState(new_r_pos, new_batt_level)], [1.0])
end

function MOMDPs.transition_y(problem::SAR_MOMDP, s::SAR_MOMDPState, ::Int, ::SAR_XState)
    t_pos = s[2].t_pos
    sugg_type = s[2].sugg_type
    r_pos = s[1].r_pos
    if r_pos == 0
        return SparseCat([SAR_YState(t_pos, sugg_type)], [1.0])
    end
    
    sugg_probs = Vector{Float64}(undef, length(problem.sugg_types))
    
    for (i, sugg_type_i) in enumerate(problem.sugg_types)
        if sugg_type_i == sugg_type
            p = 1 - problem.sugg_trans_prob
        else
            p = problem.sugg_trans_prob / (length(problem.sugg_types) - 1)
        end
        sugg_probs[i] = p
    end
    
    if problem.rescuee_move_probability == 0.0 || t_pos == r_pos
        # No rescuee movement or target and robot are in the same position, so the rescuee 
        # does not move (idea is the rescuee sees the robot and stays, hoping it sees them)
        new_y_states = [SAR_YState(t_pos, sugg_type_i) for sugg_type_i in problem.sugg_types]
        return SparseCat(new_y_states[sugg_probs .> 0.0], sugg_probs[sugg_probs .> 0.0])
    end
    
    if isempty(problem.rescuee_move_locations)
       # The rescuee moves randomly with probability of problem.rescuee_move_probability
       poss_locations = deepcopy(neighbors(problem.mg, t_pos))
       location_probs = [problem.rescuee_move_probability / length(poss_locations) for _ in poss_locations]
       push!(poss_locations, t_pos)
       push!(location_probs, 1 - problem.rescuee_move_probability)
    elseif t_pos in problem.rescuee_move_locations
        poss_locations = [t_pos]
        location_probs = [1.0]
    else
        # Move toward the closest move location with probability of rescuee_move_probability
        # if two locations are equally close, have equal probability of moving to either
        neighs = deepcopy(neighbors(problem.mg, t_pos))
        dists_to_move_locs = [minimum(problem.dist_matrix[n_i, m_i] for m_i in problem.rescuee_move_locations) for n_i in neighs]
        min_dist = minimum(dists_to_move_locs)
        poss_locations = neighs[dists_to_move_locs .== min_dist]
        location_probs = [problem.rescuee_move_probability / length(poss_locations) for _ in poss_locations]
        push!(poss_locations, t_pos)
        push!(location_probs, 1 - problem.rescuee_move_probability)
    end
    
    new_y_states = Vector{SAR_YState}(undef, length(poss_locations) * length(problem.sugg_types))
    new_probs = Vector{Float64}(undef, length(poss_locations) * length(problem.sugg_types))
    cnt = 0
    for (ii, sugg_type_i) in enumerate(problem.sugg_types)
        for (jj, poss_location) in enumerate(poss_locations)
            cnt += 1
            new_y_states[cnt] = SAR_YState(poss_location, sugg_type_i)
            new_probs[cnt] = location_probs[jj] * sugg_probs[ii]
        end
    end
    return SparseCat(new_y_states[new_probs .> 0.0], new_probs[new_probs .> 0.0])
end


"""
Finds the neighbors of the current node and checks if the action is valid (edge with 
    corresponding action exists). If so, returns the node index of the valid transition.
"""
function move_direction(problem::SAR_MOMDP, v::Int, a::Int)::Int
    neighs = neighbors(problem.mg, v)
    for n_i in neighs
        try
            if ACTIONS_DICT[get_prop(problem.mg, v, n_i, :action)] == a
                return n_i
            end
        catch e
            @info "Error in move_direction" v a n_i
            rethrow(e)
        end
    end
    return v
end
