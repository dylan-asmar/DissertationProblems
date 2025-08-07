function POMDPs.reward(problem::SAR_MOMDP, s::SAR_MOMDPState, a::Symbol)
    return POMDPs.reward(problem, s, POMDPs.actionindex(problem, a))
end

function POMDPs.reward(problem::SAR_MOMDP, s::SAR_MOMDPState, a::Int)
    if isterminal(problem, s)
        return 0.0
    end
    
    reward_running = 0.0
    
    if a == ACTIONS_DICT[:ask]
        reward_running += problem.ask_cost
    end
    
    r_pos = s[1].r_pos
    start_r_pos = problem.robot_init_pos
    
    if s[1].batt_level == 0 && r_pos != start_r_pos
        reward_running += problem.run_out_of_battery_penalty
    end

    # If battery is 0 and at home, but did not charge "stay"
    if s[1].batt_level == 0 && r_pos == start_r_pos && a != ACTIONS_DICT[:stay]
        reward_running += problem.run_out_of_battery_penalty
    end
    
    if r_pos in problem.reward_locs
        rwd_idx = findfirst(isequal(r_pos), problem.reward_locs)
        reward_running += problem.reward_vals[rwd_idx]
    end
    
    if a == ACTIONS_DICT[:found]
        if r_pos == s[2].t_pos
            reward_running += problem.reward_find
        else
            reward_running += problem.false_found_penalty
        end
    end

    return reward_running
end
