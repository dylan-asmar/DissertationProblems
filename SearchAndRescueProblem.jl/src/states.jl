function MOMDPs.states_x(problem::SAR_MOMDP)
    num_grid_pos = get_prop(problem.mg, :num_grid_pos)
    total_num_x_states = (num_grid_pos * (problem.max_batt + 1)) + 1
    statesX = Vector{SAR_XState}(undef, total_num_x_states)
    statesX[1:end-1] = vec([SAR_XState(i, j) for j in 0:problem.max_batt for i in 1:num_grid_pos])
    statesX[end] = SAR_XState(0, 0)
    return statesX
end

function MOMDPs.stateindex_x(problem::SAR_MOMDP, x::SAR_XState)
    return MOMDPs.stateindex_x(problem, (x, SAR_YState(1, 1)))
end

function MOMDPs.stateindex_x(problem::SAR_MOMDP, s::SAR_MOMDPState)
    r_pos = s[1].r_pos
    batt_level = s[1].batt_level
    batt_level_idx = batt_level + 1
    
    num_grid_pos = get_prop(problem.mg, :num_grid_pos)
    total_num_x_states = (num_grid_pos * (problem.max_batt + 1)) + 1
    
    if r_pos == 0
        @assert batt_level == 0 "Invalid robot position: $r_pos with battery level: $batt_level"
        return total_num_x_states
    end
    
    @assert r_pos > 0 && r_pos <= num_grid_pos "Invalid robot position: $r_pos"
    @assert batt_level_idx > 0 && batt_level_idx <= problem.max_batt + 1 "Invalid battery level: $batt_level"
    
    return LinearIndices((num_grid_pos, problem.max_batt + 1))[r_pos, batt_level_idx]
end


function MOMDPs.states_y(problem::SAR_MOMDP)
    num_grid_pos = get_prop(problem.mg, :num_grid_pos)
    num_sugg_types = length(problem.sugg_types)
    return vec([SAR_YState(i, j) for j in 1:num_sugg_types for i in 1:num_grid_pos])
end

function MOMDPs.stateindex_y(problem::SAR_MOMDP, y::SAR_YState)
    return MOMDPs.stateindex_y(problem, (SAR_XState(1, 1), y))
end

function MOMDPs.stateindex_y(problem::SAR_MOMDP, s::SAR_MOMDPState)
    t_pos = s[2].t_pos
    sugg_type = s[2].sugg_type

    sugg_type_idx = findfirst(isequal(sugg_type), problem.sugg_types)
    
    num_grid_pos = get_prop(problem.mg, :num_grid_pos)
    num_sugg_types = length(problem.sugg_types)

    return LinearIndices((num_grid_pos, num_sugg_types))[t_pos, sugg_type_idx]
end

POMDPs.isterminal(::SAR_MOMDP, s::SAR_MOMDPState) = s[1].r_pos == 0
MOMDPs.initialstate_x(problem::SAR_MOMDP) = Deterministic(SAR_XState(problem.robot_init_pos, problem.max_batt))
MOMDPs.initialstate_y(problem::SAR_MOMDP) = problem.initial_state_y_dist
MOMDPs.initialstate_y(problem::SAR_MOMDP, x::SAR_XState) = problem.initial_state_y_dist
