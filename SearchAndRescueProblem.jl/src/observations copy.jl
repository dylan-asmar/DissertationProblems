"""
    observations(m::SAR_POMDP)

Retrieve observations in TargetSearch observation space

The the observations are ordered as follows:
    1: The target is not observed
    2: The target is in same grid cell as robot
    3: The target is to the north of the robot
    4: The target is to the east of the robot
    5: The target is to the south of the robot
    6: The target is to the west of the robot
    7-12: If ask_allowed is true, observations correspond to the 5 actions
        7: North
        8: East
        9: South
        10: West
        11: Stay 
        12: Found
"""
POMDPs.observations(problem::SAR_MOMDP) = collect(1:num_observations(problem)) 
POMDPs.obsindex(problem::SAR_MOMDP, o::Int) = o in 1:num_observations(problem) ? o : error("Invalid observation index: $o")

const DIR_TO_INDEX = Dict(:north => 1, :east => 2, :south => 3, :west => 4)
const INDEX_TO_DIR = Dict(1 => :north, 2 => :east, 3 => :south, 4 => :west)
const OPPOSITE_DIR = Dict(:north => :south, :east => :west, :south => :north, :west => :east)

function POMDPs.observation(problem::SAR_MOMDP, a::Symbol, sp::SAR_MOMDPState)
    return POMDPs.observation(problem, actionindex(problem, a), sp)
end
function POMDPs.observation(problem::SAR_MOMDP, a::Int, sp::SAR_MOMDPState)

    if sp[1].r_pos == 0
        return SparseCat([1], [1.0])
    end
    
    if a == ACTIONS_DICT[:ask]
        @assert problem.ask_allowed "Ask action is not allowed"
        
        # The agent asks for a suggestion
        x_idx = stateindex_x(problem, sp[1])
        y_idx = sp[2].t_pos # Ask Q matrix only has one suggestion type
        Qsa = problem.Q_ask_array[x_idx, y_idx, :]
        Qsa_max = maximum(Qsa)
        probs = exp.(sp[2].sugg_type .* (Qsa .- Qsa_max))
        probs = probs ./ sum(probs)
        vals = collect(7:num_observations(problem))
        return SparseCat(vals, probs)
    end 
    
    move_bool_vec = move_bool_vector(problem, sp[1].r_pos)
    num_moves = sum(move_bool_vec)
    obs_vals = collect(1:6)
    
    # Further away, than 1 grid cell, all detects are FP
    if problem.dist_matrix[sp[1].r_pos, sp[2].t_pos] > 1.0 
        adj_probs = fill(problem.fp_win_1 / num_moves, 4)
        adj_probs[.!move_bool_vec] .= 0.0
        same_cell_prob = problem.fp_same
        no_detect_prob = 1.0 - problem.fp_same - problem.fp_win_1
        probs = [no_detect_prob, same_cell_prob, adj_probs...]
        return SparseCat(obs_vals[probs .> 0.0], probs[probs .> 0.0])
    end
    
    # Target and robot in same grid cell. TPR for same, FP for adj
    if sp[1].r_pos == sp[2].t_pos 
        adj_probs = fill(problem.fp_win_1 / num_moves, 4)
        adj_probs[.!move_bool_vec] .= 0.0
        
        # True positive for same cell
        same_cell_prob = problem.same_cell_detection_prob
        
        # No false positive and no detection
        no_detect_prob = 1.0 - problem.same_cell_detection_prob - problem.fp_win_1
        
        probs = [no_detect_prob, same_cell_prob, adj_probs...]
        
        return SparseCat(obs_vals[probs .> 0.0], probs[probs .> 0.0])
    end
    
    # Target and robot within one grid cell of each other 
    if problem.dist_matrix[sp[1].r_pos, sp[2].t_pos] == 1.0 
        targetloc = get_target_direction(problem, sp[1].r_pos, sp[2].t_pos)
        opposite_dir = OPPOSITE_DIR[targetloc]
        
        moves_not_in_dir_nor_opp = move_bool_vector(problem, sp[1].r_pos)
        moves_not_in_dir_nor_opp[DIR_TO_INDEX[targetloc]] = false
        moves_not_in_dir_nor_opp[DIR_TO_INDEX[opposite_dir]] = false
        
        ndp = problem.adj_no_detection_prob
        in_dir_prob = (1.0 - ndp) * 0.5
        adj_prob = (1.0 - ndp) * 0.25
        
        adj_probs = fill(0.0, 4)
        adj_probs[moves_not_in_dir_nor_opp] .= adj_prob # w/in 1, but wrong direction
        adj_probs[DIR_TO_INDEX[targetloc]] = in_dir_prob # True positive for in direction
        
        same_cell_prob = problem.fp_same # False positive for same cell
        
        # No false positive and no detection
        no_detect_prob = 1.0 - same_cell_prob - sum(adj_probs)
        
        probs = [no_detect_prob, same_cell_prob, adj_probs...]
        
        return SparseCat(obs_vals[probs .> 0.0], probs[probs .> 0.0])
    end

    error("Should not make it here")
end


function num_observations(problem::SAR_MOMDP)
    if problem.ask_allowed
        return 12 # 6 + 6 actions
    else
        return 6 # 6 observations
    end
end

# Only works if target is within one grid cell of robot
function get_target_direction(problem::SAR_MOMDP, r_pos::Int, t_pos::Int)::Symbol
    for n_i in neighbors(problem.mg, r_pos)
        if n_i == t_pos
            return get_prop(problem.mg, r_pos, n_i, :action)
        end
    end
    return :none
end

function move_bool_vector(problem::SAR_MOMDP, r_pos::Int)
    neights = neighbors(problem.mg, r_pos)
    vec_of_actions = [get_prop(problem.mg, r_pos, n_i, :action) for n_i in neights]
    bool_vec = fill(false, 4) # north, east, south, west
    for a in vec_of_actions
        bool_vec[DIR_TO_INDEX[a]] = true
    end
    return bool_vec
end
