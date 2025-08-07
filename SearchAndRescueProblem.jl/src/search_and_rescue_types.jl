struct SAR_XState
    r_pos::Int
    batt_level::Int
end

struct SAR_YState
    t_pos::Int
    sugg_type::Float64
end

const SAR_MOMDPState = Tuple{SAR_XState, SAR_YState}

const ACTIONS_DICT = Dict(:north => 1, :east => 2, :south => 3, :west => 4, :stay => 5, 
    :found => 6, :ask => 7)
const ACTION_NAMES = Dict(1 => "North", 2 => "East", 3 => "South", 4 => "West", 5 => "Stay", 
    6 => "Found", 7 => "Ask")


struct SAR_MOMDP <: MOMDP{SAR_XState, SAR_YState, Int, Int}
    mg::MetaDiGraph
    dist_matrix::Matrix{Float64}
    robot_init_pos::Int
    trans_prob::Float64
    reward_locs::Vector{Int}
    reward_vals::Vector{Float64}
    reward_find::Float64
    run_out_of_battery_penalty::Float64
    false_found_penalty::Float64
    max_batt::Int
    terminate_on_find::Bool
    allow_charging::Bool
    charge_rate::Int
    adj_no_detection_prob::Float64
    same_cell_detection_prob::Float64
    fp_same::Float64
    fp_win_1::Float64
    initial_state_y_dist::SparseCat{Vector{SAR_YState}, Vector{Float64}}
    rescuee_move_probability::Float64
    rescuee_move_locations::Vector{Int}
    Q_ask_array::Array{Float64, 3}
    ask_allowed::Bool
    ask_cost::Float64
    sugg_types::Vector{Float64}
    sugg_trans_prob::Float64
    init_sugg_type_dist::Vector{Float64}
    discount_factor::Float64
end


function SAR_MOMDP(;
    map_str::String = """ooooo
                         ooooo
                         ooooo
                         ooooo
                         ooooo
                         """,
    robot_init_pos::Int = 1,
    trans_prob::Float64 = 1.0,
    reward_locs::Vector{Int} = Int[],
    reward_vals::Vector{Float64} = Float64[],
    reward_find::Float64 = 1000.0,
    run_out_of_battery_penalty::Float64 = -900.0,
    false_found_penalty::Float64 = -1000.0,
    max_batt::Int = 20,
    terminate_on_find::Bool = true,
    allow_charging::Bool = false,
    charge_rate::Int = 4,
    adj_no_detection_prob::Float64 = 0.0,
    same_cell_detection_prob::Float64 = 1.0,
    fp_same::Float64 = 0.0,
    fp_win_1::Float64 = 0.0,
    initial_state_y_dist::Union{SparseCat{Vector{SAR_YState}, Vector{Float64}}, Nothing} = nothing,
    rescuee_move_probability::Float64 = 0.0,
    rescuee_move_locations::Vector{Int} = Int[],
    Q_ask_array::Union{Array{Float64, 3}, Nothing} = nothing,
    ask_allowed::Bool = false,
    ask_cost::Float64 = -1.0,
    sugg_types::Vector{Float64} = [1.0],
    sugg_trans_prob::Float64 = 0.0,
    init_sugg_type_dist::Union{Vector{Float64}, Nothing} = nothing,
    discount_factor::Float64 = 0.95
)

    @assert trans_prob == 1.0 "Non 1.0 transition probability is not supported"

    # Remove whitespace from map_str but leaeve line breaks and check for valid charactors
    map_str = replace(map_str, r"[ \t]+" => "")
    if !all(c -> c ∈ ('x', 'o', '\n'), map_str)
        error("Invalid charactor in map_str. Only 'x', 'o', and '\\n' are allowed.")
    end

    # Create metagraph
    mg = create_metagraph_from_map(map_str)

    num_grid_pos = get_prop(mg, :num_grid_pos)
    
    # Create distance matrix for the metagraph
    dist_matrix = floyd_warshall_shortest_paths(mg).dists

    num_q_actions = length(ACTIONS_DICT) - 1 # -1 for the ask action
    
    if isnothing(Q_ask_array)
        Q_ask_array = zeros(num_grid_pos * (max_batt + 1) + 1, num_grid_pos, num_q_actions)
    end 
    
    assert_msg = "Q_ask_array must have size $(num_grid_pos * (max_batt + 1) + 1) x $(num_grid_pos) x $num_q_actions, got $(size(Q_ask_array))"
    @assert size(Q_ask_array)[1] == num_grid_pos * (max_batt + 1) + 1 assert_msg
    @assert size(Q_ask_array)[2] == num_grid_pos assert_msg
    @assert size(Q_ask_array)[3] == num_q_actions assert_msg

    if isnothing(init_sugg_type_dist)
        init_sugg_type_dist = ones(length(sugg_types)) / length(sugg_types)
    end
    @assert length(init_sugg_type_dist) == length(sugg_types) "init_sugg_type_dist must have the same length as sugg_types"
    @assert isapprox(sum(init_sugg_type_dist), 1.0, atol=1e-6) "init_sugg_type_dist must sum to 1.0"
    
    if isnothing(initial_state_y_dist)
        initial_state_y_dist = get_init_y_dist(num_grid_pos, robot_init_pos, sugg_types, init_sugg_type_dist)
    else
        for yi in initial_state_y_dist.vals
            @assert yi.t_pos > 0 && yi.t_pos <= num_grid_pos "Invalid target position: $yi"
            @assert yi.t_pos != robot_init_pos "Target position is the same as the robot's initial position"
            @assert yi.sugg_type in sugg_types "Invalid suggestion type: $yi"
        end
        @assert isapprox(sum(initial_state_y_dist.probs), 1.0, atol=1e-6) "initial_state_y_dist must sum to 1.0"
    end
    
    @assert length(reward_locs) == length(reward_vals) "`reward_locs` and `reward_vals` must have the same length"
    @assert all(reward_locs .> 0) && all(reward_locs .<= num_grid_pos) "Invalid reward location: $(reward_locs)"
    
    return SAR_MOMDP(
        mg, dist_matrix, robot_init_pos, trans_prob, reward_locs, reward_vals, reward_find, 
        run_out_of_battery_penalty, false_found_penalty, max_batt, terminate_on_find, 
        allow_charging, charge_rate, adj_no_detection_prob, same_cell_detection_prob, 
        fp_same, fp_win_1, initial_state_y_dist, rescuee_move_probability, 
        rescuee_move_locations, Q_ask_array, ask_allowed, ask_cost, sugg_types, 
        sugg_trans_prob, init_sugg_type_dist, discount_factor
    )
end

function get_init_y_dist(num_grid_pos::Int, robot_init_pos::Int, 
    sugg_types::Vector{Float64}, init_sugg_type_dist::Vector{Float64}
)
    grid_probs = ones(num_grid_pos)
    if robot_init_pos != 0
        grid_probs[robot_init_pos] = 0.0
    end
    normalize!(grid_probs, 1)
    
    num_init_y_states = (sum(grid_probs .> 0.0)) * length(sugg_types)
    states_y_vec = Vector{SAR_YState}(undef, num_init_y_states)
    probs = zeros(num_init_y_states)
    
    ii = 0
    for (jj, t_pos) in enumerate(1:num_grid_pos)
        if t_pos == robot_init_pos
            continue
        end
        for (kk, type_i) in enumerate(sugg_types)
            ii += 1
            probs[ii] = grid_probs[jj] * init_sugg_type_dist[kk]
            states_y_vec[ii] = SAR_YState(t_pos, type_i)
        end
    end
    return SparseCat(states_y_vec, probs)
end
    
"""
    create_metagraph_from_map(map_str::String)

Returns a `MetaDiGraph` representing the map. 'x' for walls, 'o' for open space.

Properties of the graph:
- `:nrows`: number of rows in the map
- `:ncols`: number of columns in the map
- `:num_grid_pos`: number of open spaces in the map
- `:node_mapping`: dictionary mapping (i, j) position in the map to node number
- `:node_pos_mapping`: dictionary mapping node number to (i, j) position in the map

Properties of the edges:
- `:action`: action associated with the edge (e.g. :north, :south, :east, :west)

# Example mat_str for the original TagPOMDP (the one in the original paper)
xxxxxoooxx\n
xxxxxoooxx\n
xxxxxoooxx\n
oooooooooo\n
oooooooooo\n
"""
function create_metagraph_from_map(map_str::String)
    lines = split(map_str, '\n')
    if lines[end] == ""
        pop!(lines)
    end

    @assert all(length(line) == length(lines[1]) for line in lines) "Map is not rectangular"

    nrows, ncols = length(lines), length(lines[1])
    num_o = count(c -> c == 'o', map_str)

    g = SimpleDiGraph(num_o)

    node_mapping = Dict{Tuple{Int, Int}, Int}()
    node_pos_mapping = Dict{Int, Tuple{Int, Int}}()
    node_counter = 1

    # Map each open area to a unique node number in the graph
    for (i, line) in enumerate(lines)
        for (j, char) in enumerate(line)
            if char == 'o'
                node_mapping[(i, j)] = node_counter
                node_pos_mapping[node_counter] = (i, j)
                node_counter += 1
            end
        end
    end

    # Create MetaGraph
    mg = MetaDiGraph(g)

    set_prop!(mg, :nrows, nrows)
    set_prop!(mg, :ncols, ncols)
    set_prop!(mg, :num_grid_pos, num_o)
    set_prop!(mg, :node_mapping, node_mapping)
    set_prop!(mg, :node_pos_mapping, node_pos_mapping)

    # Add edges based on possible moves and set action properties
    for (i, line) in enumerate(lines)
        for (j, char) in enumerate(line)
            if char == 'o'
                current_node = node_mapping[(i, j)]
                # North
                if i > 1 && lines[i - 1][j] == 'o'
                    north_node = node_mapping[(i - 1, j)]
                    add_edge!(mg, current_node, north_node)
                    set_prop!(mg, current_node, north_node, :action, :north)
                end
                # South
                if i < nrows && lines[i + 1][j] == 'o'
                    south_node = node_mapping[(i + 1, j)]
                    add_edge!(mg, current_node, south_node)
                    set_prop!(mg, current_node, south_node, :action, :south)
                end
                # East
                if j < ncols && lines[i][j + 1] == 'o'
                    east_node = node_mapping[(i, j + 1)]
                    add_edge!(mg, current_node, east_node)
                    set_prop!(mg, current_node, east_node, :action, :east)
                end
                # West
                if j > 1 && lines[i][j - 1] == 'o'
                    west_node = node_mapping[(i, j - 1)]
                    add_edge!(mg, current_node, west_node)
                    set_prop!(mg, current_node, west_node, :action, :west)
                end
            end
        end
    end
    return mg
end

"""
    map_str_from_metagraph(pomdp::TagMOMDPAT)

Returns a string representing the map. 'x' for walls, 'o' for open space. Uses the
`node_mapping` property of the metagraph to determine which nodes are open spaces.
"""
function map_str_from_metagraph(problem::SAR_MOMDP)
    nrows = get_prop(problem.mg, :nrows)
    ncols = get_prop(problem.mg, :ncols)
    node_mapping = get_prop(problem.mg, :node_mapping)
    lines = Vector{String}(undef, nrows)
    for i in 1:nrows
        line = Vector{Char}(undef, ncols)
        for j in 1:ncols
            if (i, j) in keys(node_mapping)
                line[j] = 'o'
            else
                line[j] = 'x'
            end
        end
        lines[i] = String(line)
    end
    return join(lines, '\n')
end

POMDPs.discount(problem::SAR_MOMDP) = problem.discount_factor

MOMDPs.is_y_prime_dependent_on_x_prime(::SAR_MOMDP) = false
MOMDPs.is_x_prime_dependent_on_y(::SAR_MOMDP) = true
MOMDPs.is_initial_distribution_independent(::SAR_MOMDP) = true


function Base.show(io::IO, problem::SAR_MOMDP)
    println(io, "Search and Rescue MOMDP")
    for name in fieldnames(typeof(problem))
        if name == :mg
            print(io, "\t", name, ": ")
            print(io, typeof(getfield(problem, name)), ", $(nv(getfield(problem, name))) nodes, $(ne(getfield(problem, name))) edges\n")
        elseif name == :dist_matrix
            d_mat_size = size(getfield(problem, name))
            print(io, "\t", name, ": ")
            print(io, typeof(getfield(problem, name)), "$d_mat_size\n")
        elseif name == :Q_ask_array
            q_array_size = size(getfield(problem, name))
            print(io, "\t", name, ": ")
            print(io, typeof(getfield(problem, name)), "$q_array_size\n")
        elseif name == :initial_state_y_dist
            print(io, "\t", name, ": ")
            print(io, typeof(getfield(problem, name)), "\n")
        else
            print(io, "\t", name, ": ", getfield(problem, name), "\n")
        end
    end

    # Print the map as a string
    map_str = map_str_from_metagraph(problem)
    print(io, "\tmap:\n")
    lines = split(map_str, '\n')
    for line in lines
        print(io, "\t\t", line, "\n")
    end
end
