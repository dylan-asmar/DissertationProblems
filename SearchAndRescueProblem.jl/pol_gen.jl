using POMDPs
using POMDPTools
using MOMDPs
using SearchAndRescueProblem
using SARSOP
using JLD2

map_str = """
ooooxooxx
oxxooooxo
oxooxxoxo
oxxoooooo
ooooxxoxo
"""

p = SAR_MOMDP(; 
    map_str = map_str,
    robot_init_pos=1,
    ask_allowed=false,
    sugg_types=[1.0],
    sugg_trans_prob=0.0,
    rescuee_move_probability=0.2,
    rescuee_move_locations=[5, 12, 25],
    # reward_locs=[5, 12, 25],
    # reward_vals=[10.0, 20.0, 5.0],
    adj_no_detection_prob=0.7,
    same_cell_detection_prob=0.6,
    max_batt=30
)

solver = SARSOPSolver(; 
    policy_interval=1200,
    pomdp_filename="policies/sar_pomdp_5_12_25.pomdpx", policy_filename="policies/pomdp_policy_5_12_25.policy", 
    verbose=true
)
policy = solve(solver, p);
JLD2.@save "policy_5_12_25.jld2" policy
# JLD2.@load "policy_1200.jld2" policy
