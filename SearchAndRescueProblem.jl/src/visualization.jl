const Y_TEXT_OFFSET = 0.3

function POMDPTools.render(problem::SAR_MOMDP, step::NamedTuple; 
    pre_act_text::String="",
    plot_target::Bool=true,
    steps_to_home::Bool=true,
    text_below::Bool=true,
    kwargs...
)
    plt = nothing
    plotted_robot = false

    if !isnothing(get(step, :b, nothing))
        plt = plot_sar_momdp(problem, step.b; text_below=text_below, kwargs...)
        plotted_robot = true
    else
        plt = plot_sar_momdp(problem; text_below=text_below, kwargs...)
    end

    if !isnothing(get(step, :s, nothing))
        r_pos = step.s[1].r_pos
        if r_pos == 0
            r_pos = step.s[2].t_pos
        end

        offset = (0.0, 0.0)
        if r_pos == step.s[2].t_pos
            offset = (0.0, 0.1)
        end
        t_x, t_y = get_prop(problem.mg, :node_pos_mapping)[step.s[2].t_pos]
        r_x, r_y = get_prop(problem.mg, :node_pos_mapping)[r_pos]
        if plot_target
            plt = plot_robot!(plt, (t_y, -t_x) .+ offset; color=RGB(0.3, 0.6, 0.9))
        end
        if !plotted_robot
            plt = plot_robot!(plt, (r_y, -r_x))
        end
        
        # Display suggester type and number of asks remaining
        fonts = get_font_sizes(plt)
        num_cols = get_prop(problem.mg, :ncols)
        x_start = 0.4
        y_start = -0.75
        if !isnothing(get(step, :sugg_type, nothing))
            if typeof(step.sugg_type) <: Number
                type_text = "Sugg λ: $(step.sugg_type)"
            else
                type_text = step.sugg_type
            end
            plt = annotate!(plt, x_start, y_start, (text(type_text, "courier", fonts.small, :right, :vcenter, :black)))
        end
        
        if problem.ask_allowed
            plt = annotate!(plt, x_start, y_start - Y_TEXT_OFFSET, (text("# Asks Rem: ∞", "courier", fonts.small, :right, :vcenter, :black)))
        end
        
        # Plot Robot's Battery level
        x_left = -0.5
        y_top = 0.0 - get_prop(problem.mg, :nrows) + 0.25
        bar_width = 0.75
        bar_height = 1.5
        plt = plot!(plt, rect(0.0, bar_width, bar_height/2, bar_height/2, x_left, y_top); color=:lightgray, linecolor=:black, linewidth=1)
        pct_batt = step.s[1].batt_level / problem.max_batt
        
        
        fill_h = bar_height/2 * (pct_batt - 0.5) / 0.5
        plt = plot!(plt, rect(0.0, bar_width, fill_h, bar_height/2, x_left, y_top); color=:darkgreen, linecolor=:black, linewidth=1, alpha=0.8)
        
        plt = annotate!(plt, x_left + bar_width/2, y_top, (text("$(step.s[1].batt_level)/$(problem.max_batt)", "courier", fonts.tiny, :center, :vcenter, :black)))
        
        # Plot "Batt Level" text rotrated 90 degrees 
        plt = annotate!(plt, x_left - 0.2, y_top, (text("Batt Level", "courier", fonts.tiny, :center, :vcenter, :black, rotation=90.0)))
       
        if steps_to_home
            # Annotate the number of steps to return to home to the left of the Batt Level text
            return_steps = Int(problem.dist_matrix[r_pos, problem.robot_init_pos])
            plt = annotate!(plt, x_left - 0.8, y_top , (text("Steps\nto\nHome\n$(return_steps)", "courier", fonts.small, :center, :vcenter, :black)))
        end
        
    end

    if !isnothing(get(step, :a, nothing))
        # Get consistent font sizes
        fonts = get_font_sizes(plt)
        num_cols = get_prop(problem.mg, :ncols)
        num_rows = get_prop(problem.mg, :nrows)
        xc = 1.0
        yc = -(num_rows + 1.0)
        action_text = pre_act_text * "a = $(ACTION_NAMES[step.a])"
        if text_below
            plt = annotate!(plt, xc, yc, (text(action_text, fonts.large, :left, :vcenter, :black,)))
        end
    end

    return plt
end

function plot_sar_momdp(problem::SAR_MOMDP; kwargs...)
    b = zeros(length(states(problem)))
    return plot_sar_momdp(problem, b, ordered_states(problem); kwargs...)
end
function plot_sar_momdp(problem::SAR_MOMDP, b::Vector{Float64}; kwargs...)
    @assert length(b) == length(states(problem)) "Belief must be the same length as the state list"
    return plot_sar_momdp(problem, b, ordered_states(problem); kwargs...)
end
function plot_sar_momdp(problem::SAR_MOMDP, b::DiscreteBelief; kwargs...)
    return plot_sar_momdp(problem, b.b, b.state_list; kwargs...)
end
function plot_sar_momdp(problem::SAR_MOMDP, b::SparseCat; kwargs...)
    state_vec = ordered_states(problem)
    bvec = zeros(length(state_vec))
    for (si, prob_i) in zip(b.vals, b.probs)
        bvec[stateindex(problem, si)] = prob_i
    end
    return plot_sar_momdp(problem, bvec, state_vec; kwargs...)
end

function plot_sar_momdp(problem::SAR_MOMDP, b::Vector, state_list::Vector{SAR_MOMDPState};
    color_grad=cgrad(:Greens_9),
    prob_color_scale=1.0,
    plt_size=(1000, 500),
    viz_type_belief=false,
    text_below=true
)
    @assert length(b) == length(state_list) "Belief and state list must be the same length"
    num_cells = get_prop(problem.mg, :num_grid_pos)
    node_pos_mapping = get_prop(problem.mg, :node_pos_mapping)

    map_str = map_str_from_metagraph(problem)
    map_str_mat = Matrix{Char}(undef, get_prop(problem.mg, :nrows), get_prop(problem.mg, :ncols))
    for (i, line) in enumerate(split(map_str, '\n'))
        map_str_mat[i, :] .= collect(line)
    end

    # Get the belief of the robot and the target in each cell
    grid_t_b = zeros(num_cells)
    grid_r_b = zeros(num_cells + 1)
    for (ii, sᵢ) in enumerate(state_list)
        if sᵢ[1].r_pos == 0
            grid_r_b[num_cells + 1] += b[ii] # At same location
        else
            grid_r_b[sᵢ[1].r_pos] += b[ii]    
        end
        grid_t_b[sᵢ[2].t_pos] += b[ii]
    end

    plt = plot(; legend=false, ticks=false, showaxis=false, grid=false, aspectratio=:equal, size=plt_size)

    if text_below
        # Plot blank section at bottom for action text
        nc = get_prop(problem.mg, :ncols)
        nr = get_prop(problem.mg, :nrows)
        plt = plot!(plt, rect((nc+3.5)*0.5, 0.5, 0.5, 0.5, (nc+1)/2, -(nr+1.0)); linecolor=RGB(1.0, 1.0, 1.0), color=:white)
    end
    
    node_mapping = get_prop(problem.mg, :node_mapping)
    # Plot the grid
    for xi in 1:get_prop(problem.mg, :nrows)
        for yj in 1:get_prop(problem.mg, :ncols)
            if map_str_mat[xi, yj] == 'x'
                color = :black
                cell_i = 0
            else
                cell_i = node_mapping[(xi, yj)]
                color_scale = grid_t_b[cell_i] * prob_color_scale
                if color_scale < 0.05
                    color = :white
                else
                    color = get(color_grad, color_scale)
                end
            end
            plt = plot!(plt, rect(0.5, 0.5, yj, -xi); color=color)
            if cell_i in problem.rescuee_move_locations
                plt = plot_striped_cell!(plt, (yj, -xi))
            end
        end
    end
    # Get consistent font sizes
    fonts = get_font_sizes(plt)

    # Plot the robot (tranparancy based on belief) and annotate the target belief as well
    for cell_i in 1:num_cells
        xi, yi = node_pos_mapping[cell_i]
        prob_text = round(grid_t_b[cell_i]; digits=2)
        if prob_text < 0.01
            prob_text = ""
        end
        plt = annotate!(yi, -xi, (text(prob_text, :black, :center, fonts.normal)))
        if grid_r_b[cell_i] >= 1/num_cells - 1e-5
            plt = plot_robot!(plt, (yi, -xi); fillalpha=grid_r_b[cell_i])
        end
        if cell_i in problem.reward_locs
            rwd_val = problem.reward_vals[findfirst(isequal(cell_i), problem.reward_locs)]
            rwd_txt = "+$(Int(round(rwd_val, digits=0)))"
            plt = annotate!(yi, -xi + 0.40, (text(rwd_txt, "Arial Bold", fonts.small, :center, :vcenter, :darkgreen)))
        end
        if cell_i == problem.robot_init_pos
            plt = annotate!(yi, -xi + 0.40, (text("Home", "Arial Bold", fonts.tiny, :center, :vcenter, :black)))
        end
        # Plot the cell number in lower left corner
        plt = annotate!(yi - 0.47, -xi - 0.47, (text(cell_i, fonts.tiny, :left, :bottom, :grey)))
    end
    
    if viz_type_belief && problem.ask_allowed
        # First let's get the marginal belief of the suggester type
        b_sugg_type = zeros(length(problem.sugg_types))
        for (ii, sᵢ) in enumerate(state_list)
            type_i = findfirst(isequal(sᵢ[2].sugg_type), problem.sugg_types)
            b_sugg_type[type_i] += b[ii]
        end
        b_sugg_type = b_sugg_type ./ sum(b_sugg_type)
        
        
        # Position on the left side of the plot
        x_left = -1.5
        y_top = -0.7 - 2.5 * Y_TEXT_OFFSET
        bar_width = 1.0
        bar_height = 0.25
        
        # Title for the belief section  
        fonts = get_font_sizes(plt)
        plt = annotate!(plt, x_left, y_top, (text("b(λ)", fonts.small, :left, :vcenter, :black)))
        for (i, (type_val, belief_val)) in enumerate(zip(problem.sugg_types, b_sugg_type))
            y_bar = y_top - (i * (Y_TEXT_OFFSET + 0.05)) - 0.1
            
            # Background bar (white/light gray)
            plt = plot!(plt, rect(0.0, bar_width, bar_height/2, bar_height/2, x_left + 0.75, y_bar); 
                        color=:lightgray, linecolor=:black, linewidth=1)
            
            # Filled portion based on belief
            if belief_val > 0.01
                fill_width = bar_width * belief_val
                plt = plot!(plt, rect(0.0, fill_width, bar_height/2, bar_height/2, x_left + 0.75, y_bar); 
                            color=:darkgreen, linecolor=:black, linewidth=1, alpha=0.8)
                
                # Percentage text overlayed on the bar
                percentage_text = "$(round(belief_val, digits=3))"
                plt = annotate!(plt, x_left + bar_width/2 + 0.75, y_bar, 
                                (text(percentage_text, fonts.tiny, :center, :vcenter, :black)))
            end
            
            # Type label to the right of the bar
            plt = annotate!(plt, x_left, y_bar, 
                            (text("λ=$(type_val)", fonts.tiny, :left, :vcenter, :black)))
        end
        
        # Below the bars, add \mathbb{E}[λ]
        num_bars = length(problem.sugg_types)
        y_exp_lambda = y_top - ((num_bars + 1) * (Y_TEXT_OFFSET + 0.05)) - 0.1
        plt = annotate!(plt, x_left, y_exp_lambda, (text("E[λ] = $(round(sum(problem.sugg_types .* b_sugg_type), digits=2))", fonts.tiny, :left, :vcenter, :black)))
    end
    
    return plt
end

function plot_striped_cell!(plt::Plots.Plot, (x, y); linecolor=:cyan, linewidth=2.5)
    # Cell boundaries (assuming 1x1 cell centered at (x, y))
    left = x - 0.48
    right = x + 0.48
    bottom = y - 0.48
    top = y + 0.48
    
    # Create 45-degree diagonal stripes
    stripe_spacing = 0.2  # Distance between stripes
    
    # Find the range of c values that will intersect the cell
    c_min = bottom - right   # Line through bottom-right corner
    c_max = top - left       # Line through top-left corner
    
    # Generate stripe lines at regular intervals
    c_values = c_min:stripe_spacing:c_max
    
    for c in c_values
        # For line y = x + c, find intersection points with cell boundaries
        intersections = []
        
        # Check intersection with left edge (x = left)
        y_left = left + c
        if bottom <= y_left <= top
            push!(intersections, (left, y_left))
        end
        
        # Check intersection with right edge (x = right)  
        y_right = right + c
        if bottom <= y_right <= top
            push!(intersections, (right, y_right))
        end
        
        # Check intersection with bottom edge (y = bottom)
        x_bottom = bottom - c
        if left <= x_bottom <= right
            push!(intersections, (x_bottom, bottom))
        end
        
        # Check intersection with top edge (y = top)
        x_top = top - c
        if left <= x_top <= right
            push!(intersections, (x_top, top))
        end
        
        # Draw line segment between the two intersection points
        if length(intersections) >= 2
            x_coords = [intersections[1][1], intersections[2][1]]
            y_coords = [intersections[1][2], intersections[2][2]]
            plot!(plt, x_coords, y_coords; color=linecolor, linewidth=linewidth)
        end
    end
    
    return plt
end

function plot_robot!(plt::Plots.Plot, (x, y); fillalpha=1.0, color=RGB(1.0, 0.627, 0.0))
    body_size = 0.3
    la = 0.1
    lb = body_size
    leg_offset = 0.3
    plot!(plt, ellip(x + leg_offset, y, la, lb); color=color, fillalpha=fillalpha)
    plot!(plt, ellip(x - leg_offset, y, la, lb); color=color, fillalpha=fillalpha)
    plot!(plt, circ(x, y, body_size); color=color, fillalpha=fillalpha)
    return plt
end

function rect(w, h, x, y)
    return rect(w, w, h, h, x, y)
end

function rect(wl, wr, ht, hb, x, y)
    return Shape(x .+ [wr, -wl, -wl, wr, wr], y .+ [ht, ht, -hb, -hb, ht])
end

function circ(x, y, r; kwargs...)
    return ellip(x, y, r, r; kwargs...)
end

function ellip(x, y, a, b; num_pts=25)
    angles = [range(0; stop=2π, length=num_pts); 0]
    xs = a .* sin.(angles) .+ x
    ys = b .* cos.(angles) .+ y
    return Shape(xs, ys)
end

function px_per_tick(plt)
    (x_size, y_size) = plt[:size]
    xlim = xlims(plt)
    ylim = ylims(plt)
    xlim_s = xlim[2] - xlim[1]
    ylim_s = ylim[2] - ylim[1]
    if xlim_s >= ylim_s
        px_p_tick = x_size / xlim_s
    else
        px_p_tick = y_size / ylim_s
    end
    return px_p_tick
end

# Consistent font scaling functions
function get_font_sizes(plt)
    px_p_tick = px_per_tick(plt)
    base_size = max(10, Int(floor(px_p_tick / 4 / 1.3333333)))  # Minimum font size of 8
    return (
        large = base_size + 4,      # For action text
        normal = base_size,         # For main annotations  
        small = base_size - 5,      # For belief values, battery text
        tiny = base_size - 8        # For reward values, small labels
    )
end
