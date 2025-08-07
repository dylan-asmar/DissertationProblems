POMDPs.actions(problem::SAR_MOMDP) = collect(1:num_actions(problem))

function POMDPs.actionindex(problem::SAR_MOMDP, a::Int)
    @assert a in 1:num_actions(problem) "Invalid action index $a"
    return a
end
function POMDPs.actionindex(problem::SAR_MOMDP, a::Symbol)
    if !problem.ask_allowed
        @assert a != :ask "Invalid action symbol $a. No asking allowed."
    end
    @assert a in keys(ACTIONS_DICT) "Invalid action symbol $a"
    return ACTIONS_DICT[a]
end

function list_actions(problem::SAR_MOMDP)
    println("Actions:")
    for (name, a) in ACTIONS_DICT
        if !problem.ask_allowed && name == :ask
            continue
        end
        println("  $a: $name")
    end
end

function num_actions(problem::SAR_MOMDP)
    if problem.ask_allowed
        return length(ACTIONS_DICT)
    end
    return length(ACTIONS_DICT) - 1
end
