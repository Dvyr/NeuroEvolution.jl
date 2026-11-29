## Evolution of the population using genetic algorithm operations

using Statistics: mean, median


# Monitoring of evolution and termination 
struct GALog{E}
    generation::Int
    best_fitness::Float64
    worst_fitness::Float64
    average_fitness::Float64
    median_fitness::Float64
    best::E
end

function log_generation(generation, population, fitness)

    best_idx = argmax(fitness)

    return GALog(
        generation,
        maximum(fitness),
        minimum(fitness),
        mean(fitness),
        median(fitness),
        deepcopy(population[best_idx])
    )
end

function terminate(;
    frame::Int = 5,
    delta_fitness::Float64 = 1e-3,
    max_generations::Int = 100
)
    function f(logs)
        isempty(logs) && return false
        current_generation = logs[end].generation
        # Hard stopping limit
        current_generation >= max_generations && return true
        # Insufficient history
        length(logs) <= frame && return false
        previous_fitness = logs[end-frame].best_fitness
        current_fitness = logs[end].best_fitness
        # Improvement over the observation window
        improvement = current_fitness - previous_fitness
        return improvement <= delta_fitness
    end

    return f
end

# The entry point of the evolution process
function evolve(
    fitness_f::Function,
    gene_factory,
    gene_size::Int
    ;
    population_size::Int = 100,
    termination_criteria::Function = terminate(),
    compare_fitness::Function = >,
    selection = TournamentSelection(),
    crossover::GACrossover = RandomPointCrossover(),
    mutation::GAMutation = MutationOperation(0.1),
    elitism::Bool=true,
    verbose::Bool=true,
)
    
    logs = GALog[]
    population = generate_population(population_size, gene_factory, fitness_f)
    generation = 0
    while(isempty(logs) || !termination_criteria(logs))
        new_population = generate_new_population(
                    population,
                    selection,
                    fitness_f,
                    crossover,
                    mutation,
                    gene_factory;
                    crossover_probability = 0.6
                )
        best_ent = best_individual(new_population, fitness_f, compare_fitness)
        worst_ent = worst_individual(new_population, fitness_f, compare_fitness)
        fitness_table = compute_fitness!.(new_population, Ref(fitness_f))
        average_val = mean(fitness_table)
        median_val = median(fitness_table)
        log = GALog(
            generation, 
            best_ent.fitness, 
            worst_ent.fitness, 
            average_val, 
            median_val, 
            best_ent
        )
        push!(logs, log)
        terminate_now = termination_criteria(logs)
        if terminate_now
            break
        end
        
        population = new_population
        generation += 1
    end
    return logs
end