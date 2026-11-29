
"""
    generate_population(pop_size, gene_factory)

Generate a population of entities by repeatedly calling [`generate_ent`] with
`gene_factory`.
"""
function generate_population(pop_size::Integer, gene_factory::GenomeFactory, fitness_f::Function)
    pop_size >= 0 || throw(ArgumentError("pop_size must be non-negative"))

    population = [generate_ent(gene_factory) for _ in 1:pop_size]
    foreach(ent -> compute_fitness!(ent, fitness_f), population)
    return population
end

# Parent selection

struct TournamentSelection
    tournament_size::Int
    function TournamentSelection(tournament_size::Int = 5)
        tournament_size > 0 ||
            throw(ArgumentError("tournament_size must be positive"))
        new(tournament_size)
    end
end

# select entity from population using tournament selection
# Select an individual from a `population` using the `fitness function`.
# Individuals are compared using the `compare_fitness` and the parameters of the selection
# are carried out in `selection`.
"""
    select_parent(
        selection::TournamentSelection, 
        population::AbstractVector{<:Ent}
)

Attention: Assumed is the the fitness is calculated in the population beforehand.
'generate_population' and 'new_population' must handle it!
"""
function select_parent(
    selection::TournamentSelection, 
    population::AbstractVector{<:Ent}
)
    isempty(population) &&
        throw(ArgumentError("population must not be empty"))

    best = nothing
    population_size = length(population)
    for _ in 1:selection.tournament_size
        candidate = population[rand(1:population_size)]
        if best === nothing ||
            candidate.fitness > best.fitness
            best = candidate
        end
    end
    return best
end
#=
function build_new_population(
    selection::TournamentSelection,
    current_population::AbstractVector{<:Ent},
    fitness::Function,
    compare_fitness::Function,
    crossover::GACrossover,
    mutation::GAMutation,
    gene_factory,
    elitism::Bool
)
    elitism_percent = elitism ? (100 / max(length(current_population), 1)) : 0.0
    return build_new_population(
        selection,
        current_population,
        fitness,
        compare_fitness,
        crossover,
        mutation,
        gene_factory,
        elitism_percent,
    )
end
=#

# Default comparison function for Ents based on fitness
compare_ents(fitness_f) = (a, b) -> begin
    compute_fitness!(a, fitness_f)
    compute_fitness!(b, fitness_f)
    a.fitness > b.fitness
end

"""
    evolve_population(
    current_population::AbstractVector{<:Ent},
    selection::TournamentSelection,
    fitness_f::Function,
    crossover::GACrossover,
    mutation::GAMutation,
    gene_factory;
    elitism_percent::Int = 0
)

   Attention: mutation and crossover must not modify the current population!
"""
function generate_new_population(
    current_population::AbstractVector{<:Ent},
    selection::TournamentSelection,
    fitness_f::Function,
    crossover::GACrossover,
    mutation::GAMutation,
    gene_factory;
    crossover_probability::Float64 = 0.7,
    elitism_percent::Int = 0
)
    isempty(current_population) &&
        throw(ArgumentError("current_population must not be empty"))

    0 <= elitism_percent <= 100 ||
        throw(ArgumentError("elitism_percent must be in [0, 100]"))

    # All fitness values assigned during population generation
    # so we can safely sort by fitness without recomputing it
    sort!(current_population; lt = (a, b) -> a.fitness > b.fitness)

    # Determine number of elites
    elite_count = ceil(Int,
        length(current_population) * elitism_percent / 100
    )

    # Allocate next generation
    new_population = similar(current_population)

    # Preserve elites
    for i in 1:elite_count
        new_population[i] = current_population[i]
    end

    # Generate offspring
    for i in (elite_count + 1):length(current_population)
        if rand() > crossover_probability
            child = current_population[i]
        else
            parent1 = select_parent(selection, current_population)
            parent2 = select_parent(selection, current_population)
            child = apply_crossover(crossover, parent1, parent2)
        end
        child = apply_mutation(mutation, child, gene_factory)

        new_population[i] = child
    end
    # Evaluate fitness 
    # fitness is calculated only once in the Ent history
    foreach(ent -> compute_fitness!(ent, fitness_f), new_population)
    # print for debbuging all fitnesses
    # println([ent.fitness for ent in new_population])

    return new_population
end

function best_individual(
    population::AbstractVector{<:Ent},
    fitness::Function,
    compare_fitness::Function
)
    isempty(population) &&
        throw(ArgumentError("population must not be empty"))

    best = population[1]
    for candidate in population[2:end]
        if compare_fitness(
            compute_fitness!(candidate, fitness),
            compute_fitness!(best, fitness),
        )
            best = candidate
        end
    end
    return best
end

function worst_individual(
    population::AbstractVector{<:Ent},
    fitness::Function,
    compare_fitness::Function
)
    isempty(population) &&
        throw(ArgumentError("population must not be empty"))

    worst = population[1]
    for candidate in population[2:end]
        if !compare_fitness(
            compute_fitness!(candidate, fitness),
            compute_fitness!(worst, fitness),
        )
            worst = candidate
        end
    end
    return worst
end

