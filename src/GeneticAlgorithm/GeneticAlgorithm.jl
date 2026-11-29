module GeneticAlgorithm

using Random

include("entity.jl")
include("genetic_operations.jl")
include("population.jl")
include("evolution.jl")

export Ent,
    GenomeFactory,
    generate_genome,
    generate_population,
    generate_ent,
    compute_fitness!,
    best_worst_ent,
    generate_population,
    TournamentSelection,
    select_parent,
    mutate_uint8!,
    crossover_uint8,
    GALog,
    terminate,
    log_generation,
    OnePointCrossover,
    RandomPointCrossover,
    MutationOperation,
    generate_new_population,
    evolve

    #= ,
    build_new_population,
    GACrossover,
    GAMutation,
    
    apply_crossover,
    apply_mutation,
    mutate,
    mutate!
    evolve =#

end