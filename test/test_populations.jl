using Test
using Random
using NeuroEvolution

Random.seed!(42) # for reproducibility

@testset "Population tests" begin
    @testset "Generate population" begin
        factory = GenomeFactory(['A', 'B', 'C'], 5)
        population = generate_population(20, factory, x -> 1)

        @test length(population) == 20
        @test all(x -> all(y -> y in ['A', 'B', 'C'], x.genome), population)
    end

    @testset "Tournament selection" begin
        factory = GenomeFactory(['A', 'B', 'C'], 5)
        fitness_f = x -> count(y -> y == 'C', x)
        population = generate_population(20, factory, fitness_f)
        selection = TournamentSelection(3)
        parent = select_parent(selection, population)
        # println("Parent fitness: ", parent.fitness)
        @test String(copy(parent.genome)) == "ABCAB"
        @test parent.fitness == 1.0
    end

    @testset "codeunits Char representation" begin
        s = "ACDEFGHIKLMNPQRSTVWY"
        cu = collect(codeunits(s))
        @test all(x -> x isa UInt8, cu)
    end

    @testset "UInt8 used for genomes" begin
        factory = GenomeFactory(collect(codeunits("ACDEFGHIKLMNPQRSTVWY")), 10)
        selection = TournamentSelection(5)
        HYDROPHOBIC = Set(UInt8.(collect("AVILMFWY"))
        )
        function fitness_f(genome::Vector{UInt8})
            score = 0
            for aa in genome
                score += aa in HYDROPHOBIC
            end
            return score
        end
        population = generate_population(20, factory, fitness_f)
        parent = select_parent(selection, population) # This line is fine as is, since select_parent expects the fitness function as the third argument.
        # println("Parent genome: ", String(copy(parent.genome)))
        # println("Parent fitness: ", parent.fitness)
        # ATTENTION: String(parent.genome) consumes the UInt8 vector and converts it to a String
        @test String(copy(parent.genome)) == "MHYFEMEEWA"
        @test parent.fitness == 6.0
    end
    @testset "Mutate for UInt8 genomes" begin
        Random.seed!(42)
        alphabet = collect(codeunits("ACDEFGHIKLMNPQRSTVWY"))
        genome = collect(codeunits("ALAMAKATA"))
        mutation_rate = 0.5
        mutate_uint8!(genome, alphabet, mutation_rate)
        # println("Mutated genome: ", String(genome))
        @test String(genome) == "ALAMPKGTA"
    end

    @testset "Crossover for UInt8 genomes" begin
        Random.seed!(42)
        parent1 = collect(codeunits("ALAMAKATAR"))
        parent2 = collect(codeunits("ACDEFGHIKL"))
        child = crossover_uint8(parent1, parent2)
        # println("Child genome: ", String(child))
        @test String(copy(child)) == "ALAMAKHIKL"
        @test length(child) == length(parent1)
        @test all(x -> x in parent1 || x in parent2, child)
    end

    @testset "Population sorting" begin
        factory = GenomeFactory(['A', 'B', 'C'], 5)
        fitness_f = x -> count(y -> y == 'C', x)
        population = generate_population(10, factory, fitness_f)
        compare_fitness = >
        sorted_population = sort(
            population;
            lt = (a, b) -> compare_fitness(
                compute_fitness!(a, fitness_f),
                compute_fitness!(b, fitness_f),
            ),
        )
        # println("Sorted population: ", [ent.fitness for ent in sorted_population])
        @test length(sorted_population) == length(population)
        @test sorted_population[1].fitness == 3.0
    end

    @testset "Simple sorting in place test" begin
        factory = GenomeFactory(['A', 'B', 'C'], 5)
        fitness_f = x -> count(y -> y == 'C', x)
        population = generate_population(10, factory, fitness_f)
        sort!(population;
            lt = (a, b) -> compute_fitness!(a, fitness_f) > compute_fitness!(b, fitness_f))
        # println("Sorted population: ", [ent.fitness for ent in population])
        @test length(population) == length(population)
        @test population[1].fitness == 3.0
    end

    @testset "New population generation" begin
        factory = GenomeFactory(['A', 'B', 'C'], 10)
        selection = TournamentSelection(3)
        fitness_f = x -> count(y -> y == 'C', x)
        crossover = RandomPointCrossover()
        mutation = MutationOperation(0.1)
        current_population = generate_population(20, factory, fitness_f)
        # print for debbuging all fitnesses
        # println([ent.fitness for ent in current_population])
        new_pop = generate_new_population(
            current_population, 
            selection, 
            fitness_f, 
            crossover, 
            mutation, 
            factory;
            elitism_percent = 20,
            crossover_probability = 0.7
        )
        #= println([ent.fitness for ent in current_population])
        println([ent.fitness for ent in new_pop]) =#
        @test length(new_pop) == length(current_population)
        @test all(ent.fitness >= 0.0 || isnan(ent.fitness) for ent in new_pop)
        @test current_population[1].fitness == 7.0
        @test new_pop[1].fitness == 7.0
    end
end