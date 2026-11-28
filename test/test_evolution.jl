using Test
using Random
using Statistics
using NeuroEvolution

Random.seed!(1234)  # Set a seed for reproducibility

@testset "Evolution Tests" begin
    @testset "Evolution logging" begin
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
        fitness_values = [compute_fitness!(ent, fitness_f) for ent in population]
        log = log_generation(1, population, fitness_values) 
        # println("Generated log: ", log)
        @test log.generation == 1
        @test log.best_fitness == 7.0
        @test log.worst_fitness == 1.0
    end

    @testset "Termination criteria" begin
        logs = GALog[]
        for i in 1:9
            push!(logs, GALog(i, i*1.0, i*0.5, i*0.75, i*0.75, nothing))
        end
        term = terminate(frame=3, delta_fitness=0.1, max_generations=10)
        @test !term(logs)
        push!(logs, GALog(10, 10.0, 5.0, 7.5, 7.5, nothing))
        @test term(logs)
    end
end
