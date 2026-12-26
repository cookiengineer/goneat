package main

import "github.com/cookiengineer/goneat/engine/neat"
import "testing"

// BenchmarkPopulationSolvesXOR measures the evolutionary (topology) side of
// training: how much wall-clock time and how many generations the NEAT
// population needs to solve XOR. It complements the backprop benchmarks in
// engine/backprop.
func BenchmarkPopulationSolvesXOR(b *testing.B) {

	options := neat.DefaultOptions(2, 1)
	options.Seed = 1
	options.PopulationSize = 150
	options.AddLinkRate = 0.1
	options.AddNodeRate = 0.05
	options.SurvivalRate = 0.2
	options.Elitism = 1

	const max_generations = 400

	total_generations := 0
	solved := 0

	b.ReportAllocs()
	b.ResetTimer()

	for i := 0; i < b.N; i++ {

		population, err := neat.NewPopulation(options)

		if err == nil {

			generation := 0

			for ; generation < max_generations; generation++ {

				_, epoch_err := population.Epoch(neat.EvaluatorFunc(XORFitness), nil)

				if epoch_err == nil {

					if XORSolved(population.BestGenome()) == true {

						solved++
						break

					}

				} else {
					b.Fatalf("Epoch: %v", epoch_err)
				}

			}

			total_generations += generation

		} else {
			b.Fatalf("NewPopulation: %v", err)
		}

	}

	b.StopTimer()

	b.ReportMetric(float64(total_generations)/float64(b.N), "generations/op")
	b.ReportMetric(float64(solved)/float64(b.N), "solve_rate")

}
