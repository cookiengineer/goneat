package benchmarks

import "github.com/cookiengineer/goneat/engine/random"

func generateCartPoleSamples(count int) []Sample {

	generator := random.New(42)
	samples := make([]Sample, 0, count)

	for i := 0; i < count; i++ {

		state := [4]float64{
			generator.Float64()*2 - 1,
			generator.Float64()*2 - 1,
			generator.Float64()*0.4 - 0.2,
			generator.Float64()*2 - 1,
		}

		samples = append(samples, Sample{
			Inputs:  []float64{state[0], state[1], state[2], state[3]},
			Targets: []float64{cartPoleHeuristic(state)},
		})

	}

	return samples

}
