package benchmarks

import "github.com/cookiengineer/goneat/engine/random"

// cartPoleInitialStates returns a deterministic set of perturbed start states.
func cartPoleInitialStates() [][4]float64 {

	generator := random.New(7)
	states := [][4]float64{{0, 0, 0, 0}}

	for i := 0; i < 3; i++ {

		states = append(states, [4]float64{
			generator.Float64()*1.0 - 0.5,
			generator.Float64()*0.6 - 0.3,
			generator.Float64()*0.12 - 0.06,
			generator.Float64()*0.6 - 0.3,
		})

	}

	return states

}
