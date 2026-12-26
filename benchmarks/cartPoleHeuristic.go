package benchmarks

// cartPoleHeuristic is the balancing rule the gradient phase imitates.
func cartPoleHeuristic(state [4]float64) float64 {

	if state[2]+0.5*state[3] <= 0 {

		return 0
	} else {
		return 1
	}

}
