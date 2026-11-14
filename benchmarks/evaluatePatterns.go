package benchmarks

import "github.com/cookiengineer/goneat/engine/neat"
import "math"

// evaluatePatterns runs a network over patterns and returns the mean squared
// error and the classification accuracy at a 0.5 threshold.
func evaluatePatterns(network *neat.Network, patterns []Sample) (float64, float64, error) {

	outputs := make([]float64, network.OutputCount())
	error_sum := 0.0
	correct := 0

	for _, sample := range patterns {

		activate_err := network.Activate(sample.Inputs, outputs)

		if activate_err == nil {

			for i := range outputs {

				difference := outputs[i] - sample.Targets[i]
				error_sum += difference * difference

				if (outputs[i] >= 0.5) == (sample.Targets[i] >= 0.5) {
					correct++
				}

			}

		} else {
			return math.Inf(1), 0, activate_err
		}

	}

	total := float64(len(patterns) * len(outputs))
	return error_sum / total, float64(correct) / total, nil

}
