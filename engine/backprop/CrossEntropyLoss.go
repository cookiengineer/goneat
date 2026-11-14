package backprop

import "errors"
import "math"

// CrossEntropyLoss treats outputs as probabilities in (0, 1), typically from a
// sigmoid output activation.
type CrossEntropyLoss struct{}

// Compute implements Loss.
func (CrossEntropyLoss) Compute(outputs, targets []float64, gradient []float64) (float64, error) {

	if len(outputs) == len(targets) {

		if len(outputs) > 0 {

			const epsilon = 1e-12
			scale := 1 / float64(len(outputs))
			loss := 0.0
			for i := range outputs {

				output := math.Min(1-epsilon, math.Max(epsilon, outputs[i]))
				loss += -(targets[i]*math.Log(output) + (1-targets[i])*math.Log(1-output))
				if gradient != nil {
					gradient[i] = (output - targets[i]) / (output * (1 - output)) * scale
				}

			}
			return loss * scale, nil

		} else {
			return 0, errors.New("CrossEntropyLoss.Compute: empty output")
		}

	} else {
		return 0, errors.New("CrossEntropyLoss.Compute: outputs and targets differ in length")
	}

}
