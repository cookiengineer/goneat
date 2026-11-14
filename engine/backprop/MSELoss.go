package backprop

import "errors"

// MSELoss is the mean squared error.
type MSELoss struct{}

// Compute implements Loss.
func (MSELoss) Compute(outputs, targets []float64, gradient []float64) (float64, error) {

	if len(outputs) == len(targets) {

		if len(outputs) > 0 {

			scale := 1 / float64(len(outputs))
			loss := 0.0
			for i := range outputs {

				difference := outputs[i] - targets[i]
				loss += difference * difference
				if gradient != nil {
					gradient[i] = 2 * difference * scale
				}

			}
			return loss * scale, nil

		} else {
			return 0, errors.New("MSELoss.Compute: empty output")
		}

	} else {
		return 0, errors.New("MSELoss.Compute: outputs and targets differ in length")
	}

}
