package hyperneat

import "math"

// expressWeightGradients returns d(weight)/d(cppnOutput[i]) for the active link
// expression rule. The LEO gate (output 1) is a hard step and therefore has
// zero gradient; only output 0's weight gradient is propagated.
func expressWeightGradients(outputs []float64, options Options) []float64 {

	gradients := make([]float64, len(outputs))
	if len(outputs) == 0 {
		return gradients
	}

	if options.UseLEO && len(outputs) > 1 {

		if outputs[1] > 0 {
			gradients[0] = options.WeightRange
		}
		return gradients

	}
	if math.Abs(outputs[0]) < options.LinkThreshold {
		return gradients
	}
	denominator := 1 - options.LinkThreshold
	if denominator <= 0 {
		denominator = 1
	}
	gradients[0] = options.WeightRange / denominator
	return gradients

}

// expressWeightGradient returns d(weight)/d(cppnOutput[0]). It is kept as a
// small compatibility helper for callers using a single-output threshold mode.
func expressWeightGradient(outputs []float64, options Options) float64 {

	gradients := expressWeightGradients(outputs, options)
	if len(gradients) > 0 {
		return gradients[0]
	}
	return 0

}
