package hyperneat

import "math"

// expressWeightGradient returns d(weight)/d(cppnOutput[0]) for the link
// expression rule. It is used when differentiating a substrate with respect to
// the CPPN that generated it.
func expressWeightGradient(outputs []float64, options Options) float64 {

	if len(outputs) > 0 {

		if options.UseLEO && len(outputs) > 1 {

			if outputs[1] <= 0 {
				return 0
			} else {
				return options.WeightRange
			}

		}
		if math.Abs(outputs[0]) < options.LinkThreshold {
			return 0
		}
		denominator := 1 - options.LinkThreshold
		if denominator <= 0 {
			denominator = 1
		}
		return options.WeightRange / denominator

	} else {
		return 0
	}

}
