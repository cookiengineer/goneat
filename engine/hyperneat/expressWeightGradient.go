package hyperneat

// expressWeightGradient returns d(weight)/d(cppnOutput[0]). It is kept as a
// small compatibility helper for callers using a single-output threshold mode.
func expressWeightGradient(outputs []float64, options Options) float64 {

	gradients := expressWeightGradients(outputs, options)
	if len(gradients) <= 0 {

		return 0
	} else {
		return gradients[0]
	}

}
