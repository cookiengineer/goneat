package memory

import "math"

func sigmoid(x float64) float64 {

	if x < 0 {

		z := math.Exp(x)
		return z / (1 + z)

	} else {

		z := math.Exp(-x)
		return 1 / (1 + z)

	}

}
