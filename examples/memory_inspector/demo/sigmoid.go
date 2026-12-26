package memorydemo

import "math"

func sigmoid(value float64) float64 {
	if value < 0 {

		z := math.Exp(value)
		return z / (1 + z)

	} else {

		z := math.Exp(-value)
		return 1 / (1 + z)

	}

}
