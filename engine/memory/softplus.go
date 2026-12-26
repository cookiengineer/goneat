package memory

import "math"

func softplus(x float64) float64 {

	if x <= 30 {

		return math.Log1p(math.Exp(x))
	} else {
		return x
	}

}
