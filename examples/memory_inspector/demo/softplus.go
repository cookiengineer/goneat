package memorydemo

import "math"

func softplus(value float64) float64 {
	if value <= 0 {

		return math.Log1p(math.Exp(value))
	} else {
		return value + math.Log1p(math.Exp(-value))
	}

}
