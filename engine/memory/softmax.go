package memory

import "math"

func softmax(values []float64, out []float64) {

	max_value := values[0]
	for i := 1; i < len(values); i++ {
		if values[i] > max_value {
			max_value = values[i]
		}
	}

	sum := 0.0
	for i := 0; i < len(values); i++ {

		out[i] = math.Exp(values[i] - max_value)
		sum += out[i]

	}
	if sum > 0 && math.IsNaN(sum) == false && math.IsInf(sum, 0) == false {

		for i := range out {
			out[i] /= sum
		}
	} else {

		uniform := 1 / float64(len(values))
		for i := range out {
			out[i] = uniform
		}
		return

	}

}
