package memorybabi

import "math"

func softmax(values []float64) []float64 {

	result := make([]float64, len(values))
	if len(values) != 0 {

		maximum := values[0]
		for _, value := range values[1:] {
			if value > maximum {
				maximum = value
			}
		}
		total := 0.0
		for i, value := range values {

			result[i] = math.Exp(value - maximum)
			total += result[i]

		}
		if total > 0 && math.IsNaN(total) != true && math.IsInf(total, 0) != true {

			for i := range result {
				result[i] /= total
			}
			return result

		} else {
			return result
		}

	} else {
		return result
	}

}
