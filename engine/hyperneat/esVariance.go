package hyperneat

func esVariance(values [4]float64) float64 {

	mean := (values[0] + values[1] + values[2] + values[3]) / 4
	total := 0.0
	for _, value := range values {

		difference := value - mean
		total += difference * difference

	}
	return total / 4

}
