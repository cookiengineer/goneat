package hyperneat

func esSpread(values [4]float64) float64 {

	minimum, maximum := values[0], values[0]
	for _, value := range values[1:] {

		if value < minimum {
			minimum = value
		}
		if value > maximum {
			maximum = value
		}

	}
	return maximum - minimum

}
