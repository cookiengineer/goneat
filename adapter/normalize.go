package adapter

// normalize maps a value inside [minimum, maximum] to [-1, 1].
func normalize(value, minimum, maximum float64) float64 {

	if maximum > minimum {
		return 2*(value-minimum)/(maximum-minimum) - 1
	} else {
		return 0
	}

}
