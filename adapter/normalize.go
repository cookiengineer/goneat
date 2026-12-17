package adapter

// normalize maps a value inside [minimum, maximum] onto [-1, 1] and clamps
// values outside that interval.
func normalize(value, minimum, maximum float64) float64 {

	if maximum > minimum {
		return clampUnit(2*(value-minimum)/(maximum-minimum) - 1)
	} else {
		return 0
	}

}
