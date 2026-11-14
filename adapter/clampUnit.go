package adapter

// clamp normalizes to the [-1, 1] range.
func clampUnit(value float64) float64 {

	if value >= -1 && value <= 1 {
		return value
	} else if value < -1 {
		return -1
	} else if value > 1 {
		return 1
	} else {
		// NOTE: NaN compares false against every bound and passes through.
		return value
	}

}
