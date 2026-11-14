package adapter

// denormalize maps a value in [-1, 1] back into [minimum, maximum].
func denormalize(value, minimum, maximum float64) float64 {
	return minimum + (clampUnit(value)+1)/2*(maximum-minimum)
}
