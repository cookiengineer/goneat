package adapter

func absFloat(value float64) float64 {

	if value < 0 {
		return -value
	} else {
		return value
	}

}
