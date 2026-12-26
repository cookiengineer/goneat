package main

func clamp(value float64) float64 {

	if value <= 1 {

		if value >= -1 {

			return value
		} else {
			return -1
		}
	} else {
		return 1
	}

}
