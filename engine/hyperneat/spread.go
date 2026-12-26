package hyperneat

// spread maps index in [0, count) evenly onto [-1, 1].
func spread(index, count int) float64 {

	if count > 1 {

		return -1 + 2*float64(index)/float64(count-1)
	} else {
		return 0
	}

}
