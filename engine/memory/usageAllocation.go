package memory

// usageAllocation updates usage from the previous write/read weightings and
// returns the allocation weighting. The calling scratch slices must have
// length slots.
func usageAllocation(usage []float64, pre_write []float64,
	read_weighting []float64, free_gates []float64, heads, slots int,
	next_usage []float64, allocation []float64, indices []int, derivative []float64) {

	for slot := 0; slot < slots; slot++ {

		retention := 1.0
		for head := 0; head < heads; head++ {

			free := sigmoid(free_gates[head])
			retention *= 1 - free*read_weighting[head*slots+slot]

		}

		value := (usage[slot] + pre_write[slot] - usage[slot]*pre_write[slot]) * retention
		if derivative != nil {
			if value < 0 || value > 1 {
				derivative[slot] = 0
			} else {
				derivative[slot] = 1
			}
		}
		if value < 0 {
			value = 0
		} else if value > 1 {
			value = 1
		}
		next_usage[slot] = value
		indices[slot] = slot

	}

	// Stable insertion sort by ascending usage: least-used slots first.
	for i := 1; i < slots; i++ {

		value := indices[i]
		j := i - 1
		for j >= 0 && next_usage[indices[j]] > next_usage[value] {

			indices[j+1] = indices[j]
			j--

		}
		indices[j+1] = value

	}

	cumulative := 1.0
	for _, slot := range indices {

		allocation[slot] = (1 - next_usage[slot]) * cumulative
		cumulative *= next_usage[slot]

	}

}
