package memory

// usageAllocationMulti implements ADNC's multi-write allocation: usage is
// combined across write heads and each write head reserves a slot sequentially
// using its write gate.
func usageAllocationMulti(usage []float64, pre_write []float64,
	read_weighting []float64, free_gates []float64, write_gates []float64,
	write_heads, heads, slots int, next_usage []float64, allocation []float64,
	indices []int, usage_work []float64, usage_work_history []float64,
	pre_write_combined []float64, derivative []float64) {

	for slot := 0; slot < slots; slot++ {

		product := 1.0
		for h := 0; h < write_heads; h++ {
			product *= 1 - pre_write[h*slots+slot]
		}
		combined := 1 - product
		pre_write_combined[slot] = combined

		retention := 1.0
		for head := 0; head < heads; head++ {
			retention *= 1 - free_gates[head]*read_weighting[head*slots+slot]
		}
		value := (usage[slot] + combined - usage[slot]*combined) * retention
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
		usage_work[slot] = value

	}

	for h := 0; h < write_heads; h++ {

		if usage_work_history != nil {
			copy(usage_work_history[h*slots:(h+1)*slots], usage_work)
		}
		for slot := 0; slot < slots; slot++ {
			indices[slot] = slot
		}
		for i := 1; i < slots; i++ {

			value := indices[i]
			j := i - 1
			for j >= 0 && usage_work[indices[j]] > usage_work[value] {

				indices[j+1] = indices[j]
				j--

			}
			indices[j+1] = value

		}

		cumulative := 1.0
		for _, slot := range indices {

			allocation[h*slots+slot] = (1 - usage_work[slot]) * cumulative
			cumulative *= usage_work[slot]

		}
		for slot := 0; slot < slots; slot++ {

			weight := allocation[h*slots+slot]
			next := usage_work[slot] + (1-usage_work[slot])*write_gates[h]*weight
			if next > 1 {
				next = 1
			} else if next < 0 {
				next = 0
			}
			usage_work[slot] = next

		}

	}

}
