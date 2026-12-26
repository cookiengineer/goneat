package memory

// allocationOrderPrefix returns the stable least-used-first order and the
// exclusive cumulative usage products used by allocation.
func allocationOrderPrefix(usage []float64, slots int) ([]int, []float64) {

	order := make([]int, slots)
	for slot := 0; slot < slots; slot++ {
		order[slot] = slot
	}
	for i := 1; i < slots; i++ {

		value := order[i]
		j := i - 1
		for j >= 0 && usage[order[j]] > usage[value] {

			order[j+1] = order[j]
			j--

		}
		order[j+1] = value

	}
	prefix := make([]float64, slots)
	cumulative := 1.0
	for i, slot := range order {

		prefix[i] = cumulative
		cumulative *= usage[slot]

	}
	return order, prefix

}
