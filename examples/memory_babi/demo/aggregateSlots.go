package memorybabi

func aggregateSlots(steps []stepView, is_read bool, limit int) []int {

	totals := make([]float64, memorySlots)
	for _, step := range steps {

		weights := step.StateAfter.WriteWeighting
		if is_read == true {
			weights = step.StateAfter.ReadWeighting
		}
		for slot := 0; slot < memorySlots && slot < len(weights); slot++ {
			if weights[slot] > totals[slot] {
				totals[slot] = weights[slot]
			}
		}

	}
	return topSlots(totals, limit)

}
