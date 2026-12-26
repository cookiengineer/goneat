package memory

func allocationBackward(usage []float64, order []int, prefix []float64, d_alloc []float64, d_usage []float64) {

	d_c := 0.0
	for position := len(order) - 1; position >= 0; position-- {

		slot := order[position]
		alloc_grad := d_alloc[slot]
		d_usage[slot] += prefix[position] * (d_c - alloc_grad)
		d_c = alloc_grad*(1-usage[slot]) + d_c*usage[slot]

	}

}
