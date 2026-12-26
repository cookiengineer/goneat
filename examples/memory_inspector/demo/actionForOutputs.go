package memorydemo

func actionForOutputs(outputs []float64) int {

	best := 0
	for i := 1; i < actionCount; i++ {
		if outputs[i] > outputs[best] {
			best = i
		}
	}
	return best

}
