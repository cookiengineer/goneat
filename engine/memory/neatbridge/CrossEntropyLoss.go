package neatbridge

import "math"

// CrossEntropyLoss returns the negative log-likelihood of target.
func CrossEntropyLoss(logits []float64, target int) float64 {

	max_value := logits[0]
	for i := 1; i < len(logits); i++ {
		if logits[i] > max_value {
			max_value = logits[i]
		}
	}
	sum := 0.0
	for _, value := range logits {
		sum += math.Exp(value - max_value)
	}
	return -(logits[target] - max_value - math.Log(sum))

}
