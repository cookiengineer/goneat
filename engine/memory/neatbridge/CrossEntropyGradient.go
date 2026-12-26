package neatbridge

import "math"

// CrossEntropyGradient writes softmax(logits)-onehot(target) into gradient.
func CrossEntropyGradient(logits []float64, target int, gradient []float64) {

	max_value := logits[0]
	for i := 1; i < len(logits); i++ {
		if logits[i] > max_value {
			max_value = logits[i]
		}
	}
	sum := 0.0
	for i, value := range logits {

		gradient[i] = math.Exp(value - max_value)
		sum += gradient[i]

	}
	for i := range gradient {
		gradient[i] /= sum
	}
	gradient[target] -= 1

}
