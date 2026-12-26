package memory

import "math"

// contentWeighting computes softmax cosine-similarity attention over memory
// slots. Zero-norm keys or rows have similarity zero. A positive magnitude
// floor multiplies each row similarity by row_norm/(row_norm+floor), damping
// insufficiently written rows while leaving ordinary rows nearly unchanged.
func contentWeighting(memory []float64, slots, width int, key []float64, strength, magnitude_floor float64, out []float64, scores []float64) {

	key_norm_sq := 0.0
	for i := 0; i < width; i++ {
		key_norm_sq += key[i] * key[i]
	}
	key_norm := math.Sqrt(key_norm_sq)

	for slot := 0; slot < slots; slot++ {

		row := memory[slot*width : (slot+1)*width]
		dot := 0.0
		row_norm_sq := 0.0
		for i := 0; i < width; i++ {

			dot += key[i] * row[i]
			row_norm_sq += row[i] * row[i]

		}
		row_norm := math.Sqrt(row_norm_sq)

		similarity := 0.0
		denominator := key_norm * row_norm
		if denominator > normEpsilon {

			similarity = dot / denominator
			if similarity > 1 {
				similarity = 1
			} else if similarity < -1 {
				similarity = -1
			}
			if magnitude_floor > 0 {
				similarity *= row_norm / (row_norm + magnitude_floor)
			}

		}
		scores[slot] = similarity * strength

	}

	softmax(scores, out)

}
