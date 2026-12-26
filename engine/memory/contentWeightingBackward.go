package memory

import "math"

func contentWeightingBackward(memory []float64, slots, width int, key []float64,
	strength, magnitude_floor float64, weights, d_weights, d_memory, d_key []float64,
	d_strength *float64, d_scores []float64) {

	dot_weighted := 0.0
	for slot := 0; slot < slots; slot++ {
		dot_weighted += weights[slot] * d_weights[slot]
	}
	for slot := 0; slot < slots; slot++ {
		d_scores[slot] = weights[slot] * (d_weights[slot] - dot_weighted)
	}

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
		denominator := key_norm * row_norm

		base_clamped := 0.0
		clamp_deriv := 0.0
		damp := 1.0
		if denominator > normEpsilon {

			base := dot / denominator
			base_clamped = clamp(base, -1, 1)
			if base >= -1 && base <= 1 {
				clamp_deriv = 1
			}
			if magnitude_floor > 0 {
				damp = row_norm / (row_norm + magnitude_floor)
			}

			dscore := d_scores[slot]
			dstrength := dscore * (base_clamped * damp)
			if d_strength != nil {
				*d_strength += dstrength
			}

			dsim := dscore * strength
			dbase := dsim * damp * clamp_deriv
			df := 0.0
			if magnitude_floor > 0 {
				df = dsim * base_clamped
			}
			ddot := dbase / denominator
			dkey_norm := -dbase * base / key_norm
			drow_norm := -dbase * base / row_norm
			if magnitude_floor > 0 {

				denom := row_norm + magnitude_floor
				drow_norm += df * magnitude_floor / (denom * denom)

			}
			for i := 0; i < width; i++ {

				d_key[i] += ddot*row[i] + dkey_norm*key[i]/key_norm
				d_memory[slot*width+i] += ddot*key[i] + drow_norm*row[i]/row_norm

			}

		} else {

			dscore := d_scores[slot]
			if d_strength != nil {
				*d_strength += dscore * (base_clamped * damp)
			}

		}

	}

}
