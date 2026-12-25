package memory

import "math"

const normEpsilon = 1e-12

func sigmoid(x float64) float64 {

	if x >= 0 {
		z := math.Exp(-x)
		return 1 / (1 + z)
	}
	z := math.Exp(x)
	return z / (1 + z)

}

func softplus(x float64) float64 {

	if x > 30 {
		return x
	}
	return math.Log1p(math.Exp(x))

}

func oneplus(x float64) float64 {
	return 1 + softplus(x)
}

func softmax(values []float64, out []float64) {

	max_value := values[0]
	for i := 1; i < len(values); i++ {
		if values[i] > max_value {
			max_value = values[i]
		}
	}

	sum := 0.0
	for i := 0; i < len(values); i++ {
		out[i] = math.Exp(values[i] - max_value)
		sum += out[i]
	}
	if sum <= 0 || math.IsNaN(sum) || math.IsInf(sum, 0) {
		uniform := 1 / float64(len(values))
		for i := range out {
			out[i] = uniform
		}
		return
	}
	for i := range out {
		out[i] /= sum
	}

}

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
