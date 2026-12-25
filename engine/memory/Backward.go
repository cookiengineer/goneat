package memory

import "fmt"
import "math"

// StepCache stores the forward intermediates needed for StepBackward.
type StepCache struct {
	Signals         []float64
	PrevState       State
	WriteStrength   float64
	AllocGate       float64
	WriteGate       float64
	FreeGates       []float64
	Erase           []float64
	ReadStrengths   []float64
	UsageDerivative []float64
	NextUsage       []float64
	AllocWeighting  []float64
	AllocOrder      []int
	AllocPrefix     []float64
	WriteContent    []float64
	WriteWeighting  []float64
	NewMemory       []float64
	ReadWeighting   []float64

	Multi               bool
	WriteHeads          int
	WriteGates          []float64
	AllocGates          []float64
	MultiErase          []float64
	MultiWriteStrengths []float64
	MultiUsageWork      []float64

	Temporal        bool
	NewPrecedence   []float64
	NewLinkMatrix   []float64
	DNCReadForward  []float64
	DNCReadBackward []float64
	DNCReadContent  []float64
	DNCReadModes    []float64
}

func clamp(value, low, high float64) float64 {
	if value < low {
		return low
	}
	if value > high {
		return high
	}
	return value
}

// contentWeightingBackward differentiates softmax cosine attention. dWeights
// is the gradient wrt the returned weighting; it accumulates into dMemory,
// dKey and dStrength. dScores is a scratch slice of length slots.
func contentWeightingBackward(memory []float64, slots, width int, key []float64,
	strength, magnitude_floor float64, weights, dWeights, dMemory, dKey []float64,
	dStrength *float64, dScores []float64) {

	dot_weighted := 0.0
	for slot := 0; slot < slots; slot++ {
		dot_weighted += weights[slot] * dWeights[slot]
	}
	for slot := 0; slot < slots; slot++ {
		dScores[slot] = weights[slot] * (dWeights[slot] - dot_weighted)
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

			dscore := dScores[slot]
			dstrength := dscore * (base_clamped * damp)
			if dStrength != nil {
				*dStrength += dstrength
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
				dKey[i] += ddot*row[i] + dkey_norm*key[i]/key_norm
				dMemory[slot*width+i] += ddot*key[i] + drow_norm*row[i]/row_norm
			}
		} else {
			dscore := dScores[slot]
			if dStrength != nil {
				*dStrength += dscore * (base_clamped * damp)
			}
		}

	}

}

// StepBackward propagates gradients through the cached Step. dReadout is the
// gradient of the loss wrt the readout buffer. dNext holds gradients wrt the
// state after the step (nil means zero); dPrev is overwritten with gradients
// wrt the state before the step. dSignals is overwritten with gradients wrt
// the layout's raw control signals.
func (u *Unit) StepBackward(cache *StepCache, dReadout []float64, dNext *State, dPrev *State, dSignals []float64) error {

	if cache == nil || len(cache.NewMemory) == 0 {
		return fmt.Errorf("memory.Unit.StepBackward: nil or empty cache")
	}
	if len(dSignals) < u.layout.Count {
		return fmt.Errorf("memory.Unit.StepBackward: dSignals has %d values, want at least %d", len(dSignals), u.layout.Count)
	}
	if len(dReadout) < u.ReadoutSize() {
		return fmt.Errorf("memory.Unit.StepBackward: dReadout has %d values, want at least %d", len(dReadout), u.ReadoutSize())
	}
	if err := u.validateState(dPrev); err != nil {
		return err
	}
	if dNext != nil {
		if err := u.validateState(dNext); err != nil {
			return err
		}
	}

	slots := u.options.MemoryLength
	width := u.options.MemoryWidth
	heads := u.options.ReadHeads
	layout := u.layout

	for i := 0; i < layout.Count; i++ {
		dSignals[i] = 0
	}
	for i := range dPrev.Memory {
		dPrev.Memory[i] = 0
	}
	for i := range dPrev.Usage {
		dPrev.Usage[i] = 0
	}
	for i := range dPrev.WriteWeighting {
		dPrev.WriteWeighting[i] = 0
	}
	for i := range dPrev.ReadWeighting {
		dPrev.ReadWeighting[i] = 0
	}
	for i := range dPrev.Precedence {
		dPrev.Precedence[i] = 0
	}
	for i := range dPrev.LinkMatrix {
		dPrev.LinkMatrix[i] = 0
	}

	if cache.Temporal == true {
		return u.stepBackwardDNC(cache, dReadout, dNext, dPrev, dSignals)
	}

	if cache.Multi == true {
		return u.stepBackwardMulti(cache, dReadout, dNext, dPrev, dSignals)
	}

	dNewMemory := make([]float64, len(cache.NewMemory))
	dNextUsage := make([]float64, slots)
	dNextWrite := make([]float64, slots)
	dNextRead := make([]float64, heads*slots)
	if dNext != nil {
		copy(dNewMemory, dNext.Memory)
		copy(dNextUsage, dNext.Usage)
		copy(dNextWrite, dNext.WriteWeighting)
		copy(dNextRead, dNext.ReadWeighting)
	}

	dScores := make([]float64, slots)
	dReadWeights := append([]float64(nil), dNextRead...)
	dMemoryAfterRead := make([]float64, len(cache.NewMemory))
	copy(dMemoryAfterRead, dNewMemory)

	// Read path: readout = readWeights @ newMemory.
	for head := 0; head < heads; head++ {

		row_weights := cache.ReadWeighting[head*slots : (head+1)*slots]
		for slot := 0; slot < slots; slot++ {
			weight_grad := dReadWeights[head*slots+slot]
			memory_row := cache.NewMemory[slot*width : (slot+1)*width]
			for feature := 0; feature < width; feature++ {
				dout := dReadout[head*width+feature]
				weight_grad += dout * memory_row[feature]
				dMemoryAfterRead[slot*width+feature] += row_weights[slot] * dout
			}
			dReadWeights[head*slots+slot] = weight_grad
		}

		key := cache.Signals[layout.ReadKeys+head*width : layout.ReadKeys+(head+1)*width]
		dKey := make([]float64, width)
		dStrength := 0.0
		contentWeightingBackward(cache.NewMemory, slots, width, key,
			cache.ReadStrengths[head], u.options.MagnitudeFloor,
			row_weights, dReadWeights[head*slots:(head+1)*slots],
			dMemoryAfterRead, dKey, &dStrength, dScores)
		for i := 0; i < width; i++ {
			dSignals[layout.ReadKeys+head*width+i] += dKey[i]
		}
		raw_strength := cache.Signals[layout.ReadStrengths+head]
		dSignals[layout.ReadStrengths+head] += dStrength * sigmoid(raw_strength)

	}

	dNewMemory = dMemoryAfterRead

	// Memory update backward.
	dWriteWeighting := append([]float64(nil), dNextWrite...)
	dErase := make([]float64, width)
	dWriteVector := make([]float64, width)
	write_vector := cache.Signals[layout.WriteVector : layout.WriteVector+width]
	for slot := 0; slot < slots; slot++ {
		weight := cache.WriteWeighting[slot]
		for feature := 0; feature < width; feature++ {
			dnew := dNewMemory[slot*width+feature]
			old := cache.PrevState.Memory[slot*width+feature]
			dPrev.Memory[slot*width+feature] += dnew * (1 - weight*cache.Erase[feature])
			dWriteWeighting[slot] += dnew * (write_vector[feature] - old*cache.Erase[feature])
			dErase[feature] += -dnew * old * weight
			dWriteVector[feature] += dnew * weight
		}
	}

	// Write weighting backward.
	dAlloc := make([]float64, slots)
	dWriteContent := make([]float64, slots)
	dAllocGate := 0.0
	dWriteGate := 0.0
	for slot := 0; slot < slots; slot++ {
		dw := dWriteWeighting[slot]
		alloc := cache.AllocWeighting[slot]
		content := cache.WriteContent[slot]
		dAllocGate += dw * cache.WriteGate * (alloc - content)
		dWriteGate += dw * (cache.AllocGate*alloc + (1-cache.AllocGate)*content)
		dAlloc[slot] += dw * cache.WriteGate * cache.AllocGate
		dWriteContent[slot] += dw * cache.WriteGate * (1 - cache.AllocGate)
	}
	dSignals[layout.AllocGate] += dAllocGate * cache.AllocGate * (1 - cache.AllocGate)
	dSignals[layout.WriteGate] += dWriteGate * cache.WriteGate * (1 - cache.WriteGate)

	// Write content backward into previous memory and write key/strength.
	write_key := cache.Signals[layout.WriteKey : layout.WriteKey+width]
	dWriteKey := make([]float64, width)
	dWriteStrength := 0.0
	contentWeightingBackward(cache.PrevState.Memory, slots, width, write_key,
		cache.WriteStrength, u.options.MagnitudeFloor,
		cache.WriteContent, dWriteContent, dPrev.Memory, dWriteKey,
		&dWriteStrength, dScores)
	for i := 0; i < width; i++ {
		dSignals[layout.WriteKey+i] += dWriteKey[i]
		dSignals[layout.WriteVector+i] += dWriteVector[i]
	}
	raw_write_strength := cache.Signals[layout.WriteStrength]
	dSignals[layout.WriteStrength] += dWriteStrength * sigmoid(raw_write_strength)

	// Allocation backward through sorted cumulative product.
	dUsageAlloc := make([]float64, slots)
	dC := 0.0
	for position := slots - 1; position >= 0; position-- {
		slot := cache.AllocOrder[position]
		usage := cache.NextUsage[slot]
		prefix := cache.AllocPrefix[position]
		dAllocSlot := dAlloc[slot]
		dUsageAlloc[slot] += prefix * (dC - dAllocSlot)
		dC = dAllocSlot*(1-usage) + dC*usage
	}

	// Usage/retention backward.
	dFree := make([]float64, heads)
	pre_usage := cache.PrevState.Usage
	pre_write := cache.PrevState.WriteWeighting
	pre_read := cache.PrevState.ReadWeighting
	for slot := 0; slot < slots; slot++ {

		retention := 1.0
		for head := 0; head < heads; head++ {
			retention *= 1 - cache.FreeGates[head]*pre_read[head*slots+slot]
		}
		dusage := (dNextUsage[slot] + dUsageAlloc[slot]) * cache.UsageDerivative[slot]
		base := pre_usage[slot] + pre_write[slot] - pre_usage[slot]*pre_write[slot]

		dPrev.Usage[slot] += dusage * (1 - pre_write[slot]) * retention
		dPrev.WriteWeighting[slot] += dusage * (1 - pre_usage[slot]) * retention
		dretention := dusage * base

		for head := 0; head < heads; head++ {
			product_other := 1.0
			for other := 0; other < heads; other++ {
				if other != head {
					product_other *= 1 - cache.FreeGates[other]*pre_read[other*slots+slot]
				}
			}
			dFree[head] += dretention * (-pre_read[head*slots+slot] * product_other)
			dPrev.ReadWeighting[head*slots+slot] += dretention * (-cache.FreeGates[head] * product_other)
		}

	}
	for head := 0; head < heads; head++ {
		raw_free := cache.Signals[layout.FreeGates+head]
		dSignals[layout.FreeGates+head] += dFree[head] * sigmoid(raw_free) * (1 - sigmoid(raw_free))
	}

	// Erase transform backward.
	for i := 0; i < width; i++ {
		erase := cache.Erase[i]
		dSignals[layout.EraseVector+i] += dErase[i] * erase * (1 - erase)
	}

	return nil

}
