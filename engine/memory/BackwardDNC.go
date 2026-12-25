package memory

func (u *Unit) stepBackwardDNC(cache *StepCache, dReadout []float64, dNext *State, dPrev *State, dSignals []float64) error {

	slots := u.options.MemoryLength
	width := u.options.MemoryWidth
	heads := u.options.ReadHeads
	layout := u.layout

	dNewMemory := make([]float64, len(cache.NewMemory))
	dNextUsage := make([]float64, slots)
	dNextWrite := make([]float64, slots)
	dNextRead := make([]float64, heads*slots)
	dPrecNext := make([]float64, slots)
	dLinkNext := make([]float64, slots*slots)
	if dNext != nil {
		copy(dNewMemory, dNext.Memory)
		copy(dNextUsage, dNext.Usage)
		copy(dNextWrite, dNext.WriteWeighting)
		copy(dNextRead, dNext.ReadWeighting)
		copy(dPrecNext, dNext.Precedence)
		copy(dLinkNext, dNext.LinkMatrix)
	}

	dScores := make([]float64, slots)
	dReadWeights := append([]float64(nil), dNextRead...)
	dMemoryAfterRead := append([]float64(nil), dNewMemory...)

	// Read path.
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

		modes := cache.DNCReadModes[head*3 : head*3+3]
		forward := cache.DNCReadForward[head*slots : (head+1)*slots]
		backward := cache.DNCReadBackward[head*slots : (head+1)*slots]
		content := cache.DNCReadContent[head*slots : (head+1)*slots]

		dMode := [3]float64{}
		for slot := 0; slot < slots; slot++ {
			dw := dReadWeights[head*slots+slot]
			dMode[0] += dw * backward[slot]
			dMode[1] += dw * content[slot]
			dMode[2] += dw * forward[slot]
		}
		sum_mode := modes[0]*dMode[0] + modes[1]*dMode[1] + modes[2]*dMode[2]
		for mode := 0; mode < 3; mode++ {
			dSignals[layout.ReadModes+head*3+mode] += modes[mode] * (dMode[mode] - sum_mode)
		}

		dContent := make([]float64, slots)
		for slot := 0; slot < slots; slot++ {
			dContent[slot] = dReadWeights[head*slots+slot] * modes[1]
		}
		key := cache.Signals[layout.ReadKeys+head*width : layout.ReadKeys+(head+1)*width]
		dKey := make([]float64, width)
		dStrength := 0.0
		contentWeightingBackward(cache.NewMemory, slots, width, key,
			cache.ReadStrengths[head], u.options.MagnitudeFloor,
			content, dContent, dMemoryAfterRead, dKey, &dStrength, dScores)
		for i := 0; i < width; i++ {
			dSignals[layout.ReadKeys+head*width+i] += dKey[i]
		}
		raw_strength := cache.Signals[layout.ReadStrengths+head]
		dSignals[layout.ReadStrengths+head] += dStrength * sigmoid(raw_strength)

		pre_read := cache.PrevState.ReadWeighting[head*slots : (head+1)*slots]
		for slot := 0; slot < slots; slot++ {
			dF := dReadWeights[head*slots+slot] * modes[2]
			dB := dReadWeights[head*slots+slot] * modes[0]
			for i := 0; i < slots; i++ {
				// forward[slot] = sum_i pre_read[i]*L_new[i,slot]
				dPrev.ReadWeighting[head*slots+i] += dF * cache.NewLinkMatrix[i*slots+slot]
				dLinkNext[i*slots+slot] += dF * pre_read[i]
				// backward[slot] = sum_i pre_read[i]*L_new[slot,i]
				dPrev.ReadWeighting[head*slots+i] += dB * cache.NewLinkMatrix[slot*slots+i]
				dLinkNext[slot*slots+i] += dB * pre_read[i]
			}
		}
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

	// Temporal link matrix and precedence backward.
	pre_link := cache.PrevState.LinkMatrix
	pre_prec := cache.PrevState.Precedence
	sum_write := 0.0
	for slot := 0; slot < slots; slot++ {
		sum_write += cache.WriteWeighting[slot]
	}
	dSumWrite := 0.0
	for slot := 0; slot < slots; slot++ {
		dp := dPrecNext[slot]
		dWriteWeighting[slot] += dp
		dSumWrite += dp * (-pre_prec[slot])
		dPrev.Precedence[slot] += dp * (1 - sum_write)
	}
	for slot := 0; slot < slots; slot++ {
		dWriteWeighting[slot] += dSumWrite
	}
	for row := 0; row < slots; row++ {
		for col := 0; col < slots; col++ {
			if row == col {
				continue
			}
			dl := dLinkNext[row*slots+col]
			if dl == 0 {
				continue
			}
			dPrev.LinkMatrix[row*slots+col] += dl * (1 - cache.WriteWeighting[row] - cache.WriteWeighting[col])
			dWriteWeighting[row] += dl * (-pre_link[row*slots+col] + pre_prec[col])
			dWriteWeighting[col] += dl * (-pre_link[row*slots+col])
			dPrev.Precedence[col] += dl * cache.WriteWeighting[row]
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

	// Write content backward.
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

	// Allocation backward.
	dUsageAlloc := make([]float64, slots)
	allocationBackward(cache.NextUsage, cache.AllocOrder, cache.AllocPrefix, dAlloc, dUsageAlloc)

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
	for i := 0; i < width; i++ {
		erase := cache.Erase[i]
		dSignals[layout.EraseVector+i] += dErase[i] * erase * (1 - erase)
	}

	return nil

}
