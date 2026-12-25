package memory

// allocationOrderPrefix returns the stable least-used-first order and the
// exclusive cumulative usage products used by allocation.
func allocationOrderPrefix(usage []float64, slots int) ([]int, []float64) {

	order := make([]int, slots)
	for slot := 0; slot < slots; slot++ {
		order[slot] = slot
	}
	for i := 1; i < slots; i++ {
		value := order[i]
		j := i - 1
		for j >= 0 && usage[order[j]] > usage[value] {
			order[j+1] = order[j]
			j--
		}
		order[j+1] = value
	}
	prefix := make([]float64, slots)
	cumulative := 1.0
	for i, slot := range order {
		prefix[i] = cumulative
		cumulative *= usage[slot]
	}
	return order, prefix

}

func allocationBackward(usage []float64, order []int, prefix []float64, dAlloc []float64, dUsage []float64) {

	dC := 0.0
	for position := len(order) - 1; position >= 0; position-- {
		slot := order[position]
		alloc_grad := dAlloc[slot]
		dUsage[slot] += prefix[position] * (dC - alloc_grad)
		dC = alloc_grad*(1-usage[slot]) + dC*usage[slot]
	}

}

func (u *Unit) stepBackwardMulti(cache *StepCache, dReadout []float64, dNext *State, dPrev *State, dSignals []float64) error {

	slots := u.options.MemoryLength
	width := u.options.MemoryWidth
	heads := u.options.ReadHeads
	write_heads := cache.WriteHeads
	layout := u.layout

	dNewMemory := make([]float64, len(cache.NewMemory))
	dNextUsage := make([]float64, slots)
	dNextWrite := make([]float64, write_heads*slots)
	dNextRead := make([]float64, heads*slots)
	if dNext != nil {
		copy(dNewMemory, dNext.Memory)
		copy(dNextUsage, dNext.Usage)
		copy(dNextWrite, dNext.WriteWeighting)
		copy(dNextRead, dNext.ReadWeighting)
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

	// Multi-write memory update backward.
	dWriteWeighting := append([]float64(nil), dNextWrite...)
	dErase := make([]float64, write_heads*width)
	dWriteVector := make([]float64, write_heads*width)
	for slot := 0; slot < slots; slot++ {
		for feature := 0; feature < width; feature++ {
			old := cache.PrevState.Memory[slot*width+feature]
			dnew := dNewMemory[slot*width+feature]
			erase_prod := 1.0
			for h := 0; h < write_heads; h++ {
				weight := cache.WriteWeighting[h*slots+slot]
				erase := cache.MultiErase[h*width+feature]
				erase_prod *= 1 - weight*erase
			}
			dPrev.Memory[slot*width+feature] += dnew * erase_prod
			for h := 0; h < write_heads; h++ {
				weight := cache.WriteWeighting[h*slots+slot]
				erase := cache.MultiErase[h*width+feature]
				product_other := 1.0
				for g := 0; g < write_heads; g++ {
					if g != h {
						product_other *= 1 - cache.WriteWeighting[g*slots+slot]*cache.MultiErase[g*width+feature]
					}
				}
				write_vec := cache.Signals[layout.WriteVector+h*width+feature]
				dWriteWeighting[h*slots+slot] += dnew * (write_vec - old*erase*product_other)
				dErase[h*width+feature] += dnew * (-old * weight * product_other)
				dWriteVector[h*width+feature] += dnew * weight
			}
		}
	}

	// Write weighting per head backward.
	dAlloc := make([]float64, write_heads*slots)
	dWriteContent := make([]float64, write_heads*slots)
	dWriteGate := make([]float64, write_heads)
	dAllocGate := make([]float64, write_heads)
	for h := 0; h < write_heads; h++ {
		for slot := 0; slot < slots; slot++ {
			dw := dWriteWeighting[h*slots+slot]
			alloc := cache.AllocWeighting[h*slots+slot]
			content := cache.WriteContent[h*slots+slot]
			write_gate := cache.WriteGates[h]
			alloc_gate := cache.AllocGates[h]
			dWriteGate[h] += dw * (alloc_gate*alloc + (1-alloc_gate)*content)
			dAllocGate[h] += dw * write_gate * (alloc - content)
			dAlloc[h*slots+slot] += dw * write_gate * alloc_gate
			dWriteContent[h*slots+slot] += dw * write_gate * (1 - alloc_gate)
		}
	}

	// Write content backward per head.
	for h := 0; h < write_heads; h++ {
		write_key := cache.Signals[layout.WriteKey+h*width : layout.WriteKey+(h+1)*width]
		dWriteKey := make([]float64, width)
		dWriteStrength := 0.0
		contentWeightingBackward(cache.PrevState.Memory, slots, width, write_key,
			cache.MultiWriteStrengths[h], u.options.MagnitudeFloor,
			cache.WriteContent[h*slots:(h+1)*slots],
			dWriteContent[h*slots:(h+1)*slots],
			dPrev.Memory, dWriteKey, &dWriteStrength, dScores)
		for i := 0; i < width; i++ {
			dSignals[layout.WriteKey+h*width+i] += dWriteKey[i]
		}
		raw_strength := cache.Signals[layout.WriteStrength+h]
		dSignals[layout.WriteStrength+h] += dWriteStrength * sigmoid(raw_strength)
		for i := 0; i < width; i++ {
			dSignals[layout.WriteVector+h*width+i] += dWriteVector[h*width+i]
		}
	}

	// Allocation loop backward across write heads.
	dUsageWorkNext := make([]float64, slots)
	for h := write_heads - 1; h >= 0; h-- {
		usage_before := cache.MultiUsageWork[h*slots : (h+1)*slots]
		order, prefix := allocationOrderPrefix(usage_before, slots)
		dAllocTotal := make([]float64, slots)
		for slot := 0; slot < slots; slot++ {
			alloc_grad := dAlloc[h*slots+slot] + dUsageWorkNext[slot]*(1-usage_before[slot])*cache.WriteGates[h]
			dAllocTotal[slot] = alloc_grad
			dWriteGate[h] += dUsageWorkNext[slot] * (1 - usage_before[slot]) * cache.AllocWeighting[h*slots+slot]
		}
		dUsageFromAlloc := make([]float64, slots)
		allocationBackward(usage_before, order, prefix, dAllocTotal, dUsageFromAlloc)
		dUsageWorkPrev := make([]float64, slots)
		for slot := 0; slot < slots; slot++ {
			update_deriv := 1 - cache.WriteGates[h]*cache.AllocWeighting[h*slots+slot]
			dUsageWorkPrev[slot] = dUsageWorkNext[slot]*update_deriv + dUsageFromAlloc[slot]
		}
		dUsageWorkNext = dUsageWorkPrev
	}

	// Usage base formula and retention backward.
	dFree := make([]float64, heads)
	pre_usage := cache.PrevState.Usage
	pre_write := cache.PrevState.WriteWeighting
	pre_read := cache.PrevState.ReadWeighting
	for slot := 0; slot < slots; slot++ {
		product := 1.0
		for h := 0; h < write_heads; h++ {
			product *= 1 - pre_write[h*slots+slot]
		}
		combined := 1 - product
		retention := 1.0
		for r := 0; r < heads; r++ {
			retention *= 1 - cache.FreeGates[r]*pre_read[r*slots+slot]
		}
		dusage := (dNextUsage[slot] + dUsageWorkNext[slot]) * cache.UsageDerivative[slot]
		dPrev.Usage[slot] += dusage * (1 - combined) * retention
		dcombined := dusage * (1 - pre_usage[slot]) * retention
		dretention := dusage * (pre_usage[slot] + combined - pre_usage[slot]*combined)
		for h := 0; h < write_heads; h++ {
			product_other := 1.0
			for g := 0; g < write_heads; g++ {
				if g != h {
					product_other *= 1 - pre_write[g*slots+slot]
				}
			}
			dPrev.WriteWeighting[h*slots+slot] += dcombined * product_other
		}
		for r := 0; r < heads; r++ {
			product_other := 1.0
			for other := 0; other < heads; other++ {
				if other != r {
					product_other *= 1 - cache.FreeGates[other]*pre_read[other*slots+slot]
				}
			}
			dFree[r] += dretention * (-pre_read[r*slots+slot] * product_other)
			dPrev.ReadWeighting[r*slots+slot] += dretention * (-cache.FreeGates[r] * product_other)
		}
	}

	for h := 0; h < write_heads; h++ {
		write_gate := cache.WriteGates[h]
		dSignals[layout.WriteGate+h] += dWriteGate[h] * write_gate * (1 - write_gate)
		alloc_gate := cache.AllocGates[h]
		dSignals[layout.AllocGate+h] += dAllocGate[h] * alloc_gate * (1 - alloc_gate)
		for k := 0; k < width; k++ {
			erase := cache.MultiErase[h*width+k]
			dSignals[layout.EraseVector+h*width+k] += dErase[h*width+k] * erase * (1 - erase)
		}
	}
	for r := 0; r < heads; r++ {
		free := cache.FreeGates[r]
		dSignals[layout.FreeGates+r] += dFree[r] * free * (1 - free)
	}

	return nil

}
