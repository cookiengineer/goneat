package memory

import "github.com/cookiengineer/goneat/engine/random"
import "encoding/json"
import "fmt"
import "math"

// Unit is a content-based external memory. Step reuses internal scratch
// buffers, so a Unit must not be used concurrently by multiple goroutines.
type Unit struct {
	options Options
	layout  SignalLayout

	allocWeighting   []float64
	nextUsage        []float64
	usageDerivative  []float64
	writeContent     []float64
	writeWeighting   []float64
	readVector       []float64
	eraseVector      []float64
	scores           []float64
	indices          []int
	writeGates       []float64
	allocGates       []float64
	freeGatesSig     []float64
	usageWork        []float64
	usageWorkHistory []float64
	preWriteCombined []float64
	nextPrecedence   []float64
	nextLinkMatrix   []float64
	readForward      []float64
	readBackward     []float64
	readModes        []float64
}

const stateFormat = "goneat.memory.state"

const stateVersion = 1

// StepBackward propagates gradients through the cached Step. dReadout is the
// gradient of the loss wrt the readout buffer. dNext holds gradients wrt the
// state after the step (nil means zero); dPrev is overwritten with gradients
// wrt the state before the step. dSignals is overwritten with gradients wrt
// the layout's raw control signals.
func (u *Unit) StepBackward(cache *StepCache, d_readout []float64, d_next *State, d_prev *State, d_signals []float64) error {

	if cache != nil && len(cache.NewMemory) != 0 {

		if len(d_signals) >= u.layout.Count {

			if len(d_readout) >= u.ReadoutSize() {

				if err := u.validateState(d_prev); err == nil {

					if d_next != nil {
						if err := u.validateState(d_next); err != nil {
							return err
						}
					}

					slots := u.options.MemoryLength
					width := u.options.MemoryWidth
					heads := u.options.ReadHeads
					layout := u.layout

					for i := 0; i < layout.Count; i++ {
						d_signals[i] = 0
					}
					for i := range d_prev.Memory {
						d_prev.Memory[i] = 0
					}
					for i := range d_prev.Usage {
						d_prev.Usage[i] = 0
					}
					for i := range d_prev.WriteWeighting {
						d_prev.WriteWeighting[i] = 0
					}
					for i := range d_prev.ReadWeighting {
						d_prev.ReadWeighting[i] = 0
					}
					for i := range d_prev.Precedence {
						d_prev.Precedence[i] = 0
					}
					for i := range d_prev.LinkMatrix {
						d_prev.LinkMatrix[i] = 0
					}

					if cache.Temporal != true {

						if cache.Multi != true {

							d_new_memory := make([]float64, len(cache.NewMemory))
							d_next_usage := make([]float64, slots)
							d_next_write := make([]float64, slots)
							d_next_read := make([]float64, heads*slots)
							if d_next != nil {

								copy(d_new_memory, d_next.Memory)
								copy(d_next_usage, d_next.Usage)
								copy(d_next_write, d_next.WriteWeighting)
								copy(d_next_read, d_next.ReadWeighting)

							}

							d_scores := make([]float64, slots)
							d_read_weights := append([]float64(nil), d_next_read...)
							d_memory_after_read := make([]float64, len(cache.NewMemory))
							copy(d_memory_after_read, d_new_memory)

							// Read path: readout = readWeights @ newMemory.
							for head := 0; head < heads; head++ {

								row_weights := cache.ReadWeighting[head*slots : (head+1)*slots]
								for slot := 0; slot < slots; slot++ {

									weight_grad := d_read_weights[head*slots+slot]
									memory_row := cache.NewMemory[slot*width : (slot+1)*width]
									for feature := 0; feature < width; feature++ {

										dout := d_readout[head*width+feature]
										weight_grad += dout * memory_row[feature]
										d_memory_after_read[slot*width+feature] += row_weights[slot] * dout

									}
									d_read_weights[head*slots+slot] = weight_grad

								}

								key := cache.Signals[layout.ReadKeys+head*width : layout.ReadKeys+(head+1)*width]
								d_key := make([]float64, width)
								d_strength := 0.0
								contentWeightingBackward(cache.NewMemory, slots, width, key,
									cache.ReadStrengths[head], u.options.MagnitudeFloor,
									row_weights, d_read_weights[head*slots:(head+1)*slots],
									d_memory_after_read, d_key, &d_strength, d_scores)
								for i := 0; i < width; i++ {
									d_signals[layout.ReadKeys+head*width+i] += d_key[i]
								}
								raw_strength := cache.Signals[layout.ReadStrengths+head]
								d_signals[layout.ReadStrengths+head] += d_strength * sigmoid(raw_strength)

							}

							d_new_memory = d_memory_after_read

							// Memory update backward.
							d_write_weighting := append([]float64(nil), d_next_write...)
							d_erase := make([]float64, width)
							d_write_vector := make([]float64, width)
							write_vector := cache.Signals[layout.WriteVector : layout.WriteVector+width]
							for slot := 0; slot < slots; slot++ {

								weight := cache.WriteWeighting[slot]
								for feature := 0; feature < width; feature++ {

									dnew := d_new_memory[slot*width+feature]
									old := cache.PrevState.Memory[slot*width+feature]
									d_prev.Memory[slot*width+feature] += dnew * (1 - weight*cache.Erase[feature])
									d_write_weighting[slot] += dnew * (write_vector[feature] - old*cache.Erase[feature])
									d_erase[feature] += -dnew * old * weight
									d_write_vector[feature] += dnew * weight

								}

							}

							// Write weighting backward.
							d_alloc := make([]float64, slots)
							d_write_content := make([]float64, slots)
							d_alloc_gate := 0.0
							d_write_gate := 0.0
							for slot := 0; slot < slots; slot++ {

								dw := d_write_weighting[slot]
								alloc := cache.AllocWeighting[slot]
								content := cache.WriteContent[slot]
								d_alloc_gate += dw * cache.WriteGate * (alloc - content)
								d_write_gate += dw * (cache.AllocGate*alloc + (1-cache.AllocGate)*content)
								d_alloc[slot] += dw * cache.WriteGate * cache.AllocGate
								d_write_content[slot] += dw * cache.WriteGate * (1 - cache.AllocGate)

							}
							d_signals[layout.AllocGate] += d_alloc_gate * cache.AllocGate * (1 - cache.AllocGate)
							d_signals[layout.WriteGate] += d_write_gate * cache.WriteGate * (1 - cache.WriteGate)

							// Write content backward into previous memory and write key/strength.
							write_key := cache.Signals[layout.WriteKey : layout.WriteKey+width]
							d_write_key := make([]float64, width)
							d_write_strength := 0.0
							contentWeightingBackward(cache.PrevState.Memory, slots, width, write_key,
								cache.WriteStrength, u.options.MagnitudeFloor,
								cache.WriteContent, d_write_content, d_prev.Memory, d_write_key,
								&d_write_strength, d_scores)
							for i := 0; i < width; i++ {

								d_signals[layout.WriteKey+i] += d_write_key[i]
								d_signals[layout.WriteVector+i] += d_write_vector[i]

							}
							raw_write_strength := cache.Signals[layout.WriteStrength]
							d_signals[layout.WriteStrength] += d_write_strength * sigmoid(raw_write_strength)

							// Allocation backward through sorted cumulative product.
							d_usage_alloc := make([]float64, slots)
							d_c := 0.0
							for position := slots - 1; position >= 0; position-- {

								slot := cache.AllocOrder[position]
								usage := cache.NextUsage[slot]
								prefix := cache.AllocPrefix[position]
								d_alloc_slot := d_alloc[slot]
								d_usage_alloc[slot] += prefix * (d_c - d_alloc_slot)
								d_c = d_alloc_slot*(1-usage) + d_c*usage

							}

							// Usage/retention backward.
							d_free := make([]float64, heads)
							pre_usage := cache.PrevState.Usage
							pre_write := cache.PrevState.WriteWeighting
							pre_read := cache.PrevState.ReadWeighting
							for slot := 0; slot < slots; slot++ {

								retention := 1.0
								for head := 0; head < heads; head++ {
									retention *= 1 - cache.FreeGates[head]*pre_read[head*slots+slot]
								}
								dusage := (d_next_usage[slot] + d_usage_alloc[slot]) * cache.UsageDerivative[slot]
								base := pre_usage[slot] + pre_write[slot] - pre_usage[slot]*pre_write[slot]

								d_prev.Usage[slot] += dusage * (1 - pre_write[slot]) * retention
								d_prev.WriteWeighting[slot] += dusage * (1 - pre_usage[slot]) * retention
								dretention := dusage * base

								for head := 0; head < heads; head++ {

									product_other := 1.0
									for other := 0; other < heads; other++ {
										if other != head {
											product_other *= 1 - cache.FreeGates[other]*pre_read[other*slots+slot]
										}
									}
									d_free[head] += dretention * (-pre_read[head*slots+slot] * product_other)
									d_prev.ReadWeighting[head*slots+slot] += dretention * (-cache.FreeGates[head] * product_other)

								}

							}
							for head := 0; head < heads; head++ {

								raw_free := cache.Signals[layout.FreeGates+head]
								d_signals[layout.FreeGates+head] += d_free[head] * sigmoid(raw_free) * (1 - sigmoid(raw_free))

							}

							// Erase transform backward.
							for i := 0; i < width; i++ {

								erase := cache.Erase[i]
								d_signals[layout.EraseVector+i] += d_erase[i] * erase * (1 - erase)

							}

							return nil

						} else {
							return u.stepBackwardMulti(cache, d_readout, d_next, d_prev, d_signals)
						}
					} else {
						return u.stepBackwardDNC(cache, d_readout, d_next, d_prev, d_signals)
					}

				} else {
					return err
				}
			} else {
				return fmt.Errorf("memory.Unit.StepBackward: DReadout has %d values, want at least %d", len(d_readout), u.ReadoutSize())
			}
		} else {
			return fmt.Errorf("memory.Unit.StepBackward: DSignals has %d values, want at least %d", len(d_signals), u.layout.Count)
		}
	} else {
		return fmt.Errorf("memory.Unit.StepBackward: Nil or empty cache")
	}

}

func (u *Unit) stepBackwardDNC(cache *StepCache, d_readout []float64, d_next *State, d_prev *State, d_signals []float64) error {

	slots := u.options.MemoryLength
	width := u.options.MemoryWidth
	heads := u.options.ReadHeads
	layout := u.layout

	d_new_memory := make([]float64, len(cache.NewMemory))
	d_next_usage := make([]float64, slots)
	d_next_write := make([]float64, slots)
	d_next_read := make([]float64, heads*slots)
	d_prec_next := make([]float64, slots)
	d_link_next := make([]float64, slots*slots)
	if d_next != nil {

		copy(d_new_memory, d_next.Memory)
		copy(d_next_usage, d_next.Usage)
		copy(d_next_write, d_next.WriteWeighting)
		copy(d_next_read, d_next.ReadWeighting)
		copy(d_prec_next, d_next.Precedence)
		copy(d_link_next, d_next.LinkMatrix)

	}

	d_scores := make([]float64, slots)
	d_read_weights := append([]float64(nil), d_next_read...)
	d_memory_after_read := append([]float64(nil), d_new_memory...)

	// Read path.
	for head := 0; head < heads; head++ {

		row_weights := cache.ReadWeighting[head*slots : (head+1)*slots]
		for slot := 0; slot < slots; slot++ {

			weight_grad := d_read_weights[head*slots+slot]
			memory_row := cache.NewMemory[slot*width : (slot+1)*width]
			for feature := 0; feature < width; feature++ {

				dout := d_readout[head*width+feature]
				weight_grad += dout * memory_row[feature]
				d_memory_after_read[slot*width+feature] += row_weights[slot] * dout

			}
			d_read_weights[head*slots+slot] = weight_grad

		}

		modes := cache.DNCReadModes[head*3 : head*3+3]
		forward := cache.DNCReadForward[head*slots : (head+1)*slots]
		backward := cache.DNCReadBackward[head*slots : (head+1)*slots]
		content := cache.DNCReadContent[head*slots : (head+1)*slots]

		d_mode := [3]float64{}
		for slot := 0; slot < slots; slot++ {

			dw := d_read_weights[head*slots+slot]
			d_mode[0] += dw * backward[slot]
			d_mode[1] += dw * content[slot]
			d_mode[2] += dw * forward[slot]

		}
		sum_mode := modes[0]*d_mode[0] + modes[1]*d_mode[1] + modes[2]*d_mode[2]
		for mode := 0; mode < 3; mode++ {
			d_signals[layout.ReadModes+head*3+mode] += modes[mode] * (d_mode[mode] - sum_mode)
		}

		d_content := make([]float64, slots)
		for slot := 0; slot < slots; slot++ {
			d_content[slot] = d_read_weights[head*slots+slot] * modes[1]
		}
		key := cache.Signals[layout.ReadKeys+head*width : layout.ReadKeys+(head+1)*width]
		d_key := make([]float64, width)
		d_strength := 0.0
		contentWeightingBackward(cache.NewMemory, slots, width, key,
			cache.ReadStrengths[head], u.options.MagnitudeFloor,
			content, d_content, d_memory_after_read, d_key, &d_strength, d_scores)
		for i := 0; i < width; i++ {
			d_signals[layout.ReadKeys+head*width+i] += d_key[i]
		}
		raw_strength := cache.Signals[layout.ReadStrengths+head]
		d_signals[layout.ReadStrengths+head] += d_strength * sigmoid(raw_strength)

		pre_read := cache.PrevState.ReadWeighting[head*slots : (head+1)*slots]
		for slot := 0; slot < slots; slot++ {

			d_f := d_read_weights[head*slots+slot] * modes[2]
			d_b := d_read_weights[head*slots+slot] * modes[0]
			for i := 0; i < slots; i++ {
				// forward[slot] = sum_i pre_read[i]*L_new[i,slot]
				d_prev.ReadWeighting[head*slots+i] += d_f * cache.NewLinkMatrix[i*slots+slot]
				d_link_next[i*slots+slot] += d_f * pre_read[i]
				// backward[slot] = sum_i pre_read[i]*L_new[slot,i]
				d_prev.ReadWeighting[head*slots+i] += d_b * cache.NewLinkMatrix[slot*slots+i]
				d_link_next[slot*slots+i] += d_b * pre_read[i]

			}

		}

	}
	d_new_memory = d_memory_after_read

	// Memory update backward.
	d_write_weighting := append([]float64(nil), d_next_write...)
	d_erase := make([]float64, width)
	d_write_vector := make([]float64, width)
	write_vector := cache.Signals[layout.WriteVector : layout.WriteVector+width]
	for slot := 0; slot < slots; slot++ {

		weight := cache.WriteWeighting[slot]
		for feature := 0; feature < width; feature++ {

			dnew := d_new_memory[slot*width+feature]
			old := cache.PrevState.Memory[slot*width+feature]
			d_prev.Memory[slot*width+feature] += dnew * (1 - weight*cache.Erase[feature])
			d_write_weighting[slot] += dnew * (write_vector[feature] - old*cache.Erase[feature])
			d_erase[feature] += -dnew * old * weight
			d_write_vector[feature] += dnew * weight

		}

	}

	// Temporal link matrix and precedence backward.
	pre_link := cache.PrevState.LinkMatrix
	pre_prec := cache.PrevState.Precedence
	sum_write := 0.0
	for slot := 0; slot < slots; slot++ {
		sum_write += cache.WriteWeighting[slot]
	}
	d_sum_write := 0.0
	for slot := 0; slot < slots; slot++ {

		dp := d_prec_next[slot]
		d_write_weighting[slot] += dp
		d_sum_write += dp * (-pre_prec[slot])
		d_prev.Precedence[slot] += dp * (1 - sum_write)

	}
	for slot := 0; slot < slots; slot++ {
		d_write_weighting[slot] += d_sum_write
	}
	for row := 0; row < slots; row++ {
		for col := 0; col < slots; col++ {

			if row == col {
				continue
			}
			dl := d_link_next[row*slots+col]
			if dl == 0 {
				continue
			}
			d_prev.LinkMatrix[row*slots+col] += dl * (1 - cache.WriteWeighting[row] - cache.WriteWeighting[col])
			d_write_weighting[row] += dl * (-pre_link[row*slots+col] + pre_prec[col])
			d_write_weighting[col] += dl * (-pre_link[row*slots+col])
			d_prev.Precedence[col] += dl * cache.WriteWeighting[row]

		}
	}

	// Write weighting backward.
	d_alloc := make([]float64, slots)
	d_write_content := make([]float64, slots)
	d_alloc_gate := 0.0
	d_write_gate := 0.0
	for slot := 0; slot < slots; slot++ {

		dw := d_write_weighting[slot]
		alloc := cache.AllocWeighting[slot]
		content := cache.WriteContent[slot]
		d_alloc_gate += dw * cache.WriteGate * (alloc - content)
		d_write_gate += dw * (cache.AllocGate*alloc + (1-cache.AllocGate)*content)
		d_alloc[slot] += dw * cache.WriteGate * cache.AllocGate
		d_write_content[slot] += dw * cache.WriteGate * (1 - cache.AllocGate)

	}
	d_signals[layout.AllocGate] += d_alloc_gate * cache.AllocGate * (1 - cache.AllocGate)
	d_signals[layout.WriteGate] += d_write_gate * cache.WriteGate * (1 - cache.WriteGate)

	// Write content backward.
	write_key := cache.Signals[layout.WriteKey : layout.WriteKey+width]
	d_write_key := make([]float64, width)
	d_write_strength := 0.0
	contentWeightingBackward(cache.PrevState.Memory, slots, width, write_key,
		cache.WriteStrength, u.options.MagnitudeFloor,
		cache.WriteContent, d_write_content, d_prev.Memory, d_write_key,
		&d_write_strength, d_scores)
	for i := 0; i < width; i++ {

		d_signals[layout.WriteKey+i] += d_write_key[i]
		d_signals[layout.WriteVector+i] += d_write_vector[i]

	}
	raw_write_strength := cache.Signals[layout.WriteStrength]
	d_signals[layout.WriteStrength] += d_write_strength * sigmoid(raw_write_strength)

	// Allocation backward.
	d_usage_alloc := make([]float64, slots)
	allocationBackward(cache.NextUsage, cache.AllocOrder, cache.AllocPrefix, d_alloc, d_usage_alloc)

	// Usage/retention backward.
	d_free := make([]float64, heads)
	pre_usage := cache.PrevState.Usage
	pre_write := cache.PrevState.WriteWeighting
	pre_read := cache.PrevState.ReadWeighting
	for slot := 0; slot < slots; slot++ {

		retention := 1.0
		for head := 0; head < heads; head++ {
			retention *= 1 - cache.FreeGates[head]*pre_read[head*slots+slot]
		}
		dusage := (d_next_usage[slot] + d_usage_alloc[slot]) * cache.UsageDerivative[slot]
		base := pre_usage[slot] + pre_write[slot] - pre_usage[slot]*pre_write[slot]
		d_prev.Usage[slot] += dusage * (1 - pre_write[slot]) * retention
		d_prev.WriteWeighting[slot] += dusage * (1 - pre_usage[slot]) * retention
		dretention := dusage * base
		for head := 0; head < heads; head++ {

			product_other := 1.0
			for other := 0; other < heads; other++ {
				if other != head {
					product_other *= 1 - cache.FreeGates[other]*pre_read[other*slots+slot]
				}
			}
			d_free[head] += dretention * (-pre_read[head*slots+slot] * product_other)
			d_prev.ReadWeighting[head*slots+slot] += dretention * (-cache.FreeGates[head] * product_other)

		}

	}
	for head := 0; head < heads; head++ {

		raw_free := cache.Signals[layout.FreeGates+head]
		d_signals[layout.FreeGates+head] += d_free[head] * sigmoid(raw_free) * (1 - sigmoid(raw_free))

	}
	for i := 0; i < width; i++ {

		erase := cache.Erase[i]
		d_signals[layout.EraseVector+i] += d_erase[i] * erase * (1 - erase)

	}

	return nil

}

func (u *Unit) stepBackwardMulti(cache *StepCache, d_readout []float64, d_next *State, d_prev *State, d_signals []float64) error {

	slots := u.options.MemoryLength
	width := u.options.MemoryWidth
	heads := u.options.ReadHeads
	write_heads := cache.WriteHeads
	layout := u.layout

	d_new_memory := make([]float64, len(cache.NewMemory))
	d_next_usage := make([]float64, slots)
	d_next_write := make([]float64, write_heads*slots)
	d_next_read := make([]float64, heads*slots)
	if d_next != nil {

		copy(d_new_memory, d_next.Memory)
		copy(d_next_usage, d_next.Usage)
		copy(d_next_write, d_next.WriteWeighting)
		copy(d_next_read, d_next.ReadWeighting)

	}

	d_scores := make([]float64, slots)
	d_read_weights := append([]float64(nil), d_next_read...)
	d_memory_after_read := append([]float64(nil), d_new_memory...)

	// Read path.
	for head := 0; head < heads; head++ {

		row_weights := cache.ReadWeighting[head*slots : (head+1)*slots]
		for slot := 0; slot < slots; slot++ {

			weight_grad := d_read_weights[head*slots+slot]
			memory_row := cache.NewMemory[slot*width : (slot+1)*width]
			for feature := 0; feature < width; feature++ {

				dout := d_readout[head*width+feature]
				weight_grad += dout * memory_row[feature]
				d_memory_after_read[slot*width+feature] += row_weights[slot] * dout

			}
			d_read_weights[head*slots+slot] = weight_grad

		}
		key := cache.Signals[layout.ReadKeys+head*width : layout.ReadKeys+(head+1)*width]
		d_key := make([]float64, width)
		d_strength := 0.0
		contentWeightingBackward(cache.NewMemory, slots, width, key,
			cache.ReadStrengths[head], u.options.MagnitudeFloor,
			row_weights, d_read_weights[head*slots:(head+1)*slots],
			d_memory_after_read, d_key, &d_strength, d_scores)
		for i := 0; i < width; i++ {
			d_signals[layout.ReadKeys+head*width+i] += d_key[i]
		}
		raw_strength := cache.Signals[layout.ReadStrengths+head]
		d_signals[layout.ReadStrengths+head] += d_strength * sigmoid(raw_strength)

	}
	d_new_memory = d_memory_after_read

	// Multi-write memory update backward.
	d_write_weighting := append([]float64(nil), d_next_write...)
	d_erase := make([]float64, write_heads*width)
	d_write_vector := make([]float64, write_heads*width)
	for slot := 0; slot < slots; slot++ {
		for feature := 0; feature < width; feature++ {

			old := cache.PrevState.Memory[slot*width+feature]
			dnew := d_new_memory[slot*width+feature]
			erase_prod := 1.0
			for h := 0; h < write_heads; h++ {

				weight := cache.WriteWeighting[h*slots+slot]
				erase := cache.MultiErase[h*width+feature]
				erase_prod *= 1 - weight*erase

			}
			d_prev.Memory[slot*width+feature] += dnew * erase_prod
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
				d_write_weighting[h*slots+slot] += dnew * (write_vec - old*erase*product_other)
				d_erase[h*width+feature] += dnew * (-old * weight * product_other)
				d_write_vector[h*width+feature] += dnew * weight

			}

		}
	}

	// Write weighting per head backward.
	d_alloc := make([]float64, write_heads*slots)
	d_write_content := make([]float64, write_heads*slots)
	d_write_gate := make([]float64, write_heads)
	d_alloc_gate := make([]float64, write_heads)
	for h := 0; h < write_heads; h++ {
		for slot := 0; slot < slots; slot++ {

			dw := d_write_weighting[h*slots+slot]
			alloc := cache.AllocWeighting[h*slots+slot]
			content := cache.WriteContent[h*slots+slot]
			write_gate := cache.WriteGates[h]
			alloc_gate := cache.AllocGates[h]
			d_write_gate[h] += dw * (alloc_gate*alloc + (1-alloc_gate)*content)
			d_alloc_gate[h] += dw * write_gate * (alloc - content)
			d_alloc[h*slots+slot] += dw * write_gate * alloc_gate
			d_write_content[h*slots+slot] += dw * write_gate * (1 - alloc_gate)

		}
	}

	// Write content backward per head.
	for h := 0; h < write_heads; h++ {

		write_key := cache.Signals[layout.WriteKey+h*width : layout.WriteKey+(h+1)*width]
		d_write_key := make([]float64, width)
		d_write_strength := 0.0
		contentWeightingBackward(cache.PrevState.Memory, slots, width, write_key,
			cache.MultiWriteStrengths[h], u.options.MagnitudeFloor,
			cache.WriteContent[h*slots:(h+1)*slots],
			d_write_content[h*slots:(h+1)*slots],
			d_prev.Memory, d_write_key, &d_write_strength, d_scores)
		for i := 0; i < width; i++ {
			d_signals[layout.WriteKey+h*width+i] += d_write_key[i]
		}
		raw_strength := cache.Signals[layout.WriteStrength+h]
		d_signals[layout.WriteStrength+h] += d_write_strength * sigmoid(raw_strength)
		for i := 0; i < width; i++ {
			d_signals[layout.WriteVector+h*width+i] += d_write_vector[h*width+i]
		}

	}

	// Allocation loop backward across write heads.
	d_usage_work_next := make([]float64, slots)
	for h := write_heads - 1; h >= 0; h-- {

		usage_before := cache.MultiUsageWork[h*slots : (h+1)*slots]
		order, prefix := allocationOrderPrefix(usage_before, slots)
		d_alloc_total := make([]float64, slots)
		for slot := 0; slot < slots; slot++ {

			alloc_grad := d_alloc[h*slots+slot] + d_usage_work_next[slot]*(1-usage_before[slot])*cache.WriteGates[h]
			d_alloc_total[slot] = alloc_grad
			d_write_gate[h] += d_usage_work_next[slot] * (1 - usage_before[slot]) * cache.AllocWeighting[h*slots+slot]

		}
		d_usage_from_alloc := make([]float64, slots)
		allocationBackward(usage_before, order, prefix, d_alloc_total, d_usage_from_alloc)
		d_usage_work_prev := make([]float64, slots)
		for slot := 0; slot < slots; slot++ {

			update_deriv := 1 - cache.WriteGates[h]*cache.AllocWeighting[h*slots+slot]
			d_usage_work_prev[slot] = d_usage_work_next[slot]*update_deriv + d_usage_from_alloc[slot]

		}
		d_usage_work_next = d_usage_work_prev

	}

	// Usage base formula and retention backward.
	d_free := make([]float64, heads)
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
		dusage := (d_next_usage[slot] + d_usage_work_next[slot]) * cache.UsageDerivative[slot]
		d_prev.Usage[slot] += dusage * (1 - combined) * retention
		dcombined := dusage * (1 - pre_usage[slot]) * retention
		dretention := dusage * (pre_usage[slot] + combined - pre_usage[slot]*combined)
		for h := 0; h < write_heads; h++ {

			product_other := 1.0
			for g := 0; g < write_heads; g++ {
				if g != h {
					product_other *= 1 - pre_write[g*slots+slot]
				}
			}
			d_prev.WriteWeighting[h*slots+slot] += dcombined * product_other

		}
		for r := 0; r < heads; r++ {

			product_other := 1.0
			for other := 0; other < heads; other++ {
				if other != r {
					product_other *= 1 - cache.FreeGates[other]*pre_read[other*slots+slot]
				}
			}
			d_free[r] += dretention * (-pre_read[r*slots+slot] * product_other)
			d_prev.ReadWeighting[r*slots+slot] += dretention * (-cache.FreeGates[r] * product_other)

		}

	}

	for h := 0; h < write_heads; h++ {

		write_gate := cache.WriteGates[h]
		d_signals[layout.WriteGate+h] += d_write_gate[h] * write_gate * (1 - write_gate)
		alloc_gate := cache.AllocGates[h]
		d_signals[layout.AllocGate+h] += d_alloc_gate[h] * alloc_gate * (1 - alloc_gate)
		for k := 0; k < width; k++ {

			erase := cache.MultiErase[h*width+k]
			d_signals[layout.EraseVector+h*width+k] += d_erase[h*width+k] * erase * (1 - erase)

		}

	}
	for r := 0; r < heads; r++ {

		free := cache.FreeGates[r]
		d_signals[layout.FreeGates+r] += d_free[r] * free * (1 - free)

	}

	return nil

}

// StepSequenceBackward backpropagates through a sequence of cached steps. It
// returns gradients wrt the state before the first step and overwrites each
// dSignals entry with the gradient wrt that step's raw control signals.
// dFinal may be nil when there is no loss on the final state.
func (u *Unit) StepSequenceBackward(caches []*StepCache, d_readouts [][]float64, d_final *State, d_signals [][]float64) (State, error) {

	if len(caches) != 0 {

		if len(d_readouts) == len(caches) {

			if len(d_signals) == len(caches) {

				if d_final != nil {
					if err := u.validateState(d_final); err != nil {
						return State{}, err
					}
				}

				slots := u.options.MemoryLength
				width := u.options.MemoryWidth
				heads := u.options.ReadHeads

				var carry *State
				if d_final != nil {

					copy_state := d_final.Clone()
					carry = &copy_state

				}

				for step := len(caches) - 1; step >= 0; step-- {

					prev := State{
						Memory:         make([]float64, slots*width),
						Usage:          make([]float64, slots),
						WriteWeighting: make([]float64, slots),
						ReadWeighting:  make([]float64, heads*slots),
					}
					if err := u.StepBackward(caches[step], d_readouts[step], carry, &prev, d_signals[step]); err == nil {

						if step != 0 {

							carry = &prev
						} else {
							return prev, nil
						}
					} else {
						return State{}, err
					}

				}

				return State{}, fmt.Errorf("memory.Unit.StepSequenceBackward: Unreachable")

			} else {
				return State{}, fmt.Errorf("memory.Unit.StepSequenceBackward: %d signal gradients for %d steps", len(d_signals), len(caches))
			}
		} else {
			return State{}, fmt.Errorf("memory.Unit.StepSequenceBackward: %d readout gradients for %d steps", len(d_readouts), len(caches))
		}
	} else {
		return State{}, fmt.Errorf("memory.Unit.StepSequenceBackward: Empty sequence")
	}

}

// ZeroState returns a state with the correct shape for the unit and all values
// set to zero. It is useful as the initial gradient/state accumulator for
// backward passes, independent of the unit's forward initialization mode.
func (u *Unit) ZeroState() State {

	slots := u.options.MemoryLength
	width := u.options.MemoryWidth
	heads := u.options.ReadHeads
	write_heads := u.writeHeads()
	state := State{
		Memory:         make([]float64, slots*width),
		Usage:          make([]float64, slots),
		WriteWeighting: make([]float64, write_heads*slots),
		ReadWeighting:  make([]float64, heads*slots),
	}
	if u.options.TemporalLinks == true {

		state.Precedence = make([]float64, slots)
		state.LinkMatrix = make([]float64, slots*slots)

	}
	return state

}

func (u *Unit) validateState(state *State) error {

	if state != nil {

		if len(state.Memory) == u.options.MemoryLength*u.options.MemoryWidth {

			if len(state.Usage) == u.options.MemoryLength {

				write_heads := u.writeHeads()
				if len(state.WriteWeighting) == write_heads*u.options.MemoryLength {

					if len(state.ReadWeighting) == u.options.ReadHeads*u.options.MemoryLength {

						if u.options.TemporalLinks == true {
							if len(state.Precedence) == u.options.MemoryLength {

								if len(state.LinkMatrix) == u.options.MemoryLength*u.options.MemoryLength {
								} else {
									return fmt.Errorf("memory.Unit: Link matrix has %d values, want %d", len(state.LinkMatrix), u.options.MemoryLength*u.options.MemoryLength)
								}
							} else {
								return fmt.Errorf("memory.Unit: Precedence has %d values, want %d", len(state.Precedence), u.options.MemoryLength)
							}

						}
						return nil

					} else {
						return fmt.Errorf("memory.Unit: Read weighting has %d values, want %d", len(state.ReadWeighting), u.options.ReadHeads*u.options.MemoryLength)
					}
				} else {
					return fmt.Errorf("memory.Unit: Write weighting has %d values, want %d", len(state.WriteWeighting), write_heads*u.options.MemoryLength)
				}

			} else {
				return fmt.Errorf("memory.Unit: Usage state has %d values, want %d", len(state.Usage), u.options.MemoryLength)
			}
		} else {
			return fmt.Errorf("memory.Unit: Memory state has %d values, want %d", len(state.Memory), u.options.MemoryLength*u.options.MemoryWidth)
		}
	} else {
		return fmt.Errorf("memory.Unit: Nil state")
	}

}

// New validates options and creates a memory unit.
func New(options Options) (*Unit, error) {

	if err := options.Validate(); err == nil {

		slots := options.MemoryLength
		width := options.MemoryWidth
		heads := options.ReadHeads
		write_heads := options.WriteHeads
		if write_heads < 1 {
			write_heads = 1
		}

		unit := &Unit{
			options:          options,
			layout:           newSignalLayout(options),
			allocWeighting:   make([]float64, write_heads*slots),
			nextUsage:        make([]float64, slots),
			usageDerivative:  make([]float64, slots),
			writeContent:     make([]float64, write_heads*slots),
			writeWeighting:   make([]float64, write_heads*slots),
			readVector:       make([]float64, width),
			eraseVector:      make([]float64, write_heads*width),
			scores:           make([]float64, slots),
			indices:          make([]int, slots),
			writeGates:       make([]float64, write_heads),
			allocGates:       make([]float64, write_heads),
			freeGatesSig:     make([]float64, heads),
			usageWork:        make([]float64, slots),
			usageWorkHistory: make([]float64, write_heads*slots),
			preWriteCombined: make([]float64, slots),
		}
		if options.TemporalLinks == true {

			unit.nextPrecedence = make([]float64, slots)
			unit.nextLinkMatrix = make([]float64, slots*slots)
			unit.readForward = make([]float64, slots)
			unit.readBackward = make([]float64, slots)
			unit.readModes = make([]float64, 3)

		}
		return unit, nil

	} else {
		return nil, err
	}

}

// Options returns the unit configuration.
func (u *Unit) Options() Options { return u.options }

func (u *Unit) writeHeads() int {
	if u.options.WriteHeads >= 1 {

		return u.options.WriteHeads
	} else

	// Layout returns the signal offsets expected by Step.
	{
		return 1
	}

}

func (u *Unit) Layout() SignalLayout { return u.layout }

// ReadoutSize returns the number of values written to the readout buffer.
func (u *Unit) ReadoutSize() int { return u.options.ReadHeads * u.options.MemoryWidth }

// NewState returns a fresh deterministic initial state. In ADNC mode the
// memory is filled with 1/(N*W) and the write/read weightings are
// Uniform(0, 1/N), matching unit_simplex_initialization in ADNC. In zero mode
// memory and write weighting are zero and each read head gets a seeded
// normalized simplex weighting.
func (u *Unit) NewState() State {

	slots := u.options.MemoryLength
	width := u.options.MemoryWidth
	heads := u.options.ReadHeads
	write_heads := u.writeHeads()
	rng := random.New(u.options.Seed)

	memory := make([]float64, slots*width)
	usage := make([]float64, slots)
	write_weighting := make([]float64, write_heads*slots)
	read_weighting := make([]float64, heads*slots)

	if u.options.Initialization == InitializationADNC {

		fill := 1 / float64(slots*width)
		for i := range memory {
			memory[i] = fill
		}
		for i := range write_weighting {
			write_weighting[i] = rng.Float64() / float64(slots)
		}
		for i := range read_weighting {
			read_weighting[i] = rng.Float64() / float64(slots)
		}

	} else {

		for head := 0; head < heads; head++ {

			sum := 0.0
			for slot := 0; slot < slots; slot++ {

				value := rng.Float64() + 1e-6
				read_weighting[head*slots+slot] = value
				sum += value

			}
			for slot := 0; slot < slots; slot++ {
				read_weighting[head*slots+slot] /= sum
			}

		}

	}

	state := State{
		Memory:         memory,
		Usage:          usage,
		WriteWeighting: write_weighting,
		ReadWeighting:  read_weighting,
	}
	if u.options.TemporalLinks == true {

		state.Precedence = make([]float64, slots)
		state.LinkMatrix = make([]float64, slots*slots)

	}
	return state

}

// Step applies one memory update. signals must contain at least
// Layout().Count raw control values; readout must hold at least ReadoutSize
// values. The state is only modified when validation succeeds.
func (u *Unit) Step(state *State, signals []float64, readout []float64) error {
	return u.step(state, signals, readout, nil)
}

// StepCached is Step plus a forward cache for StepBackward.
func (u *Unit) StepCached(state *State, signals []float64, readout []float64) (*StepCache, error) {

	cache := &StepCache{}
	if err := u.step(state, signals, readout, cache); err == nil {

		return cache, nil
	} else {
		return nil, err
	}

}

func (u *Unit) step(state *State, signals []float64, readout []float64, cache *StepCache) error {

	if err := u.validateState(state); err == nil {

		if len(signals) >= u.layout.Count {

			if len(readout) >= u.ReadoutSize() {

				slots := u.options.MemoryLength
				width := u.options.MemoryWidth
				heads := u.options.ReadHeads
				write_heads := u.writeHeads()
				layout := u.layout

				if u.options.TemporalLinks != true {

					if write_heads <= 1 {

						if cache != nil {

							cache.Signals = append([]float64(nil), signals[:layout.Count]...)
							cache.PrevState = state.Clone()

						}

						write_key := signals[layout.WriteKey : layout.WriteKey+width]
						write_strength := oneplus(signals[layout.WriteStrength])
						alloc_gate := sigmoid(signals[layout.AllocGate])
						write_gate := sigmoid(signals[layout.WriteGate])
						free_gates := signals[layout.FreeGates : layout.FreeGates+heads]

						for i := 0; i < width; i++ {
							u.eraseVector[i] = sigmoid(signals[layout.EraseVector+i])
						}
						write_vector := signals[layout.WriteVector : layout.WriteVector+width]

						if cache != nil {

							cache.WriteStrength = write_strength
							cache.AllocGate = alloc_gate
							cache.WriteGate = write_gate
							cache.FreeGates = make([]float64, heads)
							for head := 0; head < heads; head++ {
								cache.FreeGates[head] = sigmoid(free_gates[head])
							}
							cache.Erase = append([]float64(nil), u.eraseVector...)
							cache.ReadStrengths = make([]float64, heads)
							for head := 0; head < heads; head++ {
								cache.ReadStrengths[head] = oneplus(signals[layout.ReadStrengths+head])
							}

						}

						usageAllocation(state.Usage, state.WriteWeighting, state.ReadWeighting,
							free_gates, heads, slots,
							u.nextUsage, u.allocWeighting, u.indices, u.usageDerivative)

						if cache != nil {

							cache.UsageDerivative = append([]float64(nil), u.usageDerivative...)
							cache.NextUsage = append([]float64(nil), u.nextUsage...)
							cache.AllocWeighting = append([]float64(nil), u.allocWeighting...)
							cache.AllocOrder = append([]int(nil), u.indices...)
							cache.AllocPrefix = make([]float64, slots)
							cumulative := 1.0
							for i, slot := range u.indices {

								cache.AllocPrefix[i] = cumulative
								cumulative *= u.nextUsage[slot]

							}

						}

						contentWeighting(state.Memory, slots, width, write_key, write_strength,
							u.options.MagnitudeFloor, u.writeContent, u.scores)

						if cache != nil {
							cache.WriteContent = append([]float64(nil), u.writeContent...)
						}

						for slot := 0; slot < slots; slot++ {
							u.writeWeighting[slot] = write_gate * (alloc_gate*u.allocWeighting[slot] + (1-alloc_gate)*u.writeContent[slot])
						}

						for slot := 0; slot < slots; slot++ {

							weight := u.writeWeighting[slot]
							row := state.Memory[slot*width : (slot+1)*width]
							for feature := 0; feature < width; feature++ {
								row[feature] = row[feature]*(1-weight*u.eraseVector[feature]) + weight*write_vector[feature]
							}

						}

						if cache != nil {

							cache.NewMemory = append([]float64(nil), state.Memory...)
							cache.WriteWeighting = append([]float64(nil), u.writeWeighting...)

						}

						for head := 0; head < heads; head++ {

							key := signals[layout.ReadKeys+head*width : layout.ReadKeys+(head+1)*width]
							strength := oneplus(signals[layout.ReadStrengths+head])
							row_weights := state.ReadWeighting[head*slots : (head+1)*slots]

							contentWeighting(state.Memory, slots, width, key, strength, u.options.MagnitudeFloor, row_weights, u.scores)

							for feature := 0; feature < width; feature++ {
								u.readVector[feature] = 0
							}
							for slot := 0; slot < slots; slot++ {

								weight := row_weights[slot]
								memory_row := state.Memory[slot*width : (slot+1)*width]
								for feature := 0; feature < width; feature++ {
									u.readVector[feature] += weight * memory_row[feature]
								}

							}
							copy(readout[head*width:(head+1)*width], u.readVector)

						}

						if cache != nil {
							cache.ReadWeighting = append([]float64(nil), state.ReadWeighting...)
						}

						copy(state.Usage, u.nextUsage)
						copy(state.WriteWeighting, u.writeWeighting)
						return nil

					} else {
						return u.stepMulti(state, signals, readout, slots, width, heads, write_heads, layout, cache)
					}
				} else {
					return u.stepDNC(state, signals, readout, slots, width, heads, layout, cache)
				}

			} else {
				return fmt.Errorf("memory.Unit.Step: Readout has %d values, want at least %d", len(readout), u.ReadoutSize())
			}
		} else {
			return fmt.Errorf("memory.Unit.Step: Signals has %d values, want at least %d", len(signals), u.layout.Count)
		}
	} else {
		return err
	}

}

func (u *Unit) stepDNC(state *State, signals []float64, readout []float64,
	slots, width, heads int, layout SignalLayout, cache *StepCache) error {

	write_key := signals[layout.WriteKey : layout.WriteKey+width]
	write_strength := oneplus(signals[layout.WriteStrength])
	alloc_gate := sigmoid(signals[layout.AllocGate])
	write_gate := sigmoid(signals[layout.WriteGate])
	free_gates := signals[layout.FreeGates : layout.FreeGates+heads]
	for i := 0; i < width; i++ {
		u.eraseVector[i] = sigmoid(signals[layout.EraseVector+i])
	}
	write_vector := signals[layout.WriteVector : layout.WriteVector+width]

	if cache != nil {

		cache.Signals = append([]float64(nil), signals[:layout.Count]...)
		cache.PrevState = state.Clone()
		cache.Temporal = true
		cache.WriteStrength = write_strength
		cache.AllocGate = alloc_gate
		cache.WriteGate = write_gate
		cache.FreeGates = make([]float64, heads)
		for head := 0; head < heads; head++ {
			cache.FreeGates[head] = sigmoid(free_gates[head])
		}
		cache.Erase = append([]float64(nil), u.eraseVector...)
		cache.ReadStrengths = make([]float64, heads)
		for head := 0; head < heads; head++ {
			cache.ReadStrengths[head] = oneplus(signals[layout.ReadStrengths+head])
		}
		cache.DNCReadForward = make([]float64, heads*slots)
		cache.DNCReadBackward = make([]float64, heads*slots)
		cache.DNCReadContent = make([]float64, heads*slots)
		cache.DNCReadModes = make([]float64, heads*3)

	}

	usageAllocation(state.Usage, state.WriteWeighting, state.ReadWeighting,
		free_gates, heads, slots,
		u.nextUsage, u.allocWeighting, u.indices, u.usageDerivative)

	contentWeighting(state.Memory, slots, width, write_key, write_strength,
		u.options.MagnitudeFloor, u.writeContent, u.scores)

	for slot := 0; slot < slots; slot++ {
		u.writeWeighting[slot] = write_gate * (alloc_gate*u.allocWeighting[slot] + (1-alloc_gate)*u.writeContent[slot])
	}

	if cache != nil {

		cache.UsageDerivative = append([]float64(nil), u.usageDerivative...)
		cache.NextUsage = append([]float64(nil), u.nextUsage...)
		cache.AllocWeighting = append([]float64(nil), u.allocWeighting...)
		cache.AllocOrder = append([]int(nil), u.indices...)
		cache.AllocPrefix = make([]float64, slots)
		cumulative := 1.0
		for i, slot := range u.indices {

			cache.AllocPrefix[i] = cumulative
			cumulative *= u.nextUsage[slot]

		}
		cache.WriteContent = append([]float64(nil), u.writeContent...)
		cache.WriteWeighting = append([]float64(nil), u.writeWeighting...)

	}

	for slot := 0; slot < slots; slot++ {

		weight := u.writeWeighting[slot]
		row := state.Memory[slot*width : (slot+1)*width]
		for feature := 0; feature < width; feature++ {
			row[feature] = row[feature]*(1-weight*u.eraseVector[feature]) + weight*write_vector[feature]
		}

	}
	if cache != nil {
		cache.NewMemory = append([]float64(nil), state.Memory...)
	}

	// Temporal link matrix and precedence.
	sum_write := 0.0
	for slot := 0; slot < slots; slot++ {
		sum_write += u.writeWeighting[slot]
	}
	for slot := 0; slot < slots; slot++ {
		u.nextPrecedence[slot] = (1-sum_write)*state.Precedence[slot] + u.writeWeighting[slot]
	}
	for row := 0; row < slots; row++ {
		for col := 0; col < slots; col++ {

			index := row*slots + col
			if row == col {
				u.nextLinkMatrix[index] = 0
			} else {

				updated := (1-u.writeWeighting[row]-u.writeWeighting[col])*state.LinkMatrix[index] +
					u.writeWeighting[row]*state.Precedence[col]
				u.nextLinkMatrix[index] = updated

			}

		}
	}
	if cache != nil {

		cache.NewPrecedence = append([]float64(nil), u.nextPrecedence...)
		cache.NewLinkMatrix = append([]float64(nil), u.nextLinkMatrix...)

	}

	for head := 0; head < heads; head++ {

		pre_read := state.ReadWeighting[head*slots : (head+1)*slots]
		for col := 0; col < slots; col++ {

			forward := 0.0
			backward := 0.0
			for row := 0; row < slots; row++ {

				forward += pre_read[row] * u.nextLinkMatrix[row*slots+col]
				backward += pre_read[row] * u.nextLinkMatrix[col*slots+row]

			}
			u.readForward[col] = forward
			u.readBackward[col] = backward

		}

		key := signals[layout.ReadKeys+head*width : layout.ReadKeys+(head+1)*width]
		strength := oneplus(signals[layout.ReadStrengths+head])
		contentWeighting(state.Memory, slots, width, key, strength,
			u.options.MagnitudeFloor, u.writeContent, u.scores)

		modes := signals[layout.ReadModes+head*3 : layout.ReadModes+head*3+3]
		softmax(modes, u.readModes)
		if cache != nil {

			copy(cache.DNCReadForward[head*slots:(head+1)*slots], u.readForward)
			copy(cache.DNCReadBackward[head*slots:(head+1)*slots], u.readBackward)
			copy(cache.DNCReadContent[head*slots:(head+1)*slots], u.writeContent[:slots])
			copy(cache.DNCReadModes[head*3:head*3+3], u.readModes)

		}
		row_weights := state.ReadWeighting[head*slots : (head+1)*slots]
		for slot := 0; slot < slots; slot++ {
			row_weights[slot] = u.readModes[0]*u.readBackward[slot] +
				u.readModes[1]*u.writeContent[slot] +
				u.readModes[2]*u.readForward[slot]
		}
		for feature := 0; feature < width; feature++ {
			u.readVector[feature] = 0
		}
		for slot := 0; slot < slots; slot++ {

			weight := row_weights[slot]
			memory_row := state.Memory[slot*width : (slot+1)*width]
			for feature := 0; feature < width; feature++ {
				u.readVector[feature] += weight * memory_row[feature]
			}

		}
		copy(readout[head*width:(head+1)*width], u.readVector)

	}

	if cache != nil {
		cache.ReadWeighting = append([]float64(nil), state.ReadWeighting...)
	}

	copy(state.Usage, u.nextUsage)
	copy(state.WriteWeighting, u.writeWeighting)
	copy(state.Precedence, u.nextPrecedence)
	copy(state.LinkMatrix, u.nextLinkMatrix)
	return nil

}

func (u *Unit) stepMulti(state *State, signals []float64, readout []float64,
	slots, width, heads, write_heads int, layout SignalLayout, cache *StepCache) error {

	if cache != nil {

		cache.Signals = append([]float64(nil), signals[:layout.Count]...)
		cache.PrevState = state.Clone()
		cache.Multi = true
		cache.WriteHeads = write_heads

	}

	for h := 0; h < write_heads; h++ {

		u.writeGates[h] = sigmoid(signals[layout.WriteGate+h])
		u.allocGates[h] = sigmoid(signals[layout.AllocGate+h])

	}
	for r := 0; r < heads; r++ {
		u.freeGatesSig[r] = sigmoid(signals[layout.FreeGates+r])
	}
	for h := 0; h < write_heads; h++ {
		for k := 0; k < width; k++ {
			u.eraseVector[h*width+k] = sigmoid(signals[layout.EraseVector+h*width+k])
		}
	}

	if cache != nil {

		cache.WriteGates = append([]float64(nil), u.writeGates...)
		cache.AllocGates = append([]float64(nil), u.allocGates...)
		cache.FreeGates = append([]float64(nil), u.freeGatesSig...)
		cache.MultiErase = append([]float64(nil), u.eraseVector...)
		cache.MultiWriteStrengths = make([]float64, write_heads)
		for h := 0; h < write_heads; h++ {
			cache.MultiWriteStrengths[h] = oneplus(signals[layout.WriteStrength+h])
		}

	}

	usageAllocationMulti(state.Usage, state.WriteWeighting, state.ReadWeighting,
		u.freeGatesSig, u.writeGates, write_heads, heads, slots,
		u.nextUsage, u.allocWeighting, u.indices, u.usageWork,
		u.usageWorkHistory, u.preWriteCombined, u.usageDerivative)

	if cache != nil {

		cache.UsageDerivative = append([]float64(nil), u.usageDerivative...)
		cache.NextUsage = append([]float64(nil), u.nextUsage...)
		cache.AllocWeighting = append([]float64(nil), u.allocWeighting...)
		cache.MultiUsageWork = append([]float64(nil), u.usageWorkHistory...)

	}

	for h := 0; h < write_heads; h++ {

		key := signals[layout.WriteKey+h*width : layout.WriteKey+(h+1)*width]
		strength := oneplus(signals[layout.WriteStrength+h])
		contentWeighting(state.Memory, slots, width, key, strength,
			u.options.MagnitudeFloor,
			u.writeContent[h*slots:(h+1)*slots], u.scores)

	}
	if cache != nil {
		cache.WriteContent = append([]float64(nil), u.writeContent...)
	}
	for h := 0; h < write_heads; h++ {
		for slot := 0; slot < slots; slot++ {

			index := h*slots + slot
			u.writeWeighting[index] = u.writeGates[h] * (u.allocGates[h]*u.allocWeighting[index] + (1-u.allocGates[h])*u.writeContent[index])

		}
	}

	for slot := 0; slot < slots; slot++ {
		for feature := 0; feature < width; feature++ {

			erase_prod := 1.0
			write_sum := 0.0
			for h := 0; h < write_heads; h++ {

				weight := u.writeWeighting[h*slots+slot]
				erase_prod *= 1 - weight*u.eraseVector[h*width+feature]
				write_sum += weight * signals[layout.WriteVector+h*width+feature]

			}
			state.Memory[slot*width+feature] = state.Memory[slot*width+feature]*erase_prod + write_sum

		}
	}

	if cache != nil {

		cache.NewMemory = append([]float64(nil), state.Memory...)
		cache.WriteWeighting = append([]float64(nil), u.writeWeighting...)
		cache.ReadStrengths = make([]float64, heads)

	}

	for head := 0; head < heads; head++ {

		key := signals[layout.ReadKeys+head*width : layout.ReadKeys+(head+1)*width]
		strength := oneplus(signals[layout.ReadStrengths+head])
		if cache != nil {
			cache.ReadStrengths[head] = strength
		}
		row_weights := state.ReadWeighting[head*slots : (head+1)*slots]
		contentWeighting(state.Memory, slots, width, key, strength,
			u.options.MagnitudeFloor, row_weights, u.scores)
		for feature := 0; feature < width; feature++ {
			u.readVector[feature] = 0
		}
		for slot := 0; slot < slots; slot++ {

			weight := row_weights[slot]
			memory_row := state.Memory[slot*width : (slot+1)*width]
			for feature := 0; feature < width; feature++ {
				u.readVector[feature] += weight * memory_row[feature]
			}

		}
		copy(readout[head*width:(head+1)*width], u.readVector)

	}

	if cache != nil {
		cache.ReadWeighting = append([]float64(nil), state.ReadWeighting...)
	}

	copy(state.Usage, u.nextUsage)
	copy(state.WriteWeighting, u.writeWeighting)
	return nil

}

// EncodeState serializes a state with a format/version envelope.
func (u *Unit) EncodeState(state State) ([]byte, error) {

	if err := u.validateState(&state); err == nil {

		return json.Marshal(stateSnapshot{
			Format:  stateFormat,
			Version: stateVersion,
			State:   state,
		})
	} else {
		return nil, err
	}

}

// DecodeState validates and restores a state encoded by EncodeState.
func (u *Unit) DecodeState(data []byte) (State, error) {

	var snapshot stateSnapshot
	if err := json.Unmarshal(data, &snapshot); err == nil {

		if snapshot.Format == stateFormat {

			if snapshot.Version == stateVersion {

				if err := u.validateState(&snapshot.State); err == nil {

					for _, values := range [][]float64{snapshot.State.Memory, snapshot.State.Usage,
						snapshot.State.WriteWeighting, snapshot.State.ReadWeighting,
						snapshot.State.Precedence, snapshot.State.LinkMatrix} {
						for _, value := range values {
							if math.IsNaN(value) || math.IsInf(value, 0) {
								return State{}, fmt.Errorf("memory.Unit.DecodeState: non-finite state value")
							}
						}
					}
					for _, value := range snapshot.State.Usage {
						if value < 0 || value > 1 {
							return State{}, fmt.Errorf("memory.Unit.DecodeState: Usage value %v out of range", value)
						}
					}
					return snapshot.State.Clone(), nil

				} else {
					return State{}, err
				}
			} else {
				return State{}, fmt.Errorf("memory.Unit.DecodeState: Unsupported version %d", snapshot.Version)
			}
		} else {
			return State{}, fmt.Errorf("memory.Unit.DecodeState: Unexpected format %q", snapshot.Format)
		}
	} else {
		return State{}, fmt.Errorf("memory.Unit.DecodeState: %s", err.Error())
	}

}
