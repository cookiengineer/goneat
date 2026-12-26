package memorytask

import "github.com/cookiengineer/goneat/engine/memory"
import "github.com/cookiengineer/goneat/engine/neat"
import "errors"
import "fmt"

// BidirectionalController runs a backward NEAT controller over the reversed
// observation sequence, then a forward NEAT controller with memory consuming
// concatenated forward and backward latents, matching ADNC's offline
// bidirectional structure.
type BidirectionalController struct {
	config      BidirectionalConfig
	unit        *memory.Unit
	layout      memory.SignalLayout
	projector   *memory.Projector
	readSize    int
	latentCount int
	cellSize    int
	fwInputs    int
	fwOutputs   int
	bwInputs    int
	bwOutputs   int
}

// NewBidirectionalController validates the configuration.
func NewBidirectionalController(config BidirectionalConfig) (*BidirectionalController, error) {

	if config.ObservationCount >= 1 && config.ActionCount >= 1 {

		if config.ForwardLatentCount >= 1 && config.BackwardLatentCount >= 1 {

			unit, err := memory.New(config.Memory)
			if err == nil {

				if config.Projector != nil {

					if config.Projector.InputCount == config.ForwardLatentCount+config.BackwardLatentCount {

						if config.Projector.OutputCount == unit.Layout().Count {

							controller := &BidirectionalController{
								config:      config,
								unit:        unit,
								layout:      unit.Layout(),
								projector:   config.Projector,
								readSize:    unit.ReadoutSize(),
								latentCount: config.ForwardLatentCount + config.BackwardLatentCount,
							}
							controller.cellSize = controller.readSize + controller.latentCount
							controller.fwInputs = config.ObservationCount + controller.cellSize + controller.readSize + controller.latentCount
							controller.fwOutputs = config.ActionCount + config.ForwardLatentCount
							controller.bwInputs = config.ObservationCount + config.BackwardLatentCount
							controller.bwOutputs = config.BackwardLatentCount
							return controller, nil

						} else {
							return nil, fmt.Errorf("memorytask.NewBidirectionalController: Projector outputs %d, want %d",
								config.Projector.OutputCount, unit.Layout().Count)
						}
					} else {
						return nil, fmt.Errorf("memorytask.NewBidirectionalController: Projector inputs %d, want %d",
							config.Projector.InputCount, config.ForwardLatentCount+config.BackwardLatentCount)
					}
				} else {
					return nil, errors.New("memorytask.NewBidirectionalController: nil projector")
				}
			} else {
				return nil, err
			}

		} else {
			return nil, errors.New("memorytask.NewBidirectionalController: latent counts must be positive")
		}
	} else {
		return nil, errors.New("memorytask.NewBidirectionalController: invalid observation/action count")
	}

}

// ForwardInputCount returns the forward-network input count.
func (b *BidirectionalController) ForwardInputCount() int { return b.fwInputs }

// ForwardOutputCount returns the forward-network output count.
func (b *BidirectionalController) ForwardOutputCount() int { return b.fwOutputs }

// BackwardInputCount returns the backward-network input count.
func (b *BidirectionalController) BackwardInputCount() int { return b.bwInputs }

// BackwardOutputCount returns the backward-network output count.
func (b *BidirectionalController) BackwardOutputCount() int { return b.bwOutputs }

// Evaluate runs a full offline sequence and returns one action per tick.
func (b *BidirectionalController) Evaluate(forward, backward *neat.Network, observations [][]float64) ([]int, error) {

	actions, _, _, err := b.run(forward, backward, observations, false)
	return actions, err

}

// Trace runs a full offline sequence and returns actions, readouts and final
// memory state.
func (b *BidirectionalController) Trace(forward, backward *neat.Network, observations [][]float64) ([]int, [][]float64, memory.State, error) {
	return b.run(forward, backward, observations, true)
}

func (b *BidirectionalController) run(forward, backward *neat.Network, observations [][]float64, should_capture bool) ([]int, [][]float64, memory.State, error) {

	if forward != nil && backward != nil {

		if forward.InputCount() == b.fwInputs && forward.OutputCount() == b.fwOutputs {

			if backward.InputCount() == b.bwInputs && backward.OutputCount() == b.bwOutputs {

				steps := len(observations)
				for tick, observation := range observations {
					if len(observation) < b.config.ObservationCount {
						return nil, nil, memory.State{}, fmt.Errorf("memorytask.BidirectionalController: Observation %d too short", tick)
					}
				}

				// Backward controller consumes the reversed sequence and carries its own
				// latent state backward in time.
				bw_latents := make([][]float64, steps)
				back_input := make([]float64, b.bwInputs)
				back_output := make([]float64, b.bwOutputs)
				prev_back := make([]float64, b.config.BackwardLatentCount)
				for tick := steps - 1; tick >= 0; tick-- {

					copy(back_input, observations[tick][:b.config.ObservationCount])
					copy(back_input[b.config.ObservationCount:], prev_back)
					if err := backward.Activate(back_input, back_output); err == nil {

						bw_latents[tick] = append([]float64(nil), back_output...)
						copy(prev_back, back_output)

					} else {
						return nil, nil, memory.State{}, err
					}

				}

				actions := make([]int, steps)
				var readouts [][]float64
				if should_capture == true {
					readouts = make([][]float64, steps)
				}
				state := b.unit.NewState()
				prev_cell := make([]float64, b.cellSize)
				next_cell := make([]float64, b.cellSize)
				inputs := make([]float64, b.fwInputs)
				outputs := make([]float64, b.fwOutputs)
				readout := make([]float64, b.readSize)
				signals := make([]float64, b.layout.Count)
				combined := make([]float64, b.latentCount)

				for tick, observation := range observations {

					cell_offset := b.config.ObservationCount
					read_offset := cell_offset + b.cellSize
					latent_offset := read_offset + b.readSize

					// First pass: observation + previous cell output -> forward latent.
					copy(inputs, observation[:b.config.ObservationCount])
					copy(inputs[cell_offset:cell_offset+b.cellSize], prev_cell)
					for i := read_offset; i < b.fwInputs; i++ {
						inputs[i] = 0
					}
					if err := forward.Activate(inputs, outputs); err == nil {

						copy(combined, outputs[b.config.ActionCount:])
						copy(combined[b.config.ForwardLatentCount:], bw_latents[tick])
						if err := b.projector.Apply(combined, signals); err == nil {

							for i := range readout {
								readout[i] = 0
							}
							if err := b.unit.Step(&state, signals, readout); err == nil {

								copy(next_cell[:b.readSize], readout)
								copy(next_cell[b.readSize:], combined)

								// Second pass: current readout and current combined latent drive action.
								copy(inputs, observation[:b.config.ObservationCount])
								copy(inputs[cell_offset:cell_offset+b.cellSize], prev_cell)
								copy(inputs[read_offset:read_offset+b.readSize], readout)
								copy(inputs[latent_offset:latent_offset+b.latentCount], combined)
								if err := forward.Activate(inputs, outputs); err == nil {

									actions[tick] = argmax(outputs[:b.config.ActionCount])

									copy(prev_cell, next_cell)
									if should_capture == true {
										readouts[tick] = append([]float64(nil), readout...)
									}

								} else {
									return nil, nil, memory.State{}, err
								}

							} else {
								return nil, nil, memory.State{}, err
							}

						} else {
							return nil, nil, memory.State{}, err
						}

					} else {
						return nil, nil, memory.State{}, err
					}

				}

				return actions, readouts, state, nil

			} else {
				return nil, nil, memory.State{}, errors.New("memorytask.BidirectionalController: backward network topology mismatch")
			}
		} else {
			return nil, nil, memory.State{}, errors.New("memorytask.BidirectionalController: forward network topology mismatch")
		}
	} else {
		return nil, nil, memory.State{}, errors.New("memorytask.BidirectionalController: nil network")
	}

}
