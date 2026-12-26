// Package neatbridge connects the policy-agnostic memory controller to NEAT
// networks, backprop graphs and sequence BPTT. All forward work is performed by
// controller.Controller so inference and training share exactly one tick
// implementation.
package neatbridge

import "github.com/cookiengineer/goneat/engine/backprop"
import "github.com/cookiengineer/goneat/engine/memory"
import "github.com/cookiengineer/goneat/engine/memory/controller"
import "github.com/cookiengineer/goneat/engine/neat"
import "errors"
import "fmt"
import "math"

// SequenceTrainer performs full sequence BPTT through the controller network
// (both passes), projector, memory unit and bypass dropout. It updates NEAT
// genome weights and optionally applies projection gradients.
type SequenceTrainer struct {
	Controller         *controller.Controller
	Genome             *neat.Genome
	Network            *neat.Network
	Graph              *backprop.Graph
	NeatTrainer        *backprop.Trainer
	ProjectorOptimizer backprop.Optimizer
	ParameterRange     float64
	// TrainProjector controls whether ApplyGradients updates the projection.
	// Keep false when projection parameters are shared or evolved separately.
	TrainProjector bool
}

// NewSequenceTrainer creates a trainer for a fixed topology controller.
func NewSequenceTrainer(ctrl *controller.Controller, genome *neat.Genome, neat_trainer *backprop.Trainer, projector_optimizer backprop.Optimizer) (*SequenceTrainer, error) {

	if ctrl != nil {

		if ctrl.Config().Feedback != false {

			if genome != nil {

				network, err := neat.NewNetwork(genome)
				if err == nil {

					if network.InputCount() == ctrl.InputCount() && network.OutputCount() == ctrl.OutputCount() {

						if neat_trainer == nil {
							neat_trainer = backprop.NewTrainer(backprop.NewSGD(0.05, 0.9), 4)
						}
						if projector_optimizer == nil {
							projector_optimizer = backprop.NewSGD(0.05, 0.9)
						}
						return &SequenceTrainer{
							Controller:         ctrl,
							Genome:             genome,
							Network:            network,
							Graph:              backprop.NewGraph(network),
							NeatTrainer:        neat_trainer,
							ProjectorOptimizer: projector_optimizer,
							ParameterRange:     10,
							TrainProjector:     true,
						}, nil

					} else {
						return nil, errors.New("memory.neatbridge.NewSequenceTrainer: genome topology does not match controller")
					}
				} else {
					return nil, err
				}

			} else {
				return nil, errors.New("memory.neatbridge.NewSequenceTrainer: nil genome")
			}
		} else {
			return nil, errors.New("memory.neatbridge.NewSequenceTrainer: sequence training requires feedback")
		}
	} else {
		return nil, errors.New("memory.neatbridge.NewSequenceTrainer: nil controller")
	}

}

// Loss evaluates average cross-entropy over supervised action targets without
// updating parameters. Target entries below zero are unsupervised ticks.
func (t *SequenceTrainer) Loss(observations [][]float64, targets []int) (float64, error) {

	if len(targets) == len(observations) {

		rollout, err := t.Controller.Run(t.Network, observations, controller.RunOptions{Capture: true})
		if err == nil {

			total := 0.0
			supervised := 0
			for tick, target := range targets {
				if target >= 0 {

					if target < t.Controller.ActionCount() {

						logits := rollout.Steps[tick].Outputs[:t.Controller.ActionCount()]
						total += CrossEntropyLoss(logits, target)
						supervised++

					} else {
						return 0, fmt.Errorf("memory.neatbridge.SequenceTrainer: Target %d out of range", target)
					}
				} else {
					continue
				}

			}
			if supervised != 0 {

				return total / float64(supervised), nil
			} else {
				return 0, errors.New("memory.neatbridge.SequenceTrainer: no supervised targets")
			}

		} else {
			return 0, err
		}

	} else {
		return 0, fmt.Errorf("memory.neatbridge.SequenceTrainer: %d targets for %d observations", len(targets), len(observations))
	}

}

// ComputeGradients runs forward and BPTT and fills Graph and projection
// gradients without applying them. Cross-entropy gradients are averaged over
// supervised ticks.
func (t *SequenceTrainer) ComputeGradients(observations [][]float64, targets []int) (float64, error) {

	if len(targets) == len(observations) {

		rollout, err := t.Controller.Run(t.Network, observations, controller.RunOptions{Capture: true})
		if err == nil {

			action_count := t.Controller.ActionCount()
			gradients := make([][]float64, len(rollout.Steps))
			total := 0.0
			supervised := 0
			for tick, target := range targets {
				if target >= 0 {

					if target < action_count {

						logits := rollout.Steps[tick].Outputs[:action_count]
						total += CrossEntropyLoss(logits, target)
						supervised++

					} else {
						return 0, fmt.Errorf("memory.neatbridge.SequenceTrainer: Target %d out of range", target)
					}
				} else {
					continue
				}

			}
			if supervised != 0 {

				scale := 1 / float64(supervised)
				for tick, target := range targets {
					if target >= 0 {

						gradient := make([]float64, t.Controller.OutputCount())
						CrossEntropyGradient(rollout.Steps[tick].Outputs[:action_count], target, gradient[:action_count])
						for i := range gradient {
							gradient[i] *= scale
						}
						gradients[tick] = gradient

					} else {
						continue
					}

				}
				if err := t.Backward(rollout, gradients); err == nil {

					return total / float64(supervised), nil
				} else {
					return 0, err
				}

			} else {
				return 0, errors.New("memory.neatbridge.SequenceTrainer: no supervised targets")
			}

		} else {
			return 0, err
		}

	} else {
		return 0, fmt.Errorf("memory.neatbridge.SequenceTrainer: %d targets for %d observations", len(targets), len(observations))
	}

}

// Backward propagates arbitrary per-tick output gradients through a captured
// rollout. dOutputs has one entry per tick; nil entries are treated as zero.
// Gradients are accumulated into Graph and projection parameters.
func (t *SequenceTrainer) Backward(rollout *controller.Rollout, d_outputs [][]float64) error {

	if rollout != nil {

		if len(d_outputs) == len(rollout.Steps) {

			if len(rollout.Steps) != 0 {

				ctrl := t.Controller
				projection := ctrl.Projection()
				t.Graph.ZeroGradients()
				projection.ZeroGradients()

				d_state_next := ctrl.Unit().ZeroState()
				carry_read := make([]float64, ctrl.ReadoutSize())
				carry_latent := make([]float64, ctrl.LatentCount())
				cell_offset := ctrl.ObservationCount()
				current_read_offset := cell_offset + ctrl.ReadoutSize() + ctrl.LatentCount()
				current_latent_offset := current_read_offset + ctrl.ReadoutSize()
				dropout := ctrl.Config().BypassDropout
				keep := 1 - dropout

				for tick := len(rollout.Steps) - 1; tick >= 0; tick-- {

					step := &rollout.Steps[tick]
					if step.Cache != nil {

						dy := make([]float64, ctrl.OutputCount())
						if len(d_outputs[tick]) > 0 {
							if len(d_outputs[tick]) == ctrl.OutputCount() {

								copy(dy, d_outputs[tick])
							} else {
								return fmt.Errorf("memory.neatbridge.SequenceTrainer: Tick %d has %d output gradients, want %d", tick, len(d_outputs[tick]), ctrl.OutputCount())
							}

						}

						// Pass 2 output gradient.
						if _, err := t.Graph.Forward(step.InputsAction); err == nil {

							t.Graph.AccumulateOutputGradient(dy)
							d_b := t.Graph.InputGradients()

							d_prev_cell_pass2 := d_b[cell_offset : cell_offset+ctrl.ReadoutSize()+ctrl.LatentCount()]
							d_readout_direct := d_b[current_read_offset : current_read_offset+ctrl.ReadoutSize()]
							d_latent_pass2 := d_b[current_latent_offset : current_latent_offset+ctrl.LatentCount()]

							d_readout := make([]float64, ctrl.ReadoutSize())
							for i := range d_readout {
								d_readout[i] = d_readout_direct[i] + carry_read[i]
							}
							d_signals := make([]float64, ctrl.Layout().Count)
							d_prev_state := ctrl.Unit().ZeroState()
							if err := ctrl.Unit().StepBackward(step.Cache, d_readout, &d_state_next, &d_prev_state, d_signals); err == nil {

								d_state_next = d_prev_state

								d_latent_proj := make([]float64, ctrl.LatentCount())
								if err := projection.Backward(step.Latent, d_signals, d_latent_proj); err == nil {

									d_dropped := make([]float64, ctrl.LatentCount())
									for i := range d_dropped {
										d_dropped[i] = d_latent_pass2[i] + carry_latent[i]
									}
									d_latent := make([]float64, ctrl.LatentCount())
									if dropout > 0 {
										for i := range d_latent {

											d_latent[i] = d_latent_proj[i]
											if step.DropMask[i] == true {
												d_latent[i] += d_dropped[i] / keep
											}

										}
									} else {
										for i := range d_latent {
											d_latent[i] = d_latent_proj[i] + d_dropped[i]
										}
									}

									// Pass 1 latent output gradient.
									dh := make([]float64, ctrl.OutputCount())
									copy(dh[ctrl.ActionCount():], d_latent)
									if _, err := t.Graph.Forward(step.InputsController); err == nil {

										t.Graph.AccumulateOutputGradient(dh)
										d_a := t.Graph.InputGradients()

										for i := 0; i < ctrl.ReadoutSize(); i++ {
											carry_read[i] = d_a[cell_offset+i] + d_prev_cell_pass2[i]
										}
										for i := 0; i < ctrl.LatentCount(); i++ {
											carry_latent[i] = d_a[cell_offset+ctrl.ReadoutSize()+i] + d_prev_cell_pass2[ctrl.ReadoutSize()+i]
										}

									} else {
										return err
									}

								} else {
									return err
								}

							} else {
								return err
							}

						} else {
							return err
						}

					} else {
						return errors.New("memory.neatbridge.SequenceTrainer: rollout is missing forward caches")
					}

				}
				return nil

			} else {
				return errors.New("memory.neatbridge.SequenceTrainer: empty rollout")
			}
		} else {
			return fmt.Errorf("memory.neatbridge.SequenceTrainer: %d gradient entries for %d ticks", len(d_outputs), len(rollout.Steps))
		}
	} else {
		return errors.New("memory.neatbridge.SequenceTrainer: nil rollout")
	}

}

// ApplyGradients applies the latest Graph gradients and, when enabled, the
// projection gradients. Dense projectors use ProjectorOptimizer; CPPN-backed
// projectors implement controller.TrainableProjection.
func (t *SequenceTrainer) ApplyGradients() error {

	ctrl := t.Controller
	if t.TrainProjector == true {
		switch projection := ctrl.Projection().(type) {

		case *memory.Projector:
			if err := t.applyProjector(projection); err != nil {
				return err
			}

		case controller.TrainableProjection:
			if err := projection.ApplyProjectionGradients(); err != nil {
				return err
			}

		default:
			return errors.New("memory.neatbridge.SequenceTrainer: projection does not support gradient application")

		}
	}
	t.NeatTrainer.ApplyGradients(t.Genome, t.Graph.WeightGradients())
	return nil

}

func (t *SequenceTrainer) applyProjector(projector *memory.Projector) error {

	range_value := t.ParameterRange
	apply := func(key int, parameter, gradient float64) float64 {

		updated := t.ProjectorOptimizer.Update(key, parameter, gradient)
		if math.IsNaN(updated) == false && math.IsInf(updated, 0) == false {

			if range_value > 0 {
				if updated > range_value {
					updated = range_value
				} else if updated < -range_value {
					updated = -range_value
				}
			}
			return updated

		} else {
			return parameter
		}

	}

	base := 1_000_000_000
	for i := range projector.Weights {
		projector.Weights[i] = apply(base+i, projector.Weights[i], projector.WeightGradients()[i])
	}
	bias_base := base + len(projector.Weights)
	for i := range projector.Bias {
		projector.Bias[i] = apply(bias_base+i, projector.Bias[i], projector.BiasGradients()[i])
	}
	if projector.UseLayerNorm == true {

		scale_base := bias_base + len(projector.Bias)
		for i := range projector.Scale {
			projector.Scale[i] = apply(scale_base+i, projector.Scale[i], projector.ScaleGradients()[i])
		}
		beta_base := scale_base + len(projector.Scale)
		for i := range projector.Beta {
			projector.Beta[i] = apply(beta_base+i, projector.Beta[i], projector.BetaGradients()[i])
		}

	}
	return nil

}

// TrainEpisode computes gradients, applies them and returns the loss.
func (t *SequenceTrainer) TrainEpisode(observations [][]float64, targets []int) (float64, error) {

	loss, err := t.ComputeGradients(observations, targets)
	if err == nil {

		if err := t.ApplyGradients(); err == nil {

			return loss, nil
		} else {
			return 0, err
		}
	} else {
		return 0, err
	}

}
