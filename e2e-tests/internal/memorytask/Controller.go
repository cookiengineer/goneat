// Package memorytask contains the task-specific wiring and scoring helpers
// shared by the memory end-to-end scenarios. Reusable controller, projection
// and BPTT machinery lives in public engine/memory packages.
package memorytask

import "github.com/cookiengineer/goneat/engine/memory"
import "github.com/cookiengineer/goneat/engine/memory/controller"
import "github.com/cookiengineer/goneat/engine/neat"
import "errors"
import "fmt"

// Controller is the scenario-facing wrapper around the public memory
// controller. It adds action argmax and the benchmark ablation modes.
type Controller struct {
	mode        Mode
	obsCount    int
	actionCount int
	ctrl        *controller.Controller
	projector   *memory.Projector
	layout      memory.SignalLayout
	readSize    int
	inputCount  int
	outputCount int
}

const (
	// ModeMemory enables the memory unit, projection and cell-output feedback.
	ModeMemory Mode = iota
	// ModeNoMemory removes all memory inputs, outputs and recurrence.
	ModeNoMemory
	// ModeNoRead keeps memory outputs but disables memory/state feedback so
	// the rollout is a feed-forward ablation.
	ModeNoRead
	// ModeNoWrite keeps memory wiring but forces the write gate closed and
	// disables feedback so memory cannot carry information.
	ModeNoWrite
)

// NewController creates a controller with a direct identity projection.
func NewController(obs_count, action_count int, options memory.Options, mode Mode) (*Controller, error) {
	return NewControllerWithConfig(obs_count, action_count, ControllerConfig{Mode: mode, Memory: options})
}

// NewControllerWithConfig validates dimensions and creates the rollout helper.
func NewControllerWithConfig(obs_count, action_count int, config ControllerConfig) (*Controller, error) {

	if obs_count >= 1 {

		if action_count >= 1 {

			if config.BypassDropout >= 0 && config.BypassDropout < 1 {

				wrapper := &Controller{
					mode:        config.Mode,
					obsCount:    obs_count,
					actionCount: action_count,
				}
				if config.Mode != ModeNoMemory {

					projection := config.Projection
					if projection == nil && config.Projector != nil {
						projection = config.Projector
					}
					if config.Mode == ModeNoWrite {

						if projection == nil {

							unit, err := memory.New(config.Memory)
							if err == nil {

								identity, err := memory.NewIdentityProjector(unit.Layout().Count, memory.ProjectorOptions{LayerNorm: config.LayerNorm})
								if err == nil {

									projection = identity
								} else {
									return nil, err
								}

							} else {
								return nil, err
							}

						}
						layout := memory.SignalLayout{}
						unit, err := memory.New(config.Memory)
						if err == nil {

							layout = unit.Layout()
							projection = &noWriteProjection{inner: projection, gate: layout.WriteGate}

						} else {
							return nil, err
						}

					}

					ctrl, err := controller.New(controller.Config{
						ObservationCount: obs_count,
						ActionCount:      action_count,
						Memory:           config.Memory,
						Projection:       projection,
						LayerNorm:        config.LayerNorm,
						Feedback:         config.Mode == ModeMemory,
						BypassDropout:    config.BypassDropout,
						DropoutSeed:      config.DropoutSeed,
					})
					if err == nil {

						wrapper.ctrl = ctrl
						wrapper.layout = ctrl.Layout()
						wrapper.readSize = ctrl.ReadoutSize()
						wrapper.inputCount = ctrl.InputCount()
						wrapper.outputCount = ctrl.OutputCount()
						if config.Projector != nil {
							wrapper.projector = config.Projector
						} else if dense, ok := ctrl.Projection().(*memory.Projector); ok == true {
							wrapper.projector = dense
						}
						return wrapper, nil

					} else {
						return nil, err
					}

				} else {

					wrapper.inputCount = obs_count
					wrapper.outputCount = action_count
					return wrapper, nil

				}

			} else {
				return nil, fmt.Errorf("memorytask.NewController: Bypass dropout must be within [0, 1)")
			}
		} else {
			return nil, fmt.Errorf("memorytask.NewController: Action count must be at least 1, got %d", action_count)
		}
	} else {
		return nil, fmt.Errorf("memorytask.NewController: Observation count must be at least 1, got %d", obs_count)
	}

}

// Mode returns the wiring mode.
func (c *Controller) Mode() Mode { return c.mode }

// InputCount returns the number of network inputs (excluding the NEAT bias).
func (c *Controller) InputCount() int { return c.inputCount }

// OutputCount returns the number of network outputs.
func (c *Controller) OutputCount() int { return c.outputCount }

// ActionCount returns the number of action outputs.
func (c *Controller) ActionCount() int { return c.actionCount }

// Layout returns the memory signal layout.
func (c *Controller) Layout() memory.SignalLayout { return c.layout }

// ReadoutSize returns the size of one memory readout.
func (c *Controller) ReadoutSize() int { return c.readSize }

// Projector returns the configured projection layer.
func (c *Controller) Projector() *memory.Projector { return c.projector }

func (c *Controller) public() (*controller.Controller, error) {
	if c.ctrl != nil {

		return c.ctrl, nil
	} else

	// Evaluate runs one episode and returns the chosen action per tick.
	{
		return nil, errors.New("memorytask.Controller: no memory controller for no-memory mode")
	}

}

func (c *Controller) Evaluate(network *neat.Network, observations [][]float64) ([]int, error) {

	if c.mode != ModeNoMemory {

		ctrl, err := c.public()
		if err == nil {

			if network != nil {

				ctrl.Reset()
				actions := make([]int, len(observations))
				for tick, observation := range observations {

					step, err := ctrl.Step(network, observation, false)
					if err == nil {

						actions[tick] = argmax(step.Outputs[:c.actionCount])
					} else {
						return nil, err
					}

				}
				return actions, nil

			} else {
				return nil, errors.New("memorytask.Controller: nil network")
			}
		} else {
			return nil, err
		}

	} else {

		actions, _, _, err := c.runNoMemory(network, observations, false)
		return actions, err

	}

}

// Trace runs one episode and returns actions and memory readouts per tick.
func (c *Controller) Trace(network *neat.Network, observations [][]float64) ([]int, [][]float64, memory.State, error) {

	if c.mode != ModeNoMemory {

		rollout, err := c.TraceRollout(network, observations)
		if err == nil {

			actions := make([]int, len(rollout.Steps))
			readouts := make([][]float64, len(rollout.Steps))
			for tick, step := range rollout.Steps {

				actions[tick] = argmax(step.Outputs[:c.actionCount])
				readouts[tick] = append([]float64(nil), step.Readout...)

			}
			return actions, readouts, rollout.FinalState, nil

		} else {
			return nil, nil, memory.State{}, err
		}

	} else {

		actions, _, _, err := c.runNoMemory(network, observations, true)
		return actions, nil, memory.State{}, err

	}

}

// TraceDetailed runs one episode and records every controller pass, projected
// memory signal, readout and memory state around each unit step.
func (c *Controller) TraceDetailed(network *neat.Network, observations [][]float64) ([]int, []TraceStep, error) {

	if c.mode != ModeNoMemory {

		ctrl, err := c.public()
		if err == nil {

			if network != nil {

				rollout, err := ctrl.Run(network, observations, controller.RunOptions{Capture: true})
				if err == nil {

					actions := make([]int, len(rollout.Steps))
					steps := make([]TraceStep, len(rollout.Steps))
					for tick, step := range rollout.Steps {

						action := argmax(step.Outputs[:c.actionCount])
						actions[tick] = action
						steps[tick] = TraceStep{
							Tick:             tick,
							Observation:      append([]float64(nil), step.Observation...),
							InputsController: append([]float64(nil), step.InputsController...),
							InputsAction:     append([]float64(nil), step.InputsAction...),
							Latent:           append([]float64(nil), step.Latent...),
							Signals:          append([]float64(nil), step.Signals...),
							Readout:          append([]float64(nil), step.Readout...),
							Outputs:          append([]float64(nil), step.Outputs...),
							Action:           action,
							StateBefore:      step.StateBefore,
							StateAfter:       step.StateAfter,
						}

					}
					return actions, steps, nil

				} else {
					return nil, nil, err
				}

			} else {
				return nil, nil, errors.New("memorytask.Controller: nil network")
			}
		} else {
			return nil, nil, err
		}

	} else {

		actions, _, _, err := c.runNoMemory(network, observations, true)
		return actions, nil, err

	}

}

// TraceRollout is the direct escape hatch for callers that want the public
// captured rollout without converting it to TraceStep records.
func (c *Controller) TraceRollout(network *neat.Network, observations [][]float64) (*controller.Rollout, error) {

	ctrl, err := c.public()
	if err == nil {

		if network != nil {

			return ctrl.Run(network, observations, controller.RunOptions{Capture: true})
		} else {
			return nil, errors.New("memorytask.Controller: nil network")
		}
	} else {
		return nil, err
	}

}

func (c *Controller) runNoMemory(network *neat.Network, observations [][]float64, should_capture bool) ([]int, [][]float64, memory.State, error) {

	if network != nil {

		if network.InputCount() == c.inputCount {

			if network.OutputCount() == c.outputCount {

				actions := make([]int, len(observations))
				inputs := make([]float64, c.obsCount)
				outputs := make([]float64, c.actionCount)
				for tick, observation := range observations {
					if len(observation) >= c.obsCount {

						copy(inputs, observation[:c.obsCount])
						if err := network.Activate(inputs, outputs); err == nil {

							actions[tick] = argmax(outputs)
						} else {
							return nil, nil, memory.State{}, err
						}

					} else {
						return nil, nil, memory.State{}, fmt.Errorf("memorytask.Controller: Observation %d has %d values, want %d", tick, len(observation), c.obsCount)
					}

				}
				return actions, nil, memory.State{}, nil

			} else {
				return nil, nil, memory.State{}, fmt.Errorf("memorytask.Controller: Network has %d outputs, want %d", network.OutputCount(), c.outputCount)
			}
		} else {
			return nil, nil, memory.State{}, fmt.Errorf("memorytask.Controller: Network has %d inputs, want %d", network.InputCount(), c.inputCount)
		}
	} else {
		return nil, nil, memory.State{}, errors.New("memorytask.Controller: nil network")
	}

}
