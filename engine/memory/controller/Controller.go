// Package controller wires an external memory unit into a two-pass recurrent
// controller. It is policy-agnostic: any value with Activate and matching
// dimensions can drive it. The two passes mirror ADNC's controller wiring:
// the first pass produces latent memory signals, and the second pass consumes
// the current memory readout and latent feedback before producing outputs.
package controller

import "github.com/cookiengineer/goneat/engine/memory"
import "github.com/cookiengineer/goneat/engine/random"
import "errors"
import "fmt"

// Controller owns the reusable wiring and scratch buffers for one memory
// controller. It is not safe for concurrent rollouts.
type Controller struct {
	config      Config
	unit        *memory.Unit
	layout      memory.SignalLayout
	projection  memory.Projection
	readSize    int
	latentSize  int
	cellSize    int
	inputCount  int
	outputCount int

	inputs       []float64
	outputs      []float64
	readout      []float64
	signals      []float64
	latent       []float64
	dropped      []float64
	prevCell     []float64
	nextCell     []float64
	state        memory.State
	rng          *random.Rand
	dropoutCount int
}

// New validates the config and creates a controller.
func New(config Config) (*Controller, error) {

	if config.ObservationCount >= 1 {

		if config.ActionCount >= 1 {

			if config.BypassDropout >= 0 && config.BypassDropout < 1 {

				unit, err := memory.New(config.Memory)
				if err == nil {

					layout := unit.Layout()
					projection := config.Projection
					if projection == nil {

						projection, err = memory.NewIdentityProjector(layout.Count, memory.ProjectorOptions{LayerNorm: config.LayerNorm})
						if err != nil {
							return nil, err
						}

					}
					if projection.LatentSize() >= 1 && projection.SignalSize() >= 1 {

						if projection.SignalSize() == layout.Count {

							read_size := unit.ReadoutSize()
							latent_size := projection.LatentSize()
							cell_size := read_size + latent_size
							controller := &Controller{
								config:      config,
								unit:        unit,
								layout:      layout,
								projection:  projection,
								readSize:    read_size,
								latentSize:  latent_size,
								cellSize:    cell_size,
								inputCount:  config.ObservationCount + cell_size + read_size + latent_size,
								outputCount: config.ActionCount + latent_size,
								inputs:      make([]float64, config.ObservationCount+cell_size+read_size+latent_size),
								outputs:     make([]float64, config.ActionCount+latent_size),
								readout:     make([]float64, read_size),
								signals:     make([]float64, layout.Count),
								latent:      make([]float64, latent_size),
								dropped:     make([]float64, latent_size),
								prevCell:    make([]float64, cell_size),
								nextCell:    make([]float64, cell_size),
							}
							controller.Reset()
							return controller, nil

						} else {
							return nil, fmt.Errorf("memory.controller.New: Projector outputs %d signals, need %d", projection.SignalSize(), layout.Count)
						}
					} else {
						return nil, fmt.Errorf("memory.controller.New: Invalid projection dimensions %d -> %d", projection.LatentSize(), projection.SignalSize())
					}

				} else {
					return nil, err
				}

			} else {
				return nil, errors.New("memory.controller.New: bypass dropout must be within [0, 1)")
			}
		} else {
			return nil, fmt.Errorf("memory.controller.New: Action count must be at least 1, got %d", config.ActionCount)
		}
	} else {
		return nil, fmt.Errorf("memory.controller.New: Observation count must be at least 1, got %d", config.ObservationCount)
	}

}

// Config returns the immutable controller configuration.
func (c *Controller) Config() Config { return c.config }

// Unit returns the memory unit used by the controller.
func (c *Controller) Unit() *memory.Unit { return c.unit }

// Projection returns the configured signal projection.
func (c *Controller) Projection() memory.Projection { return c.projection }

// Layout returns the memory signal layout.
func (c *Controller) Layout() memory.SignalLayout { return c.layout }

// ObservationCount returns the number of external observation inputs.
func (c *Controller) ObservationCount() int { return c.config.ObservationCount }

// ActionCount returns the number of primary policy outputs.
func (c *Controller) ActionCount() int { return c.config.ActionCount }

// LatentCount returns the number of latent projection inputs.
func (c *Controller) LatentCount() int { return c.latentSize }

// ReadoutSize returns the size of one memory readout.
func (c *Controller) ReadoutSize() int { return c.readSize }

// InputCount returns the controller network input count, excluding the policy
// bias input.
func (c *Controller) InputCount() int { return c.inputCount }

// OutputCount returns the controller network output count.
func (c *Controller) OutputCount() int { return c.outputCount }

// Reset starts a new episode from the memory unit's initial state and resets
// all recurrence buffers.
func (c *Controller) Reset() {

	c.state = c.unit.NewState()
	for i := range c.prevCell {
		c.prevCell[i] = 0
	}
	for i := range c.nextCell {
		c.nextCell[i] = 0
	}
	c.rng = random.New(c.config.DropoutSeed + int64(c.dropoutCount))
	c.dropoutCount++

}

// Run resets the controller and executes one episode. A captured rollout can
// be passed directly to a sequence trainer; a forward-only rollout avoids
// retaining forward caches.
func (c *Controller) Run(policy Policy, observations [][]float64, options RunOptions) (*Rollout, error) {

	if err := c.validatePolicy(policy); err == nil {

		c.Reset()
		rollout := &Rollout{}
		if options.Capture == true {
			rollout.Steps = make([]Step, 0, len(observations))
		}
		for tick, observation := range observations {

			step, err := c.step(policy, observation, tick, options.Capture)
			if err == nil {

				if options.Capture == true {
					rollout.Steps = append(rollout.Steps, step)
				}
			} else {
				return nil, err
			}

		}
		rollout.FinalState = c.state.Clone()
		return rollout, nil

	} else {
		return nil, err
	}

}

// Step advances an already-reset controller by one tick. Use Reset before a
// sequence of calls. When capture is true the returned step includes a forward
// cache suitable for StepBackward.
func (c *Controller) Step(policy Policy, observation []float64, should_capture bool) (Step, error) {

	if err := c.validatePolicy(policy); err == nil {

		return c.step(policy, observation, -1, should_capture)
	} else {
		return Step{}, err
	}

}

func (c *Controller) validatePolicy(policy Policy) error {

	if policy != nil {

		if policy.InputCount() == c.inputCount {

			if policy.OutputCount() == c.outputCount {

				return nil
			} else {
				return fmt.Errorf("Controller.ValidatePolicy: Policy has %d outputs, want %d", policy.OutputCount(), c.outputCount)
			}
		} else {
			return fmt.Errorf("Controller.ValidatePolicy: Policy has %d inputs, want %d", policy.InputCount(), c.inputCount)
		}
	} else {
		return errors.New("memory.controller: nil policy")
	}

}

func (c *Controller) step(policy Policy, observation []float64, tick int, should_capture bool) (Step, error) {

	if len(observation) >= c.config.ObservationCount {

		observation_count := c.config.ObservationCount
		cell_offset := observation_count
		current_read_offset := cell_offset + c.cellSize
		current_latent_offset := current_read_offset + c.readSize

		var state_before memory.State
		if should_capture == true {
			state_before = c.state.Clone()
		}

		// First pass: observation and previous cell output produce latent
		// controls for the memory projection.
		copy(c.inputs, observation[:observation_count])
		if c.config.Feedback == true {

			copy(c.inputs[cell_offset:], c.prevCell)
			for i := cell_offset + c.cellSize; i < c.inputCount; i++ {
				c.inputs[i] = 0
			}

		} else {
			for i := cell_offset; i < c.inputCount; i++ {
				c.inputs[i] = 0
			}
		}
		var inputs_a []float64
		if should_capture == true {
			inputs_a = append([]float64(nil), c.inputs...)
		}
		if err := policy.Activate(c.inputs, c.outputs); err == nil {

			copy(c.latent, c.outputs[c.config.ActionCount:])
			if err := c.projection.Apply(c.latent, c.signals); err == nil {

				for i := range c.readout {
					c.readout[i] = 0
				}
				var cache *memory.StepCache
				if should_capture == true {

					cached, err := c.unit.StepCached(&c.state, c.signals, c.readout)
					if err == nil {

						cache = cached
					} else {
						return Step{}, err
					}

				} else if err := c.unit.Step(&c.state, c.signals, c.readout); err != nil {
					return Step{}, err
				}

				var mask []bool
				if c.config.BypassDropout > 0 {

					keep := 1 - c.config.BypassDropout
					if should_capture == true {
						mask = make([]bool, c.latentSize)
					}
					for i := range c.dropped {
						if c.rng.Float64() < c.config.BypassDropout {
							c.dropped[i] = 0
						} else {

							c.dropped[i] = c.latent[i] / keep
							if should_capture == true {
								mask[i] = true
							}

						}
					}

				} else {
					copy(c.dropped, c.latent)
				}

				if c.config.Feedback == true {

					copy(c.nextCell[:c.readSize], c.readout)
					copy(c.nextCell[c.readSize:], c.dropped)

				}

				// Second pass: observation, previous cell, current readout and current
				// latent drive the outputs on the same tick.
				copy(c.inputs, observation[:observation_count])
				if c.config.Feedback == true {

					copy(c.inputs[cell_offset:cell_offset+c.cellSize], c.prevCell)
					copy(c.inputs[current_read_offset:current_read_offset+c.readSize], c.readout)
					copy(c.inputs[current_latent_offset:current_latent_offset+c.latentSize], c.dropped)

				} else {
					for i := cell_offset; i < c.inputCount; i++ {
						c.inputs[i] = 0
					}
				}
				var inputs_b []float64
				if should_capture == true {
					inputs_b = append([]float64(nil), c.inputs...)
				}
				if err := policy.Activate(c.inputs, c.outputs); err == nil {

					if c.config.Feedback == true {
						copy(c.prevCell, c.nextCell)
					}

					step := Step{
						Tick:    tick,
						Outputs: append([]float64(nil), c.outputs...),
						Readout: append([]float64(nil), c.readout...),
					}
					if should_capture == true {

						step.Observation = append([]float64(nil), observation[:observation_count]...)
						step.InputsController = inputs_a
						step.InputsAction = inputs_b
						step.Latent = append([]float64(nil), c.latent...)
						step.DroppedLatent = append([]float64(nil), c.dropped...)
						step.DropMask = mask
						step.Signals = append([]float64(nil), c.signals...)
						step.Cache = cache
						step.StateBefore = state_before
						step.StateAfter = c.state.Clone()

					}
					return step, nil

				} else {
					return Step{}, err
				}

			} else {
				return Step{}, err
			}

		} else {
			return Step{}, err
		}

	} else {
		return Step{}, fmt.Errorf("Controller.Step: Observation has %d values, want %d", len(observation), c.config.ObservationCount)
	}

}
