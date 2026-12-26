// Package controller wires an external memory unit into a two-pass recurrent
// controller. It is policy-agnostic: any value with Activate and matching
// dimensions can drive it. The two passes mirror ADNC's controller wiring:
// the first pass produces latent memory signals, and the second pass consumes
// the current memory readout and latent feedback before producing outputs.
package controller

import (
	"errors"
	"fmt"

	"github.com/cookiengineer/goneat/engine/memory"
	"github.com/cookiengineer/goneat/engine/random"
)

// TrainableProjection is a projection that can apply its accumulated
// gradients (for example a CPPN-backed projector).
type TrainableProjection interface {
	memory.Projection
	ApplyProjectionGradients() error
}

// Policy is the stateless activation surface used by the controller.
// neat.Network satisfies it directly.
type Policy interface {
	InputCount() int
	OutputCount() int
	Activate(inputs []float64, outputs []float64) error
}

// Config controls controller dimensions, memory wiring and dropout.
type Config struct {
	// ObservationCount is the number of external observation values per tick.
	ObservationCount int
	// ActionCount is the number of primary outputs produced by the policy.
	// Remaining policy outputs are latent projection inputs.
	ActionCount int
	// Memory configures the external memory unit.
	Memory memory.Options
	// Projection maps latent outputs to memory signals. Nil creates an
	// identity projector with LayerNorm applied according to LayerNorm.
	Projection memory.Projection
	// LayerNorm applies layer normalization to the default identity projector.
	LayerNorm bool
	// Feedback enables recurrent cell, readout and latent feedback into the
	// policy. Disable it for feed-forward ablations.
	Feedback bool
	// BypassDropout is the probability of dropping a latent value on the
	// bypass/feedback path. Zero disables dropout.
	BypassDropout float64
	// DropoutSeed makes bypass dropout reproducible across runs.
	DropoutSeed int64
}

// RunOptions controls rollout recording.
type RunOptions struct {
	// Capture retains every tick, including forward caches for BPTT.
	Capture bool
}

// Step is one controller tick. Forward-only calls populate Outputs and
// Readout; captured calls populate every field.
type Step struct {
	Tick             int
	Observation      []float64
	InputsController []float64
	InputsAction     []float64
	Latent           []float64
	DroppedLatent    []float64
	DropMask         []bool
	Signals          []float64
	Readout          []float64
	Outputs          []float64
	Cache            *memory.StepCache
	StateBefore      memory.State
	StateAfter       memory.State
}

// Rollout is one complete episode. Steps are populated only when RunOptions
// requested capture.
type Rollout struct {
	Steps      []Step
	FinalState memory.State
}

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

	if config.ObservationCount < 1 {
		return nil, fmt.Errorf("memory.controller.New: observation count must be at least 1, got %d", config.ObservationCount)
	}
	if config.ActionCount < 1 {
		return nil, fmt.Errorf("memory.controller.New: action count must be at least 1, got %d", config.ActionCount)
	}
	if config.BypassDropout < 0 || config.BypassDropout >= 1 {
		return nil, errors.New("memory.controller.New: bypass dropout must be within [0, 1)")
	}

	unit, err := memory.New(config.Memory)
	if err != nil {
		return nil, err
	}
	layout := unit.Layout()
	projection := config.Projection
	if projection == nil {
		projection, err = memory.NewIdentityProjector(layout.Count, memory.ProjectorOptions{LayerNorm: config.LayerNorm})
		if err != nil {
			return nil, err
		}
	}
	if projection.LatentSize() < 1 || projection.SignalSize() < 1 {
		return nil, fmt.Errorf("memory.controller.New: invalid projection dimensions %d -> %d", projection.LatentSize(), projection.SignalSize())
	}
	if projection.SignalSize() != layout.Count {
		return nil, fmt.Errorf("memory.controller.New: projector outputs %d signals, need %d", projection.SignalSize(), layout.Count)
	}

	readSize := unit.ReadoutSize()
	latentSize := projection.LatentSize()
	cellSize := readSize + latentSize
	controller := &Controller{
		config:      config,
		unit:        unit,
		layout:      layout,
		projection:  projection,
		readSize:    readSize,
		latentSize:  latentSize,
		cellSize:    cellSize,
		inputCount:  config.ObservationCount + cellSize + readSize + latentSize,
		outputCount: config.ActionCount + latentSize,
		inputs:      make([]float64, config.ObservationCount+cellSize+readSize+latentSize),
		outputs:     make([]float64, config.ActionCount+latentSize),
		readout:     make([]float64, readSize),
		signals:     make([]float64, layout.Count),
		latent:      make([]float64, latentSize),
		dropped:     make([]float64, latentSize),
		prevCell:    make([]float64, cellSize),
		nextCell:    make([]float64, cellSize),
	}
	controller.Reset()
	return controller, nil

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

	if err := c.validatePolicy(policy); err != nil {
		return nil, err
	}
	c.Reset()
	rollout := &Rollout{}
	if options.Capture == true {
		rollout.Steps = make([]Step, 0, len(observations))
	}
	for tick, observation := range observations {
		step, err := c.step(policy, observation, tick, options.Capture)
		if err != nil {
			return nil, err
		}
		if options.Capture == true {
			rollout.Steps = append(rollout.Steps, step)
		}
	}
	rollout.FinalState = c.state.Clone()
	return rollout, nil

}

// Step advances an already-reset controller by one tick. Use Reset before a
// sequence of calls. When capture is true the returned step includes a forward
// cache suitable for StepBackward.
func (c *Controller) Step(policy Policy, observation []float64, capture bool) (Step, error) {

	if err := c.validatePolicy(policy); err != nil {
		return Step{}, err
	}
	return c.step(policy, observation, -1, capture)

}

func (c *Controller) validatePolicy(policy Policy) error {

	if policy == nil {
		return errors.New("memory.controller: nil policy")
	}
	if policy.InputCount() != c.inputCount {
		return fmt.Errorf("memory.controller: policy has %d inputs, want %d", policy.InputCount(), c.inputCount)
	}
	if policy.OutputCount() != c.outputCount {
		return fmt.Errorf("memory.controller: policy has %d outputs, want %d", policy.OutputCount(), c.outputCount)
	}
	return nil

}

func (c *Controller) step(policy Policy, observation []float64, tick int, capture bool) (Step, error) {

	if len(observation) < c.config.ObservationCount {
		return Step{}, fmt.Errorf("memory.controller: observation has %d values, want %d", len(observation), c.config.ObservationCount)
	}
	observationCount := c.config.ObservationCount
	cellOffset := observationCount
	currentReadOffset := cellOffset + c.cellSize
	currentLatentOffset := currentReadOffset + c.readSize

	var stateBefore memory.State
	if capture == true {
		stateBefore = c.state.Clone()
	}

	// First pass: observation and previous cell output produce latent
	// controls for the memory projection.
	copy(c.inputs, observation[:observationCount])
	if c.config.Feedback == true {
		copy(c.inputs[cellOffset:], c.prevCell)
		for i := cellOffset + c.cellSize; i < c.inputCount; i++ {
			c.inputs[i] = 0
		}
	} else {
		for i := cellOffset; i < c.inputCount; i++ {
			c.inputs[i] = 0
		}
	}
	var inputsA []float64
	if capture == true {
		inputsA = append([]float64(nil), c.inputs...)
	}
	if err := policy.Activate(c.inputs, c.outputs); err != nil {
		return Step{}, err
	}
	copy(c.latent, c.outputs[c.config.ActionCount:])
	if err := c.projection.Apply(c.latent, c.signals); err != nil {
		return Step{}, err
	}
	for i := range c.readout {
		c.readout[i] = 0
	}
	var cache *memory.StepCache
	if capture == true {
		cached, err := c.unit.StepCached(&c.state, c.signals, c.readout)
		if err != nil {
			return Step{}, err
		}
		cache = cached
	} else if err := c.unit.Step(&c.state, c.signals, c.readout); err != nil {
		return Step{}, err
	}

	var mask []bool
	if c.config.BypassDropout > 0 {
		keep := 1 - c.config.BypassDropout
		if capture == true {
			mask = make([]bool, c.latentSize)
		}
		for i := range c.dropped {
			if c.rng.Float64() < c.config.BypassDropout {
				c.dropped[i] = 0
			} else {
				c.dropped[i] = c.latent[i] / keep
				if capture == true {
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
	copy(c.inputs, observation[:observationCount])
	if c.config.Feedback == true {
		copy(c.inputs[cellOffset:cellOffset+c.cellSize], c.prevCell)
		copy(c.inputs[currentReadOffset:currentReadOffset+c.readSize], c.readout)
		copy(c.inputs[currentLatentOffset:currentLatentOffset+c.latentSize], c.dropped)
	} else {
		for i := cellOffset; i < c.inputCount; i++ {
			c.inputs[i] = 0
		}
	}
	var inputsB []float64
	if capture == true {
		inputsB = append([]float64(nil), c.inputs...)
	}
	if err := policy.Activate(c.inputs, c.outputs); err != nil {
		return Step{}, err
	}
	if c.config.Feedback == true {
		copy(c.prevCell, c.nextCell)
	}

	step := Step{
		Tick:    tick,
		Outputs: append([]float64(nil), c.outputs...),
		Readout: append([]float64(nil), c.readout...),
	}
	if capture == true {
		step.Observation = append([]float64(nil), observation[:observationCount]...)
		step.InputsController = inputsA
		step.InputsAction = inputsB
		step.Latent = append([]float64(nil), c.latent...)
		step.DroppedLatent = append([]float64(nil), c.dropped...)
		step.DropMask = mask
		step.Signals = append([]float64(nil), c.signals...)
		step.Cache = cache
		step.StateBefore = stateBefore
		step.StateAfter = c.state.Clone()
	}
	return step, nil

}
