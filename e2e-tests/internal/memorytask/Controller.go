// Package memorytask contains the task-specific wiring and scoring helpers
// shared by the memory end-to-end scenarios. Reusable controller, projection
// and BPTT machinery lives in public engine/memory packages.
package memorytask

import (
	"errors"
	"fmt"

	"github.com/cookiengineer/goneat/engine/memory"
	"github.com/cookiengineer/goneat/engine/memory/controller"
	"github.com/cookiengineer/goneat/engine/neat"
)

// Mode selects the controller/memory wiring for a comparison run.
type Mode int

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

// String returns a readable mode name.
func (m Mode) String() string {

	switch m {
	case ModeMemory:
		return "memory"
	case ModeNoMemory:
		return "no-memory"
	case ModeNoRead:
		return "no-read"
	case ModeNoWrite:
		return "no-write"
	default:
		return "unknown"
	}

}

// ControllerConfig configures a controller rollout.
type ControllerConfig struct {
	Mode   Mode
	Memory memory.Options
	// Projector maps the controller latent vector to memory control signals.
	// Nil creates an identity projector over the memory signal layout.
	Projector *memory.Projector
	// Projection is the general projection contract (dense or generated).
	// When set it takes precedence over Projector.
	Projection memory.Projection
	// LayerNorm applies ADNC-style normalization to the default identity
	// projector when no explicit Projector is supplied.
	LayerNorm bool
	// BypassDropout is the probability of dropping a controller latent value
	// on the memory bypass path during training. Zero disables dropout.
	BypassDropout float64
	// DropoutSeed makes bypass dropout reproducible.
	DropoutSeed int64
}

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

// NewController creates a controller with a direct identity projection.
func NewController(obsCount, actionCount int, options memory.Options, mode Mode) (*Controller, error) {
	return NewControllerWithConfig(obsCount, actionCount, ControllerConfig{Mode: mode, Memory: options})
}

// NewControllerWithConfig validates dimensions and creates the rollout helper.
func NewControllerWithConfig(obsCount, actionCount int, config ControllerConfig) (*Controller, error) {

	if obsCount < 1 {
		return nil, fmt.Errorf("memorytask.NewController: observation count must be at least 1, got %d", obsCount)
	}
	if actionCount < 1 {
		return nil, fmt.Errorf("memorytask.NewController: action count must be at least 1, got %d", actionCount)
	}
	if config.BypassDropout < 0 || config.BypassDropout >= 1 {
		return nil, fmt.Errorf("memorytask.NewController: bypass dropout must be within [0, 1)")
	}

	wrapper := &Controller{
		mode:        config.Mode,
		obsCount:    obsCount,
		actionCount: actionCount,
	}
	if config.Mode == ModeNoMemory {
		wrapper.inputCount = obsCount
		wrapper.outputCount = actionCount
		return wrapper, nil
	}

	projection := config.Projection
	if projection == nil && config.Projector != nil {
		projection = config.Projector
	}
	if config.Mode == ModeNoWrite {
		if projection == nil {
			unit, err := memory.New(config.Memory)
			if err != nil {
				return nil, err
			}
			identity, err := memory.NewIdentityProjector(unit.Layout().Count, memory.ProjectorOptions{LayerNorm: config.LayerNorm})
			if err != nil {
				return nil, err
			}
			projection = identity
		}
		layout := memory.SignalLayout{}
		unit, err := memory.New(config.Memory)
		if err != nil {
			return nil, err
		}
		layout = unit.Layout()
		projection = &noWriteProjection{inner: projection, gate: layout.WriteGate}
	}

	ctrl, err := controller.New(controller.Config{
		ObservationCount: obsCount,
		ActionCount:      actionCount,
		Memory:           config.Memory,
		Projection:       projection,
		LayerNorm:        config.LayerNorm,
		Feedback:         config.Mode == ModeMemory,
		BypassDropout:    config.BypassDropout,
		DropoutSeed:      config.DropoutSeed,
	})
	if err != nil {
		return nil, err
	}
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
	if c.ctrl == nil {
		return nil, errors.New("memorytask.Controller: no memory controller for no-memory mode")
	}
	return c.ctrl, nil
}

// Evaluate runs one episode and returns the chosen action per tick.
func (c *Controller) Evaluate(network *neat.Network, observations [][]float64) ([]int, error) {

	if c.mode == ModeNoMemory {
		actions, _, _, err := c.runNoMemory(network, observations, false)
		return actions, err
	}
	ctrl, err := c.public()
	if err != nil {
		return nil, err
	}
	if network == nil {
		return nil, errors.New("memorytask.Controller: nil network")
	}
	ctrl.Reset()
	actions := make([]int, len(observations))
	for tick, observation := range observations {
		step, err := ctrl.Step(network, observation, false)
		if err != nil {
			return nil, err
		}
		actions[tick] = argmax(step.Outputs[:c.actionCount])
	}
	return actions, nil

}

// Trace runs one episode and returns actions and memory readouts per tick.
func (c *Controller) Trace(network *neat.Network, observations [][]float64) ([]int, [][]float64, memory.State, error) {

	if c.mode == ModeNoMemory {
		actions, _, _, err := c.runNoMemory(network, observations, true)
		return actions, nil, memory.State{}, err
	}
	rollout, err := c.TraceRollout(network, observations)
	if err != nil {
		return nil, nil, memory.State{}, err
	}
	actions := make([]int, len(rollout.Steps))
	readouts := make([][]float64, len(rollout.Steps))
	for tick, step := range rollout.Steps {
		actions[tick] = argmax(step.Outputs[:c.actionCount])
		readouts[tick] = append([]float64(nil), step.Readout...)
	}
	return actions, readouts, rollout.FinalState, nil

}

// TraceDetailed runs one episode and records every controller pass, projected
// memory signal, readout and memory state around each unit step.
func (c *Controller) TraceDetailed(network *neat.Network, observations [][]float64) ([]int, []TraceStep, error) {

	if c.mode == ModeNoMemory {
		actions, _, _, err := c.runNoMemory(network, observations, true)
		return actions, nil, err
	}
	ctrl, err := c.public()
	if err != nil {
		return nil, nil, err
	}
	if network == nil {
		return nil, nil, errors.New("memorytask.Controller: nil network")
	}
	rollout, err := ctrl.Run(network, observations, controller.RunOptions{Capture: true})
	if err != nil {
		return nil, nil, err
	}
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

}

// TraceRollout is the direct escape hatch for callers that want the public
// captured rollout without converting it to TraceStep records.
func (c *Controller) TraceRollout(network *neat.Network, observations [][]float64) (*controller.Rollout, error) {

	ctrl, err := c.public()
	if err != nil {
		return nil, err
	}
	if network == nil {
		return nil, errors.New("memorytask.Controller: nil network")
	}
	return ctrl.Run(network, observations, controller.RunOptions{Capture: true})

}

func (c *Controller) runNoMemory(network *neat.Network, observations [][]float64, capture bool) ([]int, [][]float64, memory.State, error) {

	if network == nil {
		return nil, nil, memory.State{}, errors.New("memorytask.Controller: nil network")
	}
	if network.InputCount() != c.inputCount {
		return nil, nil, memory.State{}, fmt.Errorf("memorytask.Controller: network has %d inputs, want %d", network.InputCount(), c.inputCount)
	}
	if network.OutputCount() != c.outputCount {
		return nil, nil, memory.State{}, fmt.Errorf("memorytask.Controller: network has %d outputs, want %d", network.OutputCount(), c.outputCount)
	}
	actions := make([]int, len(observations))
	inputs := make([]float64, c.obsCount)
	outputs := make([]float64, c.actionCount)
	for tick, observation := range observations {
		if len(observation) < c.obsCount {
			return nil, nil, memory.State{}, fmt.Errorf("memorytask.Controller: observation %d has %d values, want %d", tick, len(observation), c.obsCount)
		}
		copy(inputs, observation[:c.obsCount])
		if err := network.Activate(inputs, outputs); err != nil {
			return nil, nil, memory.State{}, err
		}
		actions[tick] = argmax(outputs)
	}
	return actions, nil, memory.State{}, nil

}

type noWriteProjection struct {
	inner memory.Projection
	gate  int
}

func (p *noWriteProjection) LatentSize() int { return p.inner.LatentSize() }
func (p *noWriteProjection) SignalSize() int { return p.inner.SignalSize() }
func (p *noWriteProjection) ZeroGradients()  { p.inner.ZeroGradients() }
func (p *noWriteProjection) Apply(latent []float64, signals []float64) error {
	if err := p.inner.Apply(latent, signals); err != nil {
		return err
	}
	signals[p.gate] = -1000
	return nil
}
func (p *noWriteProjection) Backward(latent []float64, dSignals []float64, dLatent []float64) error {
	return p.inner.Backward(latent, dSignals, dLatent)
}

func argmax(values []float64) int {

	best := 0
	for i := 1; i < len(values); i++ {
		if values[i] > values[best] {
			best = i
		}
	}
	return best

}
