// Package memorytask contains shared wiring for the memory-unit examples:
// a NEAT controller with an optional external memory module, rollout
// evaluation helpers and evolution loops.
package memorytask

import "github.com/cookiengineer/goneat/engine/memory"
import "github.com/cookiengineer/goneat/engine/neat"
import "github.com/cookiengineer/goneat/engine/random"
import "errors"
import "fmt"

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
	// LayerNorm applies ADNC-style normalization to the default identity
	// projector when no explicit Projector is supplied.
	LayerNorm bool
	// BypassDropout is the probability of dropping a controller latent value
	// on the memory bypass path during training. Zero disables dropout.
	BypassDropout float64
	// DropoutSeed makes bypass dropout reproducible.
	DropoutSeed int64
}

// Controller owns the memory configuration and knows how to run a feed-forward
// NEAT network across an episode. It stores scratch buffers, so one Controller
// must not be shared across concurrent rollouts.
type Controller struct {
	mode        Mode
	obsCount    int
	actionCount int
	unit        *memory.Unit
	layout      memory.SignalLayout
	projector   *memory.Projector
	readSize    int
	latentCount int
	cellSize    int
	inputCount  int
	outputCount int

	inputs         []float64
	outputs        []float64
	readout        []float64
	signals        []float64
	prevCell       []float64
	nextCell       []float64
	droppedLatent  []float64
	dropoutRate    float64
	dropoutSeed    int64
	dropoutCounter int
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

	controller := &Controller{
		mode:        config.Mode,
		obsCount:    obsCount,
		actionCount: actionCount,
		dropoutRate: config.BypassDropout,
		dropoutSeed: config.DropoutSeed,
	}

	if config.Mode == ModeNoMemory {
		controller.inputCount = obsCount
		controller.outputCount = actionCount
		controller.inputs = make([]float64, obsCount)
		controller.outputs = make([]float64, actionCount)
		return controller, nil
	}

	unit, err := memory.New(config.Memory)
	if err != nil {
		return nil, err
	}
	controller.unit = unit
	controller.layout = unit.Layout()
	controller.readSize = unit.ReadoutSize()

	projector := config.Projector
	if projector == nil {
		projector, err = memory.NewProjector(controller.layout.Count, controller.layout.Count, memory.ProjectorOptions{LayerNorm: config.LayerNorm})
		if err != nil {
			return nil, err
		}
		for i := range projector.Weights {
			projector.Weights[i] = 0
		}
		for i := 0; i < controller.layout.Count; i++ {
			projector.Weights[i*controller.layout.Count+i] = 1
		}
	}
	if projector.OutputCount != controller.layout.Count {
		return nil, fmt.Errorf("memorytask.NewController: projector outputs %d signals, need %d", projector.OutputCount, controller.layout.Count)
	}
	controller.projector = projector
	controller.latentCount = projector.InputCount
	controller.cellSize = controller.readSize + controller.latentCount
	controller.inputCount = obsCount + controller.cellSize + controller.readSize + controller.latentCount
	controller.outputCount = actionCount + controller.latentCount
	controller.inputs = make([]float64, controller.inputCount)
	controller.outputs = make([]float64, controller.outputCount)
	controller.readout = make([]float64, controller.readSize)
	controller.signals = make([]float64, controller.layout.Count)
	controller.prevCell = make([]float64, controller.cellSize)
	controller.nextCell = make([]float64, controller.cellSize)
	controller.droppedLatent = make([]float64, controller.latentCount)
	return controller, nil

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

// Evaluate runs one episode and returns the chosen action per tick.
func (c *Controller) Evaluate(network *neat.Network, observations [][]float64) ([]int, error) {

	actions, _, _, err := c.run(network, observations, false)
	return actions, err

}

// Trace runs one episode and returns actions and memory readouts per tick.
func (c *Controller) Trace(network *neat.Network, observations [][]float64) ([]int, [][]float64, memory.State, error) {
	return c.run(network, observations, true)
}

func (c *Controller) run(network *neat.Network, observations [][]float64, capture bool) ([]int, [][]float64, memory.State, error) {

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
	var readouts [][]float64
	if capture == true {
		readouts = make([][]float64, len(observations))
	}

	if c.mode == ModeNoMemory {

		for tick, observation := range observations {
			if len(observation) < c.obsCount {
				return nil, nil, memory.State{}, fmt.Errorf("memorytask.Controller: observation %d has %d values, want %d", tick, len(observation), c.obsCount)
			}
			copy(c.inputs, observation[:c.obsCount])
			if err := network.Activate(c.inputs, c.outputs); err != nil {
				return nil, nil, memory.State{}, err
			}
			actions[tick] = argmax(c.outputs[:c.actionCount])
		}
		return actions, readouts, memory.State{}, nil

	}

	state := c.unit.NewState()
	for i := range c.prevCell {
		c.prevCell[i] = 0
	}
	feedback := c.mode == ModeMemory
	dropoutRng := random.New(c.dropoutSeed + int64(c.dropoutCounter))
	c.dropoutCounter++

	for tick, observation := range observations {

		if len(observation) < c.obsCount {
			return nil, nil, memory.State{}, fmt.Errorf("memorytask.Controller: observation %d has %d values, want %d", tick, len(observation), c.obsCount)
		}

		cell_offset := c.obsCount
		current_read_offset := cell_offset + c.cellSize
		current_latent_offset := current_read_offset + c.readSize

		// First pass: observation + previous cell output -> latent controls.
		copy(c.inputs, observation[:c.obsCount])
		if feedback == true {
			copy(c.inputs[cell_offset:], c.prevCell)
		} else {
			for i := cell_offset; i < c.inputCount; i++ {
				c.inputs[i] = 0
			}
		}
		for i := current_read_offset; i < c.inputCount; i++ {
			c.inputs[i] = 0
		}
		if err := network.Activate(c.inputs, c.outputs); err != nil {
			return nil, nil, memory.State{}, err
		}
		latent := c.outputs[c.actionCount:]
		if err := c.projector.Apply(latent, c.signals); err != nil {
			return nil, nil, memory.State{}, err
		}
		if c.mode == ModeNoWrite {
			c.signals[c.layout.WriteGate] = -1000
		}
		for i := range c.readout {
			c.readout[i] = 0
		}
		if err := c.unit.Step(&state, c.signals, c.readout); err != nil {
			return nil, nil, memory.State{}, err
		}

		// Bypass dropout applies to the controller latent exposed as the
		// memory cell bypass, never to the signal projection itself.
		if c.dropoutRate > 0 {
			keep := 1 - c.dropoutRate
			for i := range c.droppedLatent {
				if dropoutRng.Float64() < c.dropoutRate {
					c.droppedLatent[i] = 0
				} else {
					c.droppedLatent[i] = latent[i] / keep
				}
			}
		} else {
			copy(c.droppedLatent, latent)
		}

		if feedback == true {
			copy(c.nextCell[:c.readSize], c.readout)
			copy(c.nextCell[c.readSize:], c.droppedLatent)
		}

		// Second pass: observation + previous cell output + current readout +
		// current latent action head, matching ADNC's output layer consuming
		// the current read vector on the same tick.
		copy(c.inputs, observation[:c.obsCount])
		if feedback == true {
			copy(c.inputs[cell_offset:cell_offset+c.cellSize], c.prevCell)
			copy(c.inputs[current_read_offset:current_read_offset+c.readSize], c.readout)
			copy(c.inputs[current_latent_offset:current_latent_offset+c.latentCount], c.droppedLatent)
		} else {
			for i := cell_offset; i < c.inputCount; i++ {
				c.inputs[i] = 0
			}
		}
		if err := network.Activate(c.inputs, c.outputs); err != nil {
			return nil, nil, memory.State{}, err
		}
		actions[tick] = argmax(c.outputs[:c.actionCount])

		if feedback == true {
			copy(c.prevCell, c.nextCell)
		}

		if capture == true {
			readouts[tick] = append([]float64(nil), c.readout...)
		}

	}

	return actions, readouts, state, nil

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
