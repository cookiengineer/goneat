package memorytask

import "github.com/cookiengineer/goneat/engine/backprop"
import "github.com/cookiengineer/goneat/engine/memory"
import "github.com/cookiengineer/goneat/engine/neat"
import "github.com/cookiengineer/goneat/engine/random"
import "errors"
import "fmt"
import "math"

// SequenceTrainer performs truncated/full BPTT through the faithful controller
// wiring: NEAT controller network (pass 1), projector/layer norm, memory unit,
// and the same NEAT network's action pass (pass 2). It updates NEAT genome
// connection weights and projector parameters.
type SequenceTrainer struct {
	Controller         *Controller
	Genome             *neat.Genome
	Network            *neat.Network
	Graph              *backprop.Graph
	NeatTrainer        *backprop.Trainer
	ProjectorOptimizer backprop.Optimizer
	ParameterRange     float64
	// TrainProjector controls whether ApplyGradients updates projector
	// parameters. Keep false when the projector is shared or evolved
	// separately and gradients should only flow through it to the controller.
	TrainProjector bool
}

type trainTick struct {
	inputsA      []float64
	inputsB      []float64
	latent       []float64
	dropped      []float64
	dropMask     []bool
	signals      []float64
	readout      []float64
	actionLogits []float64
	cache        *memory.StepCache
}

// NewSequenceTrainer creates a trainer for a fixed topology controller.
func NewSequenceTrainer(controller *Controller, genome *neat.Genome, neat_trainer *backprop.Trainer, projector_optimizer backprop.Optimizer) (*SequenceTrainer, error) {

	if controller == nil {
		return nil, errors.New("memorytask.NewSequenceTrainer: nil controller")
	}
	if controller.mode != ModeMemory {
		return nil, fmt.Errorf("memorytask.NewSequenceTrainer: unsupported mode %s", controller.mode)
	}
	if genome == nil {
		return nil, errors.New("memorytask.NewSequenceTrainer: nil genome")
	}
	network, err := neat.NewNetwork(genome)
	if err != nil {
		return nil, err
	}
	if network.InputCount() != controller.InputCount() || network.OutputCount() != controller.OutputCount() {
		return nil, fmt.Errorf("memorytask.NewSequenceTrainer: genome topology does not match controller")
	}
	if neat_trainer == nil {
		neat_trainer = backprop.NewTrainer(backprop.NewSGD(0.05, 0.9), 4)
	}
	if projector_optimizer == nil {
		projector_optimizer = backprop.NewSGD(0.05, 0.9)
	}
	return &SequenceTrainer{
		Controller:         controller,
		Genome:             genome,
		Network:            network,
		Graph:              backprop.NewGraph(network),
		NeatTrainer:        neat_trainer,
		ProjectorOptimizer: projector_optimizer,
		ParameterRange:     10,
		TrainProjector:     true,
	}, nil

}

// Loss evaluates the average cross-entropy loss without updating parameters.
// targets has one entry per tick; entries < 0 mean no supervised action.
func (t *SequenceTrainer) Loss(observations [][]float64, targets []int) (float64, error) {
	_, loss, err := t.forwardEpisode(observations, targets, false)
	return loss, err
}

// ComputeGradients runs forward and BPTT and fills Graph/Projector gradients
// without applying them.
func (t *SequenceTrainer) ComputeGradients(observations [][]float64, targets []int) (float64, error) {

	ticks, loss, err := t.forwardEpisode(observations, targets, true)
	if err != nil {
		return 0, err
	}

	t.Graph.ZeroGradients()
	t.Controller.projector.ZeroGradients()

	controller := t.Controller
	slots := controller.unit.Options().MemoryLength
	width := controller.unit.Options().MemoryWidth
	heads := controller.unit.Options().ReadHeads

	zeroState := func() memory.State {
		return memory.State{
			Memory:         make([]float64, slots*width),
			Usage:          make([]float64, slots),
			WriteWeighting: make([]float64, slots),
			ReadWeighting:  make([]float64, heads*slots),
		}
	}

	dStateNext := zeroState()
	carryRead := make([]float64, controller.readSize)
	carryLatent := make([]float64, controller.latentCount)

	cell_offset := controller.obsCount
	current_read_offset := cell_offset + controller.cellSize
	current_latent_offset := current_read_offset + controller.readSize

	dLoss := make([][]float64, len(ticks))
	supervised := 0
	for _, target := range targets {
		if target >= 0 {
			supervised++
		}
	}
	if supervised == 0 {
		return 0, errors.New("memorytask.SequenceTrainer: no supervised targets")
	}
	for tick := range ticks {
		target := targets[tick]
		if target < 0 {
			continue
		}
		if target >= controller.actionCount {
			return 0, fmt.Errorf("memorytask.SequenceTrainer: target %d out of range", target)
		}
		grad := make([]float64, controller.actionCount)
		crossEntropyGradient(ticks[tick].actionLogits, target, grad)
		scale := 1 / float64(supervised)
		for i := range grad {
			grad[i] *= scale
		}
		dLoss[tick] = append([]float64(nil), grad...)
	}

	for tick_index := len(ticks) - 1; tick_index >= 0; tick_index-- {

		tick := ticks[tick_index]

		// Pass 2: action output gradient.
		dy := make([]float64, controller.outputCount)
		if len(dLoss[tick_index]) > 0 {
			copy(dy, dLoss[tick_index])
		}
		if _, err := t.Graph.Forward(tick.inputsB); err != nil {
			return 0, err
		}
		t.Graph.AccumulateOutputGradient(dy)
		dB := t.Graph.InputGradients()

		dPrevCellPass2 := dB[cell_offset : cell_offset+controller.cellSize]
		dReadoutDirect := dB[current_read_offset : current_read_offset+controller.readSize]
		dLatentPass2 := dB[current_latent_offset : current_latent_offset+controller.latentCount]

		dReadout := make([]float64, controller.readSize)
		for i := range dReadout {
			dReadout[i] = dReadoutDirect[i] + carryRead[i]
		}
		dSignals := make([]float64, controller.layout.Count)
		dPrevState := zeroState()
		if err := controller.unit.StepBackward(tick.cache, dReadout, &dStateNext, &dPrevState, dSignals); err != nil {
			return 0, err
		}
		dStateNext = dPrevState

		dLatentProj := make([]float64, controller.latentCount)
		if err := controller.projector.Backward(tick.latent, dSignals, dLatentProj); err != nil {
			return 0, err
		}

		dDropped := make([]float64, controller.latentCount)
		for i := range dDropped {
			dDropped[i] = dLatentPass2[i] + carryLatent[i]
		}
		dLatent := make([]float64, controller.latentCount)
		if controller.dropoutRate > 0 {
			keep := 1 - controller.dropoutRate
			for i := range dLatent {
				dLatent[i] = dLatentProj[i]
				if tick.dropMask[i] == true {
					dLatent[i] += dDropped[i] / keep
				}
			}
		} else {
			for i := range dLatent {
				dLatent[i] = dLatentProj[i] + dDropped[i]
			}
		}

		// Pass 1: latent output gradient.
		dh := make([]float64, controller.outputCount)
		copy(dh[controller.actionCount:], dLatent)
		if _, err := t.Graph.Forward(tick.inputsA); err != nil {
			return 0, err
		}
		t.Graph.AccumulateOutputGradient(dh)
		dA := t.Graph.InputGradients()

		for i := 0; i < controller.readSize; i++ {
			carryRead[i] = dA[cell_offset+i] + dPrevCellPass2[i]
		}
		for i := 0; i < controller.latentCount; i++ {
			carryLatent[i] = dA[cell_offset+controller.readSize+i] + dPrevCellPass2[controller.readSize+i]
		}

	}

	return loss, nil

}

// ApplyGradients applies the latest Graph and Projector gradients.
func (t *SequenceTrainer) ApplyGradients() error {

	controller := t.Controller
	projector := controller.projector
	range_value := t.ParameterRange

	apply := func(key int, parameter, gradient float64) float64 {
		updated := t.ProjectorOptimizer.Update(key, parameter, gradient)
		if math.IsNaN(updated) || math.IsInf(updated, 0) {
			return parameter
		}
		if range_value > 0 {
			if updated > range_value {
				updated = range_value
			} else if updated < -range_value {
				updated = -range_value
			}
		}
		return updated
	}

	if t.TrainProjector == true {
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
	}

	t.NeatTrainer.ApplyGradients(t.Genome, t.Graph.WeightGradients())
	return nil

}

// TrainEpisode computes BPTT gradients and applies them, returning the loss.
func (t *SequenceTrainer) TrainEpisode(observations [][]float64, targets []int) (float64, error) {

	loss, err := t.ComputeGradients(observations, targets)
	if err != nil {
		return 0, err
	}
	if err := t.ApplyGradients(); err != nil {
		return 0, err
	}
	return loss, nil

}

func (t *SequenceTrainer) forwardEpisode(observations [][]float64, targets []int, capture bool) ([]*trainTick, float64, error) {

	controller := t.Controller
	if len(targets) != len(observations) {
		return nil, 0, fmt.Errorf("memorytask.SequenceTrainer: %d targets for %d observations", len(targets), len(observations))
	}
	if capture == false {
		targets = append([]int(nil), targets...)
	}

	ticks := make([]*trainTick, len(observations))
	state := controller.unit.NewState()
	prevCell := make([]float64, controller.cellSize)
	nextCell := make([]float64, controller.cellSize)
	readout := make([]float64, controller.readSize)
	signals := make([]float64, controller.layout.Count)
	outputs := make([]float64, controller.outputCount)
	inputs := make([]float64, controller.inputCount)
	latent := make([]float64, controller.latentCount)
	dropped := make([]float64, controller.latentCount)

	dropout_rng := random.New(controller.dropoutSeed + int64(controller.dropoutCounter))
	controller.dropoutCounter++

	cell_offset := controller.obsCount
	current_read_offset := cell_offset + controller.cellSize
	current_latent_offset := current_read_offset + controller.readSize

	total_loss := 0.0
	supervised := 0

	for tick_index, observation := range observations {

		if len(observation) < controller.obsCount {
			return nil, 0, fmt.Errorf("memorytask.SequenceTrainer: observation %d too short", tick_index)
		}

		// First pass.
		copy(inputs, observation[:controller.obsCount])
		copy(inputs[cell_offset:cell_offset+controller.cellSize], prevCell)
		for i := current_read_offset; i < controller.inputCount; i++ {
			inputs[i] = 0
		}
		inputsA := append([]float64(nil), inputs...)
		if err := t.Network.Activate(inputs, outputs); err != nil {
			return nil, 0, err
		}
		copy(latent, outputs[controller.actionCount:])
		if err := controller.projector.Apply(latent, signals); err != nil {
			return nil, 0, err
		}
		for i := range readout {
			readout[i] = 0
		}
		cache, err := controller.unit.StepCached(&state, signals, readout)
		if err != nil {
			return nil, 0, err
		}

		var mask []bool
		if controller.dropoutRate > 0 {
			keep := 1 - controller.dropoutRate
			mask = make([]bool, controller.latentCount)
			for i := range dropped {
				if dropout_rng.Float64() < controller.dropoutRate {
					dropped[i] = 0
					mask[i] = false
				} else {
					dropped[i] = latent[i] / keep
					mask[i] = true
				}
			}
		} else {
			copy(dropped, latent)
		}
		copy(nextCell[:controller.readSize], readout)
		copy(nextCell[controller.readSize:], dropped)

		// Second pass: observation + previous cell + current read + current latent.
		copy(inputs, observation[:controller.obsCount])
		copy(inputs[cell_offset:cell_offset+controller.cellSize], prevCell)
		copy(inputs[current_read_offset:current_read_offset+controller.readSize], readout)
		copy(inputs[current_latent_offset:current_latent_offset+controller.latentCount], dropped)
		inputsB := append([]float64(nil), inputs...)
		if err := t.Network.Activate(inputs, outputs); err != nil {
			return nil, 0, err
		}
		action_logits := append([]float64(nil), outputs[:controller.actionCount]...)

		copy(prevCell, nextCell)

		if tick_index < len(targets) && targets[tick_index] >= 0 {
			target := targets[tick_index]
			if target >= controller.actionCount {
				return nil, 0, fmt.Errorf("memorytask.SequenceTrainer: target %d out of range", target)
			}
			total_loss += crossEntropyLoss(action_logits, target)
			supervised++
		}

		if capture == true {
			ticks[tick_index] = &trainTick{
				inputsA:      inputsA,
				inputsB:      inputsB,
				latent:       append([]float64(nil), latent...),
				dropped:      append([]float64(nil), dropped...),
				dropMask:     mask,
				signals:      append([]float64(nil), signals...),
				readout:      append([]float64(nil), readout...),
				actionLogits: action_logits,
				cache:        cache,
			}
		}

	}

	if supervised == 0 {
		return nil, 0, errors.New("memorytask.SequenceTrainer: no supervised targets")
	}
	return ticks, total_loss / float64(supervised), nil

}

func crossEntropyLoss(logits []float64, target int) float64 {

	max_value := logits[0]
	for i := 1; i < len(logits); i++ {
		if logits[i] > max_value {
			max_value = logits[i]
		}
	}
	sum := 0.0
	for _, value := range logits {
		sum += math.Exp(value - max_value)
	}
	return -(logits[target] - max_value - math.Log(sum))

}

func crossEntropyGradient(logits []float64, target int, gradient []float64) {

	max_value := logits[0]
	for i := 1; i < len(logits); i++ {
		if logits[i] > max_value {
			max_value = logits[i]
		}
	}
	sum := 0.0
	for i, value := range logits {
		gradient[i] = math.Exp(value - max_value)
		sum += gradient[i]
	}
	for i := range gradient {
		gradient[i] /= sum
	}
	gradient[target] -= 1

}
