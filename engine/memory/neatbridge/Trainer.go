// Package neatbridge connects the policy-agnostic memory controller to NEAT
// networks, backprop graphs and sequence BPTT. All forward work is performed by
// controller.Controller so inference and training share exactly one tick
// implementation.
package neatbridge

import (
	"errors"
	"fmt"
	"math"

	"github.com/cookiengineer/goneat/engine/backprop"
	"github.com/cookiengineer/goneat/engine/memory"
	"github.com/cookiengineer/goneat/engine/memory/controller"
	"github.com/cookiengineer/goneat/engine/neat"
)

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
func NewSequenceTrainer(ctrl *controller.Controller, genome *neat.Genome, neatTrainer *backprop.Trainer, projectorOptimizer backprop.Optimizer) (*SequenceTrainer, error) {

	if ctrl == nil {
		return nil, errors.New("memory.neatbridge.NewSequenceTrainer: nil controller")
	}
	if ctrl.Config().Feedback == false {
		return nil, errors.New("memory.neatbridge.NewSequenceTrainer: sequence training requires feedback")
	}
	if genome == nil {
		return nil, errors.New("memory.neatbridge.NewSequenceTrainer: nil genome")
	}
	network, err := neat.NewNetwork(genome)
	if err != nil {
		return nil, err
	}
	if network.InputCount() != ctrl.InputCount() || network.OutputCount() != ctrl.OutputCount() {
		return nil, errors.New("memory.neatbridge.NewSequenceTrainer: genome topology does not match controller")
	}
	if neatTrainer == nil {
		neatTrainer = backprop.NewTrainer(backprop.NewSGD(0.05, 0.9), 4)
	}
	if projectorOptimizer == nil {
		projectorOptimizer = backprop.NewSGD(0.05, 0.9)
	}
	return &SequenceTrainer{
		Controller:         ctrl,
		Genome:             genome,
		Network:            network,
		Graph:              backprop.NewGraph(network),
		NeatTrainer:        neatTrainer,
		ProjectorOptimizer: projectorOptimizer,
		ParameterRange:     10,
		TrainProjector:     true,
	}, nil

}

// Loss evaluates average cross-entropy over supervised action targets without
// updating parameters. Target entries below zero are unsupervised ticks.
func (t *SequenceTrainer) Loss(observations [][]float64, targets []int) (float64, error) {

	if len(targets) != len(observations) {
		return 0, fmt.Errorf("memory.neatbridge.SequenceTrainer: %d targets for %d observations", len(targets), len(observations))
	}
	rollout, err := t.Controller.Run(t.Network, observations, controller.RunOptions{Capture: true})
	if err != nil {
		return 0, err
	}
	total := 0.0
	supervised := 0
	for tick, target := range targets {
		if target < 0 {
			continue
		}
		if target >= t.Controller.ActionCount() {
			return 0, fmt.Errorf("memory.neatbridge.SequenceTrainer: target %d out of range", target)
		}
		logits := rollout.Steps[tick].Outputs[:t.Controller.ActionCount()]
		total += CrossEntropyLoss(logits, target)
		supervised++
	}
	if supervised == 0 {
		return 0, errors.New("memory.neatbridge.SequenceTrainer: no supervised targets")
	}
	return total / float64(supervised), nil

}

// ComputeGradients runs forward and BPTT and fills Graph and projection
// gradients without applying them. Cross-entropy gradients are averaged over
// supervised ticks.
func (t *SequenceTrainer) ComputeGradients(observations [][]float64, targets []int) (float64, error) {

	if len(targets) != len(observations) {
		return 0, fmt.Errorf("memory.neatbridge.SequenceTrainer: %d targets for %d observations", len(targets), len(observations))
	}
	rollout, err := t.Controller.Run(t.Network, observations, controller.RunOptions{Capture: true})
	if err != nil {
		return 0, err
	}
	actionCount := t.Controller.ActionCount()
	gradients := make([][]float64, len(rollout.Steps))
	total := 0.0
	supervised := 0
	for tick, target := range targets {
		if target < 0 {
			continue
		}
		if target >= actionCount {
			return 0, fmt.Errorf("memory.neatbridge.SequenceTrainer: target %d out of range", target)
		}
		logits := rollout.Steps[tick].Outputs[:actionCount]
		total += CrossEntropyLoss(logits, target)
		supervised++
	}
	if supervised == 0 {
		return 0, errors.New("memory.neatbridge.SequenceTrainer: no supervised targets")
	}
	scale := 1 / float64(supervised)
	for tick, target := range targets {
		if target < 0 {
			continue
		}
		gradient := make([]float64, t.Controller.OutputCount())
		CrossEntropyGradient(rollout.Steps[tick].Outputs[:actionCount], target, gradient[:actionCount])
		for i := range gradient {
			gradient[i] *= scale
		}
		gradients[tick] = gradient
	}
	if err := t.Backward(rollout, gradients); err != nil {
		return 0, err
	}
	return total / float64(supervised), nil

}

// Backward propagates arbitrary per-tick output gradients through a captured
// rollout. dOutputs has one entry per tick; nil entries are treated as zero.
// Gradients are accumulated into Graph and projection parameters.
func (t *SequenceTrainer) Backward(rollout *controller.Rollout, dOutputs [][]float64) error {

	if rollout == nil {
		return errors.New("memory.neatbridge.SequenceTrainer: nil rollout")
	}
	if len(dOutputs) != len(rollout.Steps) {
		return fmt.Errorf("memory.neatbridge.SequenceTrainer: %d gradient entries for %d ticks", len(dOutputs), len(rollout.Steps))
	}
	if len(rollout.Steps) == 0 {
		return errors.New("memory.neatbridge.SequenceTrainer: empty rollout")
	}

	ctrl := t.Controller
	projection := ctrl.Projection()
	t.Graph.ZeroGradients()
	projection.ZeroGradients()

	dStateNext := ctrl.Unit().ZeroState()
	carryRead := make([]float64, ctrl.ReadoutSize())
	carryLatent := make([]float64, ctrl.LatentCount())
	cellOffset := ctrl.ObservationCount()
	currentReadOffset := cellOffset + ctrl.ReadoutSize() + ctrl.LatentCount()
	currentLatentOffset := currentReadOffset + ctrl.ReadoutSize()
	dropout := ctrl.Config().BypassDropout
	keep := 1 - dropout

	for tick := len(rollout.Steps) - 1; tick >= 0; tick-- {
		step := &rollout.Steps[tick]
		if step.Cache == nil {
			return errors.New("memory.neatbridge.SequenceTrainer: rollout is missing forward caches")
		}
		dy := make([]float64, ctrl.OutputCount())
		if len(dOutputs[tick]) > 0 {
			if len(dOutputs[tick]) != ctrl.OutputCount() {
				return fmt.Errorf("memory.neatbridge.SequenceTrainer: tick %d has %d output gradients, want %d", tick, len(dOutputs[tick]), ctrl.OutputCount())
			}
			copy(dy, dOutputs[tick])
		}

		// Pass 2 output gradient.
		if _, err := t.Graph.Forward(step.InputsAction); err != nil {
			return err
		}
		t.Graph.AccumulateOutputGradient(dy)
		dB := t.Graph.InputGradients()

		dPrevCellPass2 := dB[cellOffset : cellOffset+ctrl.ReadoutSize()+ctrl.LatentCount()]
		dReadoutDirect := dB[currentReadOffset : currentReadOffset+ctrl.ReadoutSize()]
		dLatentPass2 := dB[currentLatentOffset : currentLatentOffset+ctrl.LatentCount()]

		dReadout := make([]float64, ctrl.ReadoutSize())
		for i := range dReadout {
			dReadout[i] = dReadoutDirect[i] + carryRead[i]
		}
		dSignals := make([]float64, ctrl.Layout().Count)
		dPrevState := ctrl.Unit().ZeroState()
		if err := ctrl.Unit().StepBackward(step.Cache, dReadout, &dStateNext, &dPrevState, dSignals); err != nil {
			return err
		}
		dStateNext = dPrevState

		dLatentProj := make([]float64, ctrl.LatentCount())
		if err := projection.Backward(step.Latent, dSignals, dLatentProj); err != nil {
			return err
		}

		dDropped := make([]float64, ctrl.LatentCount())
		for i := range dDropped {
			dDropped[i] = dLatentPass2[i] + carryLatent[i]
		}
		dLatent := make([]float64, ctrl.LatentCount())
		if dropout > 0 {
			for i := range dLatent {
				dLatent[i] = dLatentProj[i]
				if step.DropMask[i] == true {
					dLatent[i] += dDropped[i] / keep
				}
			}
		} else {
			for i := range dLatent {
				dLatent[i] = dLatentProj[i] + dDropped[i]
			}
		}

		// Pass 1 latent output gradient.
		dh := make([]float64, ctrl.OutputCount())
		copy(dh[ctrl.ActionCount():], dLatent)
		if _, err := t.Graph.Forward(step.InputsController); err != nil {
			return err
		}
		t.Graph.AccumulateOutputGradient(dh)
		dA := t.Graph.InputGradients()

		for i := 0; i < ctrl.ReadoutSize(); i++ {
			carryRead[i] = dA[cellOffset+i] + dPrevCellPass2[i]
		}
		for i := 0; i < ctrl.LatentCount(); i++ {
			carryLatent[i] = dA[cellOffset+ctrl.ReadoutSize()+i] + dPrevCellPass2[ctrl.ReadoutSize()+i]
		}
	}
	return nil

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

	rangeValue := t.ParameterRange
	apply := func(key int, parameter, gradient float64) float64 {
		updated := t.ProjectorOptimizer.Update(key, parameter, gradient)
		if math.IsNaN(updated) || math.IsInf(updated, 0) {
			return parameter
		}
		if rangeValue > 0 {
			if updated > rangeValue {
				updated = rangeValue
			} else if updated < -rangeValue {
				updated = -rangeValue
			}
		}
		return updated
	}

	base := 1_000_000_000
	for i := range projector.Weights {
		projector.Weights[i] = apply(base+i, projector.Weights[i], projector.WeightGradients()[i])
	}
	biasBase := base + len(projector.Weights)
	for i := range projector.Bias {
		projector.Bias[i] = apply(biasBase+i, projector.Bias[i], projector.BiasGradients()[i])
	}
	if projector.UseLayerNorm == true {
		scaleBase := biasBase + len(projector.Bias)
		for i := range projector.Scale {
			projector.Scale[i] = apply(scaleBase+i, projector.Scale[i], projector.ScaleGradients()[i])
		}
		betaBase := scaleBase + len(projector.Scale)
		for i := range projector.Beta {
			projector.Beta[i] = apply(betaBase+i, projector.Beta[i], projector.BetaGradients()[i])
		}
	}
	return nil

}

// TrainEpisode computes gradients, applies them and returns the loss.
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

// CrossEntropyLoss returns the negative log-likelihood of target.
func CrossEntropyLoss(logits []float64, target int) float64 {

	maxValue := logits[0]
	for i := 1; i < len(logits); i++ {
		if logits[i] > maxValue {
			maxValue = logits[i]
		}
	}
	sum := 0.0
	for _, value := range logits {
		sum += math.Exp(value - maxValue)
	}
	return -(logits[target] - maxValue - math.Log(sum))

}

// CrossEntropyGradient writes softmax(logits)-onehot(target) into gradient.
func CrossEntropyGradient(logits []float64, target int, gradient []float64) {

	maxValue := logits[0]
	for i := 1; i < len(logits); i++ {
		if logits[i] > maxValue {
			maxValue = logits[i]
		}
	}
	sum := 0.0
	for i, value := range logits {
		gradient[i] = math.Exp(value - maxValue)
		sum += gradient[i]
	}
	for i := range gradient {
		gradient[i] /= sum
	}
	gradient[target] -= 1

}
