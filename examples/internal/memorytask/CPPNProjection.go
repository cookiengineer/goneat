package memorytask

import "github.com/cookiengineer/goneat/engine/backprop"
import "github.com/cookiengineer/goneat/engine/hyperneat"
import "github.com/cookiengineer/goneat/engine/memory"
import "github.com/cookiengineer/goneat/engine/neat"
import "errors"
import "fmt"

// CPPNProjection generates the memory signal projector weights from a CPPN.
// Coordinates map latent source index along X at Y=0 and signal target index
// along X at Y=1. The first CPPN output is scaled by Scale.
type CPPNProjection struct {
	CPPN        *hyperneat.CPPN
	Projector   *memory.Projector
	Graph       *backprop.Graph
	Trainer     *backprop.Trainer
	InputCount  int
	OutputCount int
	Scale       float64
}

// NewCPPNProjection builds a projector whose weights are queried from a CPPN.
func NewCPPNProjection(cppn *hyperneat.CPPN, input_count, output_count int, options memory.ProjectorOptions, scale float64, trainer *backprop.Trainer) (*CPPNProjection, error) {

	if cppn == nil {
		return nil, errors.New("memorytask.NewCPPNProjection: nil cppn")
	}
	if input_count < 1 || output_count < 1 {
		return nil, fmt.Errorf("memorytask.NewCPPNProjection: invalid dimensions %d -> %d", input_count, output_count)
	}
	if scale == 0 {
		scale = 1
	}
	projector, err := memory.NewProjector(input_count, output_count, options)
	if err != nil {
		return nil, err
	}
	network, err := neat.NewNetwork(cppn.Genome())
	if err != nil {
		return nil, err
	}
	if trainer == nil {
		trainer = backprop.NewTrainer(backprop.NewSGD(0.05, 0.9), 4)
	}
	projection := &CPPNProjection{
		CPPN:        cppn,
		Projector:   projector,
		Graph:       backprop.NewGraph(network),
		Trainer:     trainer,
		InputCount:  input_count,
		OutputCount: output_count,
		Scale:       scale,
	}
	if err := projection.Refresh(); err != nil {
		return nil, err
	}
	return projection, nil

}

func normalizedIndex(index, count int) float64 {

	if count <= 1 {
		return 0
	}
	return -1 + 2*float64(index)/float64(count-1)

}

// Coordinates returns the CPPN input vector for one projector weight.
func (p *CPPNProjection) Coordinates(source_index, target_index int) []float64 {

	source := hyperneat.Point{X: normalizedIndex(source_index, p.InputCount), Y: 0}
	target := hyperneat.Point{X: normalizedIndex(target_index, p.OutputCount), Y: 1}
	if p.CPPN.InputCount() == hyperneat.CPPNInputs2D {
		return []float64{source.X, source.Y, target.X, target.Y}
	}
	return []float64{source.X, source.Y, source.Z, target.X, target.Y, target.Z}

}

// Refresh overwrites projector weights from current CPPN queries.
func (p *CPPNProjection) Refresh() error {

	for target := 0; target < p.OutputCount; target++ {
		for source := 0; source < p.InputCount; source++ {
			point_source := hyperneat.Point{X: normalizedIndex(source, p.InputCount), Y: 0}
			point_target := hyperneat.Point{X: normalizedIndex(target, p.OutputCount), Y: 1}
			outputs, err := p.CPPN.Query(point_source, point_target)
			if err != nil {
				return err
			}
			if len(outputs) < 1 {
				return errors.New("memorytask.CPPNProjection.Refresh: cppn has no outputs")
			}
			p.Projector.Weights[target*p.InputCount+source] = outputs[0] * p.Scale
		}
	}
	return nil

}

// ZeroGradients clears accumulated CPPN connection gradients.
func (p *CPPNProjection) ZeroGradients() { p.Graph.ZeroGradients() }

// AccumulateWeightGradients chains dLoss/dProjectorWeight into CPPN output
// gradients and accumulates dLoss/dCPPNWeight on Graph.
func (p *CPPNProjection) AccumulateWeightGradients(weight_gradients []float64) error {

	if len(weight_gradients) < len(p.Projector.Weights) {
		return fmt.Errorf("memorytask.CPPNProjection: %d weight gradients for %d weights", len(weight_gradients), len(p.Projector.Weights))
	}
	gradient := make([]float64, p.CPPN.OutputCount())
	for target := 0; target < p.OutputCount; target++ {
		for source := 0; source < p.InputCount; source++ {
			weight_gradient := weight_gradients[target*p.InputCount+source]
			if weight_gradient == 0 {
				continue
			}
			if _, err := p.Graph.Forward(p.Coordinates(source, target)); err != nil {
				return err
			}
			for i := range gradient {
				gradient[i] = 0
			}
			gradient[0] = weight_gradient * p.Scale
			p.Graph.AccumulateOutputGradient(gradient)
		}
	}
	return nil

}

// ApplyGradients applies accumulated CPPN gradients and refreshes projector
// weights from the updated CPPN.
func (p *CPPNProjection) ApplyGradients() error {

	p.Trainer.ApplyGradients(p.CPPN.Genome(), p.Graph.WeightGradients())
	return p.Refresh()

}
