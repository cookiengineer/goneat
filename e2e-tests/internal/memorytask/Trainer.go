package memorytask

import (
	"errors"
	"fmt"

	"github.com/cookiengineer/goneat/engine/backprop"
	"github.com/cookiengineer/goneat/engine/memory/neatbridge"
	"github.com/cookiengineer/goneat/engine/neat"
)

// SequenceTrainer is the public NEAT sequence-BPTT trainer. It is aliased here
// so scenario code keeps concise names while all implementation lives in
// engine/memory/neatbridge.
type SequenceTrainer = neatbridge.SequenceTrainer

// NewSequenceTrainer creates a trainer for a controller scenario.
func NewSequenceTrainer(controller *Controller, genome *neat.Genome, neatTrainer *backprop.Trainer, projectorOptimizer backprop.Optimizer) (*SequenceTrainer, error) {

	if controller == nil {
		return nil, errors.New("memorytask.NewSequenceTrainer: nil controller")
	}
	if controller.mode != ModeMemory {
		return nil, fmt.Errorf("memorytask.NewSequenceTrainer: unsupported mode %s", controller.mode)
	}
	ctrl, err := controller.public()
	if err != nil {
		return nil, err
	}
	return neatbridge.NewSequenceTrainer(ctrl, genome, neatTrainer, projectorOptimizer)

}
