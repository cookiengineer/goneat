package memorytask

import (
	"github.com/cookiengineer/goneat/engine/backprop"
	"github.com/cookiengineer/goneat/engine/hyperneat"
	"github.com/cookiengineer/goneat/engine/memory"
	"github.com/cookiengineer/goneat/engine/memory/cppn"
)

// CPPNProjection is the public CPPN-backed memory projection.
type CPPNProjection = cppn.Projection

// NewCPPNProjection builds a projector whose weights are queried from a CPPN.
func NewCPPNProjection(cppnNetwork *hyperneat.CPPN, inputCount, outputCount int, options memory.ProjectorOptions, scale float64, trainer *backprop.Trainer) (*CPPNProjection, error) {
	return cppn.NewProjection(cppnNetwork, inputCount, outputCount, options, scale, trainer)
}
