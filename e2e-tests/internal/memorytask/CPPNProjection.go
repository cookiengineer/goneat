package memorytask

import "github.com/cookiengineer/goneat/engine/backprop"
import "github.com/cookiengineer/goneat/engine/hyperneat"
import "github.com/cookiengineer/goneat/engine/memory"
import "github.com/cookiengineer/goneat/engine/memory/cppn"

// CPPNProjection is the public CPPN-backed memory projection.
type CPPNProjection = cppn.Projection

// NewCPPNProjection builds a projector whose weights are queried from a CPPN.
func NewCPPNProjection(cppn_network *hyperneat.CPPN, input_count, output_count int, options memory.ProjectorOptions, scale float64, trainer *backprop.Trainer) (*CPPNProjection, error) {
	return cppn.NewProjection(cppn_network, input_count, output_count, options, scale, trainer)
}
