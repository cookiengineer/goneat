package controller

import "github.com/cookiengineer/goneat/engine/memory"

// TrainableProjection is a projection that can apply its accumulated
// gradients (for example a CPPN-backed projector).
type TrainableProjection interface {
	memory.Projection
	ApplyProjectionGradients() error
}
