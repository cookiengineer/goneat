package neat

import "errors"

// ErrCyclicNetwork indicates the genome contains a cycle. Recurrent topologies
// are not evaluated by the feed-forward Network; a later phase adds bounded
// relaxation for them.
var ErrCyclicNetwork = errors.New("neat.NewNetwork: genome contains a cycle")
