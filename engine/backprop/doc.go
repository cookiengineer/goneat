// Package backprop provides gradient training over an evolved neat.Genome.
//
// Standard NEAT evolves topology and weights together. goneat additionally
// allows gradient descent to refine the weights of an evolved topology, which
// is the hybrid learning model used by the simulation. The graph is built from
// a neat.Network, gradients are accumulated per connection innovation, and the
// updated weights are written straight back into the genome so genetic and
// gradient learning share one source of truth.
package backprop
