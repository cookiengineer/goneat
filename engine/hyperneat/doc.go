// Package hyperneat implements HyperNEAT and Evolvable-Substrate HyperNEAT on
// top of the goneat NEAT core.
//
// HyperNEAT uses a Compositional Pattern Producing Network (CPPN) to generate
// the weights of a larger substrate network. A connection weight is a function
// of the coordinates of its source and target neurons in a unit hypercube,
// which lets geometric structure such as mirrored sensors transfer naturally.
package hyperneat
