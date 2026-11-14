// Package benchmarks provides standard, self-contained tasks used to compare
// search strategies (in particular the phased-searching modes) with more
// complex input/output decisions than XOR:
//
//   - N-bit parity (combinatorial)
//   - N-multiplexer (combinatorial, a classic NEAT/HyperNEAT benchmark)
//   - CartPole balancing (sequential control, the OpenAI Gym environment)
//
// Each task exposes a fitness function, a solved predicate and an optional
// supervised gradient trainer so the Backprop and Hybrid phases have something
// to learn from.
package benchmarks
