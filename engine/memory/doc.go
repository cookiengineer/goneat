// Package memory implements a small differentiable content-based memory unit
// for augmenting feed-forward NEAT controllers with persistent state.
//
// The memory unit is a fixed module: the controller supplies read and write
// signals, the unit applies content-based addressing and updates its memory
// matrix, and read heads return the attended memory vectors. Memory state is
// explicit, resettable and serializable so episodes can be replayed exactly.
//
// The package can mirror ADNC's ContentBasedMemoryUnitCell initialization,
// signal projection, layer normalization and sequence backward pass. Step and
// StepCached are forward-only; StepBackward and StepSequenceBackward provide
// the reverse pass needed for BPTT, including multi-write addressing and
// allocation. Optional temporal-link DNC mode adds the link matrix,
// precedence vector and read modes and is differentiable through the same
// reverse pass.
package memory
