// Package random provides a small deterministic pseudo-random generator whose
// full state can be serialized. Using our own generator (instead of
// math/rand) is what makes training snapshots resumable bit-for-bit: the
// generator state travels with the snapshot.
//
// The generator is PCG-XSH-RR (32-bit output, 64-bit state) with a Box-Muller
// normal sampler. It is not cryptographically secure and is not intended to be.
package random
