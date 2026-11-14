// Package agent defines the brain-agnostic Agent abstraction. An Agent owns a
// fitness value and a Brain, and exposes Reward/Punish entry points that
// adjust fitness and optionally trigger gradient learning on the brain.
package agent
