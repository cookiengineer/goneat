package simulation

import "github.com/cookiengineer/goneat/agent"
import "github.com/cookiengineer/goneat/engine/neat"

// Options configures a Simulation.
type Options struct {
	// Ticks is the maximum ticks per episode.
	Ticks int
	// DT is the timestep handed to World.Step.
	DT float64
	// Seed seeds the world reset schedule.
	Seed int64
	// Runner defaults to ChannelRunner when nil.
	Runner Runner
	// Reward and Punish are the user's per-tick callbacks.
	Reward RewardFunc
	Punish PunishFunc
	// Observer receives generation statistics.
	Observer neat.Observer
	// BrainFactory builds a brain for a genome. It defaults to NEATBrain.
	BrainFactory func(genome *neat.Genome) (agent.Brain, error)
	// AutoSavePath, when non-empty, writes a snapshot to this path every
	// AutoSaveEvery generations so partial training is persisted to disk.
	AutoSavePath string
	// AutoSaveEvery is the checkpoint interval in generations. A value <= 0
	// disables automatic snapshots.
	AutoSaveEvery int
}
