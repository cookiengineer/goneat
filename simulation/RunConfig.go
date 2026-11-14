package simulation

// RunConfig controls a single episode.
type RunConfig struct {
	// Ticks is the maximum number of ticks; the episode may end earlier when
	// every agent reports Done.
	Ticks int
	// DT is the timestep passed to World.Step.
	DT float64
	// Reward and Punish are the user callbacks. Either may be nil.
	Reward RewardFunc
	Punish PunishFunc
}
