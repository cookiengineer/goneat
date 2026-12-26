package memorydemo

// DefaultConfig returns the demo's deterministic training defaults.
func DefaultConfig() Config {
	return Config{
		Seed:         defaultSeed,
		Epochs:       defaultEpochs,
		TraceEpisode: defaultTraceIndex,
	}
}
