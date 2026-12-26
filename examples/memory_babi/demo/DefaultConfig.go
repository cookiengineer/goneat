package memorybabi

// DefaultConfig returns the browser demo's deterministic defaults. The browser
// loads the embedded pretrained checkpoint; native tests can disable it to
// retrain from scratch.
func DefaultConfig() Config {
	return Config{Seed: defaultSeed, Epochs: defaultEpochs, Pretrained: true}
}
