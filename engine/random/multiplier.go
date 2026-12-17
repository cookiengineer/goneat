package random

const (
	multiplier = 6364136223846793005
	// defaultIncrement is the default PCG stream selector (must be odd).
	defaultIncrement = 1442695040888963407
	// seedIncrement is the stream selector used by Seed. It is kept constant
	// so calling Seed with the same value always resets to the same stream.
	seedIncrement = (defaultIncrement << 1) | 1
)
