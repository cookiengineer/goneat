package memory

// ADNCOptions returns options matching the ADNC content-based cell defaults.
func ADNCOptions(memory_length, memory_width, read_heads int, seed int64) Options {
	return Options{
		MemoryLength:   memory_length,
		MemoryWidth:    memory_width,
		ReadHeads:      read_heads,
		Seed:           seed,
		Initialization: InitializationADNC,
	}
}
