package neat

// Observer is notified after each generation.
type Observer interface {
	GenerationEvaluated(stats GenerationStats)
}
