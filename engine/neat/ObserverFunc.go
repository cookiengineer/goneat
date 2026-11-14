package neat

// ObserverFunc adapts a function to the Observer interface.
type ObserverFunc func(stats GenerationStats)

// GenerationEvaluated implements Observer.
func (f ObserverFunc) GenerationEvaluated(stats GenerationStats) { f(stats) }
