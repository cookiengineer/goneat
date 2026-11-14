package neat

// PhaseOptions configures phased searching.
type PhaseOptions struct {
	// Enabled switches phased searching on. When disabled the population stays
	// in Mode for the whole run.
	Enabled bool
	// Mode is the fixed phase used when Schedule is empty or Enabled is false.
	Mode Phase
	// Schedule cycles through the given phases when Enabled. An empty schedule
	// with Enabled means {PhaseDefault, PhasePrune}, the classic phased search.
	Schedule []Phase
	// Duration is the number of generations spent in each phase before
	// advancing. Zero keeps the phase until StallLimit triggers a switch.
	Duration int
	// StallLimit advances the phase early when the best fitness has not
	// improved for this many consecutive generations. Zero disables it.
	StallLimit int
	// TrainIterations is passed to Trainer on every offspring during a
	// trainable phase.
	TrainIterations int
	// Trainer performs the gradient step for PhaseBackprop and PhaseHybrid.
	// It is not serializable and must be re-injected after restoring a
	// population snapshot.
	Trainer PhaseTrainer `json:"-"`
}
