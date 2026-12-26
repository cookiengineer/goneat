package neat

// phaseController tracks the active phase and decides when to advance.
type phaseController struct {
	schedule    []Phase
	index       int
	duration    int
	stallLimit  int
	elapsed     int
	bestFitness float64
	haveBest    bool
	stalls      int
}

func newPhaseController(options PhaseOptions) *phaseController {

	var schedule []Phase
	if options.Enabled == true {

		schedule = options.Schedule
		if len(schedule) == 0 {
			schedule = []Phase{PhaseDefault, PhasePrune}
		}

	} else {
		schedule = []Phase{options.Mode}
	}
	return &phaseController{
		schedule:   append([]Phase(nil), schedule...),
		duration:   options.Duration,
		stallLimit: options.StallLimit,
	}

}

// MarshalState captures the dynamic progress through the schedule.
func (c *phaseController) MarshalState() *phaseState {
	return &phaseState{
		Index:       c.index,
		Elapsed:     c.elapsed,
		BestFitness: c.bestFitness,
		HaveBest:    c.haveBest,
		Stalls:      c.stalls,
	}
}

// UnmarshalState restores dynamic schedule progress captured in a snapshot.
func (c *phaseController) UnmarshalState(state phaseState) {

	if len(c.schedule) > 0 {

		c.index = state.Index % len(c.schedule)
		if c.index < 0 {
			c.index += len(c.schedule)
		}

	}
	c.elapsed = state.Elapsed
	c.bestFitness = state.BestFitness
	c.haveBest = state.HaveBest
	c.stalls = state.Stalls

}

// current returns the active phase.
func (c *phaseController) current() Phase {

	if len(c.schedule) > 0 {
		return c.schedule[c.index%len(c.schedule)]
	} else {
		return PhaseDefault
	}

}

// observe records the generation's best fitness and advances the phase when
// its duration elapses or fitness has stalled.
func (c *phaseController) observe(best_fitness float64) {

	c.elapsed++

	if c.haveBest != true {

		c.bestFitness = best_fitness
		c.haveBest = true

	} else if best_fitness > c.bestFitness+1e-12 {

		c.bestFitness = best_fitness
		c.stalls = 0

	} else {
		c.stalls++
	}

	advance := false
	if c.duration > 0 && c.elapsed >= c.duration {
		advance = true
	}
	if c.stallLimit > 0 && c.stalls >= c.stallLimit {
		advance = true
	}
	if advance == true {
		c.advance()
	}

}

func (c *phaseController) advance() {

	if len(c.schedule) == 0 {
		return
	}
	c.index = (c.index + 1) % len(c.schedule)
	c.elapsed = 0
	c.stalls = 0
	c.haveBest = false

}
