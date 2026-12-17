package neat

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
