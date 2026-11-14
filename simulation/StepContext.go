package simulation

// StepContext gives a Reward/Punish callback access to the current tick, the
// raw world (so the user can measure arbitrary, non-vectorized conditions) and
// the normalized frames that were exchanged.
type StepContext struct {
	Tick     int
	World    World
	Sensors  [][]float64
	Controls [][]float64
	AgentIDs []string
}

// AgentIndex returns the index of an agent ID, or -1.
func (s *StepContext) AgentIndex(id string) int {

	for index, candidate := range s.AgentIDs {
		if candidate == id {
			return index
		}
	}
	return -1

}
