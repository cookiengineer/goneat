package memory

import "fmt"

// StepSequenceBackward backpropagates through a sequence of cached steps. It
// returns gradients wrt the state before the first step and overwrites each
// dSignals entry with the gradient wrt that step's raw control signals.
// dFinal may be nil when there is no loss on the final state.
func (u *Unit) StepSequenceBackward(caches []*StepCache, dReadouts [][]float64, dFinal *State, dSignals [][]float64) (State, error) {

	if len(caches) == 0 {
		return State{}, fmt.Errorf("memory.Unit.StepSequenceBackward: empty sequence")
	}
	if len(dReadouts) != len(caches) {
		return State{}, fmt.Errorf("memory.Unit.StepSequenceBackward: %d readout gradients for %d steps", len(dReadouts), len(caches))
	}
	if len(dSignals) != len(caches) {
		return State{}, fmt.Errorf("memory.Unit.StepSequenceBackward: %d signal gradients for %d steps", len(dSignals), len(caches))
	}
	if dFinal != nil {
		if err := u.validateState(dFinal); err != nil {
			return State{}, err
		}
	}

	slots := u.options.MemoryLength
	width := u.options.MemoryWidth
	heads := u.options.ReadHeads

	var carry *State
	if dFinal != nil {
		copy_state := dFinal.Clone()
		carry = &copy_state
	}

	for step := len(caches) - 1; step >= 0; step-- {

		prev := State{
			Memory:         make([]float64, slots*width),
			Usage:          make([]float64, slots),
			WriteWeighting: make([]float64, slots),
			ReadWeighting:  make([]float64, heads*slots),
		}
		if err := u.StepBackward(caches[step], dReadouts[step], carry, &prev, dSignals[step]); err != nil {
			return State{}, err
		}
		if step == 0 {
			return prev, nil
		}
		carry = &prev

	}

	return State{}, fmt.Errorf("memory.Unit.StepSequenceBackward: unreachable")

}
