package memory

import "fmt"

// State is the complete recurrent state of a memory unit.
type State struct {
	// Memory is the N*W memory matrix in row-major order.
	Memory []float64 `json:"memory"`
	// Usage is the N-element usage vector used for allocation.
	Usage []float64 `json:"usage"`
	// WriteWeighting is the WH*N write weighting of the last step, one row per
	// write head.
	WriteWeighting []float64 `json:"write_weighting"`
	// ReadWeighting is the R*N read weightings of the last step, one row per
	// read head.
	ReadWeighting []float64 `json:"read_weighting"`
	// Precedence is the N-element precedence vector for temporal links.
	Precedence []float64 `json:"precedence,omitempty"`
	// LinkMatrix is the N*N temporal link matrix in row-major order.
	LinkMatrix []float64 `json:"link_matrix,omitempty"`
}

// Clone returns a deep copy of the state.
func (s State) Clone() State {
	return State{
		Memory:         append([]float64(nil), s.Memory...),
		Usage:          append([]float64(nil), s.Usage...),
		WriteWeighting: append([]float64(nil), s.WriteWeighting...),
		ReadWeighting:  append([]float64(nil), s.ReadWeighting...),
		Precedence:     append([]float64(nil), s.Precedence...),
		LinkMatrix:     append([]float64(nil), s.LinkMatrix...),
	}
}

// ZeroState returns a state with the correct shape for the unit and all values
// set to zero. It is useful as the initial gradient/state accumulator for
// backward passes, independent of the unit's forward initialization mode.
func (u *Unit) ZeroState() State {

	slots := u.options.MemoryLength
	width := u.options.MemoryWidth
	heads := u.options.ReadHeads
	write_heads := u.writeHeads()
	state := State{
		Memory:         make([]float64, slots*width),
		Usage:          make([]float64, slots),
		WriteWeighting: make([]float64, write_heads*slots),
		ReadWeighting:  make([]float64, heads*slots),
	}
	if u.options.TemporalLinks == true {
		state.Precedence = make([]float64, slots)
		state.LinkMatrix = make([]float64, slots*slots)
	}
	return state

}

func (u *Unit) validateState(state *State) error {

	if state == nil {
		return fmt.Errorf("memory.Unit: nil state")
	}
	if len(state.Memory) != u.options.MemoryLength*u.options.MemoryWidth {
		return fmt.Errorf("memory.Unit: memory state has %d values, want %d", len(state.Memory), u.options.MemoryLength*u.options.MemoryWidth)
	}
	if len(state.Usage) != u.options.MemoryLength {
		return fmt.Errorf("memory.Unit: usage state has %d values, want %d", len(state.Usage), u.options.MemoryLength)
	}
	write_heads := u.writeHeads()
	if len(state.WriteWeighting) != write_heads*u.options.MemoryLength {
		return fmt.Errorf("memory.Unit: write weighting has %d values, want %d", len(state.WriteWeighting), write_heads*u.options.MemoryLength)
	}
	if len(state.ReadWeighting) != u.options.ReadHeads*u.options.MemoryLength {
		return fmt.Errorf("memory.Unit: read weighting has %d values, want %d", len(state.ReadWeighting), u.options.ReadHeads*u.options.MemoryLength)
	}
	if u.options.TemporalLinks == true {
		if len(state.Precedence) != u.options.MemoryLength {
			return fmt.Errorf("memory.Unit: precedence has %d values, want %d", len(state.Precedence), u.options.MemoryLength)
		}
		if len(state.LinkMatrix) != u.options.MemoryLength*u.options.MemoryLength {
			return fmt.Errorf("memory.Unit: link matrix has %d values, want %d", len(state.LinkMatrix), u.options.MemoryLength*u.options.MemoryLength)
		}
	}
	return nil

}
