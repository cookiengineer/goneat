package memory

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
