package memory

import "fmt"
import "math"

// Options configures a content-based memory unit.
type Options struct {
	// MemoryLength is the number of addressable memory slots (N).
	MemoryLength int
	// MemoryWidth is the number of float64 features per slot (W).
	MemoryWidth int
	// ReadHeads is the number of independent read heads.
	ReadHeads int
	// WriteHeads is the number of independent write heads. Zero defaults to 1.
	WriteHeads int
	// Seed seeds the initial weighting draw.
	Seed int64
	// Initialization selects zero-start or ADNC-compatible initial state.
	Initialization Initialization
	// MagnitudeFloor, when positive, damps cosine similarity for rows whose
	// norm is tiny. This prevents spillover writes into zero-initialized slots
	// from receiving the same cosine similarity as fully written rows. Zero
	// keeps strict ADNC cosine semantics.
	MagnitudeFloor float64
	// TemporalLinks enables the full DNC temporal link matrix, precedence
	// vector and forward/backward/content read modes. It currently supports a
	// single write head and both forward and reverse passes.
	TemporalLinks bool
}

const (
	// InitializationZero starts with zero memory and zero write weighting and a
	// normalized simulator read weighting. It is suited to empty incident
	// memory at the start of an episode.
	InitializationZero Initialization = iota
	// InitializationADNC matches ADNC's ContentBasedMemoryUnitCell: memory is
	// filled with 1/(N*W), write/read weightings are Uniform(0, 1/N) per slot.
	InitializationADNC
)

// Validate returns an error if the options cannot describe a memory unit.
func (o Options) Validate() error {

	if o.MemoryLength >= 1 {

		if o.MemoryWidth >= 1 {

			if o.ReadHeads >= 1 {

				if o.WriteHeads >= 0 {

					if o.TemporalLinks != true || o.WriteHeads <= 1 {

						if o.Initialization <= InitializationADNC {

							if math.IsNaN(o.MagnitudeFloor) == false && math.IsInf(o.MagnitudeFloor, 0) == false && o.MagnitudeFloor >= 0 {

								return nil
							} else {
								return fmt.Errorf("memory.Options.Validate: Magnitude floor must be finite and non-negative")
							}
						} else {
							return fmt.Errorf("memory.Options.Validate: Unknown initialization %d", o.Initialization)
						}
					} else {
						return fmt.Errorf("memory.Options.Validate: Temporal links currently support one write head")
					}
				} else {
					return fmt.Errorf("memory.Options.Validate: Write heads must not be negative, got %d", o.WriteHeads)
				}
			} else {
				return fmt.Errorf("memory.Options.Validate: Read heads must be at least 1, got %d", o.ReadHeads)
			}
		} else {
			return fmt.Errorf("memory.Options.Validate: Memory width must be at least 1, got %d", o.MemoryWidth)
		}
	} else {
		return fmt.Errorf("memory.Options.Validate: Memory length must be at least 1, got %d", o.MemoryLength)
	}

}
