package memory

import "fmt"
import "math"

// Initialization selects how a new state's memory and weightings are seeded.
type Initialization uint8

const (
	// InitializationZero starts with zero memory and zero write weighting and a
	// normalized simulator read weighting. It is suited to empty incident
	// memory at the start of an episode.
	InitializationZero Initialization = iota
	// InitializationADNC matches ADNC's ContentBasedMemoryUnitCell: memory is
	// filled with 1/(N*W), write/read weightings are Uniform(0, 1/N) per slot.
	InitializationADNC
)

// String returns the canonical initialization name.
func (i Initialization) String() string {

	switch i {
	case InitializationZero:
		return "zero"
	case InitializationADNC:
		return "adnc"
	default:
		return fmt.Sprintf("initialization(%d)", uint8(i))
	}

}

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

// Validate returns an error if the options cannot describe a memory unit.
func (o Options) Validate() error {

	if o.MemoryLength < 1 {
		return fmt.Errorf("memory.Options.Validate: memory length must be at least 1, got %d", o.MemoryLength)
	}
	if o.MemoryWidth < 1 {
		return fmt.Errorf("memory.Options.Validate: memory width must be at least 1, got %d", o.MemoryWidth)
	}
	if o.ReadHeads < 1 {
		return fmt.Errorf("memory.Options.Validate: read heads must be at least 1, got %d", o.ReadHeads)
	}
	if o.WriteHeads < 0 {
		return fmt.Errorf("memory.Options.Validate: write heads must not be negative, got %d", o.WriteHeads)
	}
	if o.TemporalLinks == true && o.WriteHeads > 1 {
		return fmt.Errorf("memory.Options.Validate: temporal links currently support one write head")
	}
	if o.Initialization > InitializationADNC {
		return fmt.Errorf("memory.Options.Validate: unknown initialization %d", o.Initialization)
	}
	if math.IsNaN(o.MagnitudeFloor) || math.IsInf(o.MagnitudeFloor, 0) || o.MagnitudeFloor < 0 {
		return fmt.Errorf("memory.Options.Validate: magnitude floor must be finite and non-negative")
	}
	return nil

}

// ADNCOptions returns options matching the ADNC content-based cell defaults.
func ADNCOptions(memoryLength, memoryWidth, readHeads int, seed int64) Options {
	return Options{
		MemoryLength:   memoryLength,
		MemoryWidth:    memoryWidth,
		ReadHeads:      readHeads,
		Seed:           seed,
		Initialization: InitializationADNC,
	}
}
