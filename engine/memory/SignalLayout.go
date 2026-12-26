package memory

// SignalLayout describes where each control signal lives inside the flat
// signal vector supplied to Unit.Step. All slice offsets are relative to the
// start of that vector.
type SignalLayout struct {
	// WriteHeads is the number of write heads encoded in this layout.
	WriteHeads int
	// WriteKey is the base offset of WH*W raw values used to address write
	// slots; head h occupies WriteKey+h*W.
	WriteKey int
	// WriteStrength is the base offset of WH raw values; oneplus is applied
	// internally.
	WriteStrength int
	// EraseVector is the base offset of WH*W raw values; sigmoid is applied
	// internally.
	EraseVector int
	// WriteVector is the base offset of WH*W raw values written into memory.
	WriteVector int
	// AllocGate is the base offset of WH raw values; sigmoid is applied
	// internally.
	AllocGate int
	// WriteGate is the base offset of WH raw values; sigmoid is applied
	// internally.
	WriteGate int
	// ReadKeys is R*W raw values, one key of W values per read head.
	ReadKeys int
	// ReadStrengths is R raw values; oneplus is applied internally.
	ReadStrengths int
	// ReadModes is the base offset of R*3 raw values for full DNC read modes
	// (backward, content, forward); zero when temporal links are disabled.
	ReadModes int
	// FreeGates is the base offset of R raw values; sigmoid is applied
	// internally.
	FreeGates int
	// Count is the total number of control signals.
	Count int
}

func newSignalLayout(options Options) SignalLayout {

	width := options.MemoryWidth
	heads := options.ReadHeads
	write_heads := options.WriteHeads
	if write_heads < 1 {
		write_heads = 1
	}

	if options.TemporalLinks == true {

		write_key := 0
		write_strength := width
		erase_vector := write_strength + 1
		write_vector := erase_vector + width
		alloc_gate := write_vector + width
		write_gate := alloc_gate + 1
		read_keys := write_gate + 1
		read_strengths := read_keys + heads*width
		read_modes := read_strengths + heads
		free_gates := read_modes + 3*heads
		return SignalLayout{
			WriteHeads:    1,
			WriteKey:      write_key,
			WriteStrength: write_strength,
			EraseVector:   erase_vector,
			WriteVector:   write_vector,
			AllocGate:     alloc_gate,
			WriteGate:     write_gate,
			ReadKeys:      read_keys,
			ReadStrengths: read_strengths,
			ReadModes:     read_modes,
			FreeGates:     free_gates,
			Count:         free_gates + heads,
		}

	}

	if write_heads > 1 {

		alloc := 0
		free := alloc + write_heads
		write_gate := free + heads
		write_key := write_gate + write_heads
		write_strength := write_key + write_heads*width
		write_vector := write_strength + write_heads
		erase_vector := write_vector + write_heads*width
		read_keys := erase_vector + write_heads*width
		read_strengths := read_keys + heads*width
		return SignalLayout{
			WriteHeads:    write_heads,
			WriteKey:      write_key,
			WriteStrength: write_strength,
			EraseVector:   erase_vector,
			WriteVector:   write_vector,
			AllocGate:     alloc,
			WriteGate:     write_gate,
			ReadKeys:      read_keys,
			ReadStrengths: read_strengths,
			FreeGates:     free,
			Count:         read_strengths + heads,
		}

	}

	write_key := 0
	write_strength := write_key + width
	erase_vector := write_strength + 1
	write_vector := erase_vector + width
	alloc_gate := write_vector + width
	write_gate := alloc_gate + 1
	read_keys := write_gate + 1
	read_strengths := read_keys + heads*width
	free_gates := read_strengths + heads

	return SignalLayout{
		WriteHeads:    1,
		WriteKey:      write_key,
		WriteStrength: write_strength,
		EraseVector:   erase_vector,
		WriteVector:   write_vector,
		AllocGate:     alloc_gate,
		WriteGate:     write_gate,
		ReadKeys:      read_keys,
		ReadStrengths: read_strengths,
		FreeGates:     free_gates,
		Count:         free_gates + heads,
	}

}
