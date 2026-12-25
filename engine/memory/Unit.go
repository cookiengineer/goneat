package memory

import "github.com/cookiengineer/goneat/engine/random"
import "encoding/json"
import "fmt"
import "math"

const stateFormat = "goneat.memory.state"
const stateVersion = 1

// Unit is a content-based external memory. Step reuses internal scratch
// buffers, so a Unit must not be used concurrently by multiple goroutines.
type Unit struct {
	options Options
	layout  SignalLayout

	allocWeighting   []float64
	nextUsage        []float64
	usageDerivative  []float64
	writeContent     []float64
	writeWeighting   []float64
	readVector       []float64
	eraseVector      []float64
	scores           []float64
	indices          []int
	writeGates       []float64
	allocGates       []float64
	freeGatesSig     []float64
	usageWork        []float64
	usageWorkHistory []float64
	preWriteCombined []float64
	nextPrecedence   []float64
	nextLinkMatrix   []float64
	readForward      []float64
	readBackward     []float64
	readModes        []float64
}

// New validates options and creates a memory unit.
func New(options Options) (*Unit, error) {

	if err := options.Validate(); err != nil {
		return nil, err
	}

	slots := options.MemoryLength
	width := options.MemoryWidth
	heads := options.ReadHeads
	write_heads := options.WriteHeads
	if write_heads < 1 {
		write_heads = 1
	}

	unit := &Unit{
		options:          options,
		layout:           newSignalLayout(options),
		allocWeighting:   make([]float64, write_heads*slots),
		nextUsage:        make([]float64, slots),
		usageDerivative:  make([]float64, slots),
		writeContent:     make([]float64, write_heads*slots),
		writeWeighting:   make([]float64, write_heads*slots),
		readVector:       make([]float64, width),
		eraseVector:      make([]float64, write_heads*width),
		scores:           make([]float64, slots),
		indices:          make([]int, slots),
		writeGates:       make([]float64, write_heads),
		allocGates:       make([]float64, write_heads),
		freeGatesSig:     make([]float64, heads),
		usageWork:        make([]float64, slots),
		usageWorkHistory: make([]float64, write_heads*slots),
		preWriteCombined: make([]float64, slots),
	}
	if options.TemporalLinks == true {
		unit.nextPrecedence = make([]float64, slots)
		unit.nextLinkMatrix = make([]float64, slots*slots)
		unit.readForward = make([]float64, slots)
		unit.readBackward = make([]float64, slots)
		unit.readModes = make([]float64, 3)
	}
	return unit, nil

}

// Options returns the unit configuration.
func (u *Unit) Options() Options { return u.options }

func (u *Unit) writeHeads() int {
	if u.options.WriteHeads < 1 {
		return 1
	}
	return u.options.WriteHeads
}

// Layout returns the signal offsets expected by Step.
func (u *Unit) Layout() SignalLayout { return u.layout }

// ReadoutSize returns the number of values written to the readout buffer.
func (u *Unit) ReadoutSize() int { return u.options.ReadHeads * u.options.MemoryWidth }

// NewState returns a fresh deterministic initial state. In ADNC mode the
// memory is filled with 1/(N*W) and the write/read weightings are
// Uniform(0, 1/N), matching unit_simplex_initialization in ADNC. In zero mode
// memory and write weighting are zero and each read head gets a seeded
// normalized simplex weighting.
func (u *Unit) NewState() State {

	slots := u.options.MemoryLength
	width := u.options.MemoryWidth
	heads := u.options.ReadHeads
	write_heads := u.writeHeads()
	rng := random.New(u.options.Seed)

	memory := make([]float64, slots*width)
	usage := make([]float64, slots)
	write_weighting := make([]float64, write_heads*slots)
	read_weighting := make([]float64, heads*slots)

	if u.options.Initialization == InitializationADNC {

		fill := 1 / float64(slots*width)
		for i := range memory {
			memory[i] = fill
		}
		for i := range write_weighting {
			write_weighting[i] = rng.Float64() / float64(slots)
		}
		for i := range read_weighting {
			read_weighting[i] = rng.Float64() / float64(slots)
		}

	} else {

		for head := 0; head < heads; head++ {
			sum := 0.0
			for slot := 0; slot < slots; slot++ {
				value := rng.Float64() + 1e-6
				read_weighting[head*slots+slot] = value
				sum += value
			}
			for slot := 0; slot < slots; slot++ {
				read_weighting[head*slots+slot] /= sum
			}
		}

	}

	state := State{
		Memory:         memory,
		Usage:          usage,
		WriteWeighting: write_weighting,
		ReadWeighting:  read_weighting,
	}
	if u.options.TemporalLinks == true {
		state.Precedence = make([]float64, slots)
		state.LinkMatrix = make([]float64, slots*slots)
	}
	return state

}

// Step applies one memory update. signals must contain at least
// Layout().Count raw control values; readout must hold at least ReadoutSize
// values. The state is only modified when validation succeeds.
func (u *Unit) Step(state *State, signals []float64, readout []float64) error {
	return u.step(state, signals, readout, nil)
}

// StepCached is Step plus a forward cache for StepBackward.
func (u *Unit) StepCached(state *State, signals []float64, readout []float64) (*StepCache, error) {

	cache := &StepCache{}
	if err := u.step(state, signals, readout, cache); err != nil {
		return nil, err
	}
	return cache, nil

}

func (u *Unit) step(state *State, signals []float64, readout []float64, cache *StepCache) error {

	if err := u.validateState(state); err != nil {
		return err
	}
	if len(signals) < u.layout.Count {
		return fmt.Errorf("memory.Unit.Step: signals has %d values, want at least %d", len(signals), u.layout.Count)
	}
	if len(readout) < u.ReadoutSize() {
		return fmt.Errorf("memory.Unit.Step: readout has %d values, want at least %d", len(readout), u.ReadoutSize())
	}

	slots := u.options.MemoryLength
	width := u.options.MemoryWidth
	heads := u.options.ReadHeads
	write_heads := u.writeHeads()
	layout := u.layout

	if u.options.TemporalLinks == true {
		return u.stepDNC(state, signals, readout, slots, width, heads, layout, cache)
	}

	if write_heads > 1 {
		return u.stepMulti(state, signals, readout, slots, width, heads, write_heads, layout, cache)
	}

	if cache != nil {
		cache.Signals = append([]float64(nil), signals[:layout.Count]...)
		cache.PrevState = state.Clone()
	}

	write_key := signals[layout.WriteKey : layout.WriteKey+width]
	write_strength := oneplus(signals[layout.WriteStrength])
	alloc_gate := sigmoid(signals[layout.AllocGate])
	write_gate := sigmoid(signals[layout.WriteGate])
	free_gates := signals[layout.FreeGates : layout.FreeGates+heads]

	for i := 0; i < width; i++ {
		u.eraseVector[i] = sigmoid(signals[layout.EraseVector+i])
	}
	write_vector := signals[layout.WriteVector : layout.WriteVector+width]

	if cache != nil {
		cache.WriteStrength = write_strength
		cache.AllocGate = alloc_gate
		cache.WriteGate = write_gate
		cache.FreeGates = make([]float64, heads)
		for head := 0; head < heads; head++ {
			cache.FreeGates[head] = sigmoid(free_gates[head])
		}
		cache.Erase = append([]float64(nil), u.eraseVector...)
		cache.ReadStrengths = make([]float64, heads)
		for head := 0; head < heads; head++ {
			cache.ReadStrengths[head] = oneplus(signals[layout.ReadStrengths+head])
		}
	}

	usageAllocation(state.Usage, state.WriteWeighting, state.ReadWeighting,
		free_gates, heads, slots,
		u.nextUsage, u.allocWeighting, u.indices, u.usageDerivative)

	if cache != nil {
		cache.UsageDerivative = append([]float64(nil), u.usageDerivative...)
		cache.NextUsage = append([]float64(nil), u.nextUsage...)
		cache.AllocWeighting = append([]float64(nil), u.allocWeighting...)
		cache.AllocOrder = append([]int(nil), u.indices...)
		cache.AllocPrefix = make([]float64, slots)
		cumulative := 1.0
		for i, slot := range u.indices {
			cache.AllocPrefix[i] = cumulative
			cumulative *= u.nextUsage[slot]
		}
	}

	contentWeighting(state.Memory, slots, width, write_key, write_strength,
		u.options.MagnitudeFloor, u.writeContent, u.scores)

	if cache != nil {
		cache.WriteContent = append([]float64(nil), u.writeContent...)
	}

	for slot := 0; slot < slots; slot++ {
		u.writeWeighting[slot] = write_gate * (alloc_gate*u.allocWeighting[slot] + (1-alloc_gate)*u.writeContent[slot])
	}

	for slot := 0; slot < slots; slot++ {
		weight := u.writeWeighting[slot]
		row := state.Memory[slot*width : (slot+1)*width]
		for feature := 0; feature < width; feature++ {
			row[feature] = row[feature]*(1-weight*u.eraseVector[feature]) + weight*write_vector[feature]
		}
	}

	if cache != nil {
		cache.NewMemory = append([]float64(nil), state.Memory...)
		cache.WriteWeighting = append([]float64(nil), u.writeWeighting...)
	}

	for head := 0; head < heads; head++ {

		key := signals[layout.ReadKeys+head*width : layout.ReadKeys+(head+1)*width]
		strength := oneplus(signals[layout.ReadStrengths+head])
		row_weights := state.ReadWeighting[head*slots : (head+1)*slots]

		contentWeighting(state.Memory, slots, width, key, strength, u.options.MagnitudeFloor, row_weights, u.scores)

		for feature := 0; feature < width; feature++ {
			u.readVector[feature] = 0
		}
		for slot := 0; slot < slots; slot++ {
			weight := row_weights[slot]
			memory_row := state.Memory[slot*width : (slot+1)*width]
			for feature := 0; feature < width; feature++ {
				u.readVector[feature] += weight * memory_row[feature]
			}
		}
		copy(readout[head*width:(head+1)*width], u.readVector)

	}

	if cache != nil {
		cache.ReadWeighting = append([]float64(nil), state.ReadWeighting...)
	}

	copy(state.Usage, u.nextUsage)
	copy(state.WriteWeighting, u.writeWeighting)
	return nil

}

func (u *Unit) stepDNC(state *State, signals []float64, readout []float64,
	slots, width, heads int, layout SignalLayout, cache *StepCache) error {

	write_key := signals[layout.WriteKey : layout.WriteKey+width]
	write_strength := oneplus(signals[layout.WriteStrength])
	alloc_gate := sigmoid(signals[layout.AllocGate])
	write_gate := sigmoid(signals[layout.WriteGate])
	free_gates := signals[layout.FreeGates : layout.FreeGates+heads]
	for i := 0; i < width; i++ {
		u.eraseVector[i] = sigmoid(signals[layout.EraseVector+i])
	}
	write_vector := signals[layout.WriteVector : layout.WriteVector+width]

	if cache != nil {
		cache.Signals = append([]float64(nil), signals[:layout.Count]...)
		cache.PrevState = state.Clone()
		cache.Temporal = true
		cache.WriteStrength = write_strength
		cache.AllocGate = alloc_gate
		cache.WriteGate = write_gate
		cache.FreeGates = make([]float64, heads)
		for head := 0; head < heads; head++ {
			cache.FreeGates[head] = sigmoid(free_gates[head])
		}
		cache.Erase = append([]float64(nil), u.eraseVector...)
		cache.ReadStrengths = make([]float64, heads)
		for head := 0; head < heads; head++ {
			cache.ReadStrengths[head] = oneplus(signals[layout.ReadStrengths+head])
		}
		cache.DNCReadForward = make([]float64, heads*slots)
		cache.DNCReadBackward = make([]float64, heads*slots)
		cache.DNCReadContent = make([]float64, heads*slots)
		cache.DNCReadModes = make([]float64, heads*3)
	}

	usageAllocation(state.Usage, state.WriteWeighting, state.ReadWeighting,
		free_gates, heads, slots,
		u.nextUsage, u.allocWeighting, u.indices, u.usageDerivative)

	contentWeighting(state.Memory, slots, width, write_key, write_strength,
		u.options.MagnitudeFloor, u.writeContent, u.scores)

	for slot := 0; slot < slots; slot++ {
		u.writeWeighting[slot] = write_gate * (alloc_gate*u.allocWeighting[slot] + (1-alloc_gate)*u.writeContent[slot])
	}

	if cache != nil {
		cache.UsageDerivative = append([]float64(nil), u.usageDerivative...)
		cache.NextUsage = append([]float64(nil), u.nextUsage...)
		cache.AllocWeighting = append([]float64(nil), u.allocWeighting...)
		cache.AllocOrder = append([]int(nil), u.indices...)
		cache.AllocPrefix = make([]float64, slots)
		cumulative := 1.0
		for i, slot := range u.indices {
			cache.AllocPrefix[i] = cumulative
			cumulative *= u.nextUsage[slot]
		}
		cache.WriteContent = append([]float64(nil), u.writeContent...)
		cache.WriteWeighting = append([]float64(nil), u.writeWeighting...)
	}

	for slot := 0; slot < slots; slot++ {
		weight := u.writeWeighting[slot]
		row := state.Memory[slot*width : (slot+1)*width]
		for feature := 0; feature < width; feature++ {
			row[feature] = row[feature]*(1-weight*u.eraseVector[feature]) + weight*write_vector[feature]
		}
	}
	if cache != nil {
		cache.NewMemory = append([]float64(nil), state.Memory...)
	}

	// Temporal link matrix and precedence.
	sum_write := 0.0
	for slot := 0; slot < slots; slot++ {
		sum_write += u.writeWeighting[slot]
	}
	for slot := 0; slot < slots; slot++ {
		u.nextPrecedence[slot] = (1-sum_write)*state.Precedence[slot] + u.writeWeighting[slot]
	}
	for row := 0; row < slots; row++ {
		for col := 0; col < slots; col++ {
			index := row*slots + col
			if row == col {
				u.nextLinkMatrix[index] = 0
			} else {
				updated := (1-u.writeWeighting[row]-u.writeWeighting[col])*state.LinkMatrix[index] +
					u.writeWeighting[row]*state.Precedence[col]
				u.nextLinkMatrix[index] = updated
			}
		}
	}
	if cache != nil {
		cache.NewPrecedence = append([]float64(nil), u.nextPrecedence...)
		cache.NewLinkMatrix = append([]float64(nil), u.nextLinkMatrix...)
	}

	for head := 0; head < heads; head++ {
		pre_read := state.ReadWeighting[head*slots : (head+1)*slots]
		for col := 0; col < slots; col++ {
			forward := 0.0
			backward := 0.0
			for row := 0; row < slots; row++ {
				forward += pre_read[row] * u.nextLinkMatrix[row*slots+col]
				backward += pre_read[row] * u.nextLinkMatrix[col*slots+row]
			}
			u.readForward[col] = forward
			u.readBackward[col] = backward
		}

		key := signals[layout.ReadKeys+head*width : layout.ReadKeys+(head+1)*width]
		strength := oneplus(signals[layout.ReadStrengths+head])
		contentWeighting(state.Memory, slots, width, key, strength,
			u.options.MagnitudeFloor, u.writeContent, u.scores)

		modes := signals[layout.ReadModes+head*3 : layout.ReadModes+head*3+3]
		softmax(modes, u.readModes)
		if cache != nil {
			copy(cache.DNCReadForward[head*slots:(head+1)*slots], u.readForward)
			copy(cache.DNCReadBackward[head*slots:(head+1)*slots], u.readBackward)
			copy(cache.DNCReadContent[head*slots:(head+1)*slots], u.writeContent[:slots])
			copy(cache.DNCReadModes[head*3:head*3+3], u.readModes)
		}
		row_weights := state.ReadWeighting[head*slots : (head+1)*slots]
		for slot := 0; slot < slots; slot++ {
			row_weights[slot] = u.readModes[0]*u.readBackward[slot] +
				u.readModes[1]*u.writeContent[slot] +
				u.readModes[2]*u.readForward[slot]
		}
		for feature := 0; feature < width; feature++ {
			u.readVector[feature] = 0
		}
		for slot := 0; slot < slots; slot++ {
			weight := row_weights[slot]
			memory_row := state.Memory[slot*width : (slot+1)*width]
			for feature := 0; feature < width; feature++ {
				u.readVector[feature] += weight * memory_row[feature]
			}
		}
		copy(readout[head*width:(head+1)*width], u.readVector)
	}

	if cache != nil {
		cache.ReadWeighting = append([]float64(nil), state.ReadWeighting...)
	}

	copy(state.Usage, u.nextUsage)
	copy(state.WriteWeighting, u.writeWeighting)
	copy(state.Precedence, u.nextPrecedence)
	copy(state.LinkMatrix, u.nextLinkMatrix)
	return nil

}

func (u *Unit) stepMulti(state *State, signals []float64, readout []float64,
	slots, width, heads, write_heads int, layout SignalLayout, cache *StepCache) error {

	if cache != nil {
		cache.Signals = append([]float64(nil), signals[:layout.Count]...)
		cache.PrevState = state.Clone()
		cache.Multi = true
		cache.WriteHeads = write_heads
	}

	for h := 0; h < write_heads; h++ {
		u.writeGates[h] = sigmoid(signals[layout.WriteGate+h])
		u.allocGates[h] = sigmoid(signals[layout.AllocGate+h])
	}
	for r := 0; r < heads; r++ {
		u.freeGatesSig[r] = sigmoid(signals[layout.FreeGates+r])
	}
	for h := 0; h < write_heads; h++ {
		for k := 0; k < width; k++ {
			u.eraseVector[h*width+k] = sigmoid(signals[layout.EraseVector+h*width+k])
		}
	}

	if cache != nil {
		cache.WriteGates = append([]float64(nil), u.writeGates...)
		cache.AllocGates = append([]float64(nil), u.allocGates...)
		cache.FreeGates = append([]float64(nil), u.freeGatesSig...)
		cache.MultiErase = append([]float64(nil), u.eraseVector...)
		cache.MultiWriteStrengths = make([]float64, write_heads)
		for h := 0; h < write_heads; h++ {
			cache.MultiWriteStrengths[h] = oneplus(signals[layout.WriteStrength+h])
		}
	}

	usageAllocationMulti(state.Usage, state.WriteWeighting, state.ReadWeighting,
		u.freeGatesSig, u.writeGates, write_heads, heads, slots,
		u.nextUsage, u.allocWeighting, u.indices, u.usageWork,
		u.usageWorkHistory, u.preWriteCombined, u.usageDerivative)

	if cache != nil {
		cache.UsageDerivative = append([]float64(nil), u.usageDerivative...)
		cache.NextUsage = append([]float64(nil), u.nextUsage...)
		cache.AllocWeighting = append([]float64(nil), u.allocWeighting...)
		cache.MultiUsageWork = append([]float64(nil), u.usageWorkHistory...)
	}

	for h := 0; h < write_heads; h++ {
		key := signals[layout.WriteKey+h*width : layout.WriteKey+(h+1)*width]
		strength := oneplus(signals[layout.WriteStrength+h])
		contentWeighting(state.Memory, slots, width, key, strength,
			u.options.MagnitudeFloor,
			u.writeContent[h*slots:(h+1)*slots], u.scores)
	}
	if cache != nil {
		cache.WriteContent = append([]float64(nil), u.writeContent...)
	}
	for h := 0; h < write_heads; h++ {
		for slot := 0; slot < slots; slot++ {
			index := h*slots + slot
			u.writeWeighting[index] = u.writeGates[h] * (u.allocGates[h]*u.allocWeighting[index] + (1-u.allocGates[h])*u.writeContent[index])
		}
	}

	for slot := 0; slot < slots; slot++ {
		for feature := 0; feature < width; feature++ {
			erase_prod := 1.0
			write_sum := 0.0
			for h := 0; h < write_heads; h++ {
				weight := u.writeWeighting[h*slots+slot]
				erase_prod *= 1 - weight*u.eraseVector[h*width+feature]
				write_sum += weight * signals[layout.WriteVector+h*width+feature]
			}
			state.Memory[slot*width+feature] = state.Memory[slot*width+feature]*erase_prod + write_sum
		}
	}

	if cache != nil {
		cache.NewMemory = append([]float64(nil), state.Memory...)
		cache.WriteWeighting = append([]float64(nil), u.writeWeighting...)
		cache.ReadStrengths = make([]float64, heads)
	}

	for head := 0; head < heads; head++ {
		key := signals[layout.ReadKeys+head*width : layout.ReadKeys+(head+1)*width]
		strength := oneplus(signals[layout.ReadStrengths+head])
		if cache != nil {
			cache.ReadStrengths[head] = strength
		}
		row_weights := state.ReadWeighting[head*slots : (head+1)*slots]
		contentWeighting(state.Memory, slots, width, key, strength,
			u.options.MagnitudeFloor, row_weights, u.scores)
		for feature := 0; feature < width; feature++ {
			u.readVector[feature] = 0
		}
		for slot := 0; slot < slots; slot++ {
			weight := row_weights[slot]
			memory_row := state.Memory[slot*width : (slot+1)*width]
			for feature := 0; feature < width; feature++ {
				u.readVector[feature] += weight * memory_row[feature]
			}
		}
		copy(readout[head*width:(head+1)*width], u.readVector)
	}

	if cache != nil {
		cache.ReadWeighting = append([]float64(nil), state.ReadWeighting...)
	}

	copy(state.Usage, u.nextUsage)
	copy(state.WriteWeighting, u.writeWeighting)
	return nil

}

// EncodeState serializes a state with a format/version envelope.
func (u *Unit) EncodeState(state State) ([]byte, error) {

	if err := u.validateState(&state); err != nil {
		return nil, err
	}
	return json.Marshal(stateSnapshot{
		Format:  stateFormat,
		Version: stateVersion,
		State:   state,
	})

}

// DecodeState validates and restores a state encoded by EncodeState.
func (u *Unit) DecodeState(data []byte) (State, error) {

	var snapshot stateSnapshot
	if err := json.Unmarshal(data, &snapshot); err != nil {
		return State{}, fmt.Errorf("memory.Unit.DecodeState: %s", err.Error())
	}
	if snapshot.Format != stateFormat {
		return State{}, fmt.Errorf("memory.Unit.DecodeState: unexpected format %q", snapshot.Format)
	}
	if snapshot.Version != stateVersion {
		return State{}, fmt.Errorf("memory.Unit.DecodeState: unsupported version %d", snapshot.Version)
	}
	if err := u.validateState(&snapshot.State); err != nil {
		return State{}, err
	}
	for _, values := range [][]float64{snapshot.State.Memory, snapshot.State.Usage,
		snapshot.State.WriteWeighting, snapshot.State.ReadWeighting,
		snapshot.State.Precedence, snapshot.State.LinkMatrix} {
		for _, value := range values {
			if math.IsNaN(value) || math.IsInf(value, 0) {
				return State{}, fmt.Errorf("memory.Unit.DecodeState: non-finite state value")
			}
		}
	}
	for _, value := range snapshot.State.Usage {
		if value < 0 || value > 1 {
			return State{}, fmt.Errorf("memory.Unit.DecodeState: usage value %v out of range", value)
		}
	}
	return snapshot.State.Clone(), nil

}

type stateSnapshot struct {
	Format  string `json:"format"`
	Version int    `json:"version"`
	State   State  `json:"state"`
}
