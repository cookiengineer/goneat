package memory

import "math"
import "reflect"
import "testing"

func almostEqual(a, b, tolerance float64) bool {
	return math.Abs(a-b) <= tolerance
}

func defaultOptions() Options {
	return Options{MemoryLength: 4, MemoryWidth: 2, ReadHeads: 1, Seed: 7}
}

func testUnit(t *testing.T, options Options) (*Unit, State) {

	t.Helper()
	unit, err := New(options)
	if err != nil {
		t.Fatalf("New: %v", err)
	}
	return unit, unit.NewState()

}

func rawSignals(layout SignalLayout) []float64 {
	return make([]float64, layout.Count)
}

func setWrite(signals []float64, layout SignalLayout, width int, key, vector []float64, erase, gate, alloc float64) {

	for i := 0; i < width; i++ {

		signals[layout.WriteKey+i] = key[i]
		signals[layout.WriteVector+i] = vector[i]
		signals[layout.EraseVector+i] = erase

	}
	signals[layout.WriteStrength] = 0
	signals[layout.AllocGate] = alloc
	signals[layout.WriteGate] = gate

}

func setReadHead(signals []float64, layout SignalLayout, width, head int, key []float64, strength float64) {

	for i := 0; i < width; i++ {
		signals[layout.ReadKeys+head*width+i] = key[i]
	}
	signals[layout.ReadStrengths+head] = strength

}

func TestOptionsValidation(t *testing.T) {

	cases := []Options{
		{MemoryLength: 0, MemoryWidth: 1, ReadHeads: 1},
		{MemoryLength: 1, MemoryWidth: 0, ReadHeads: 1},
		{MemoryLength: 1, MemoryWidth: 1, ReadHeads: 0},
	}
	for _, options := range cases {
		if _, err := New(options); err == nil {
			t.Fatalf("New(%+v) succeeded, want error", options)
		}
	}

}

func TestSignalLayout(t *testing.T) {

	unit, _ := testUnit(t, Options{MemoryLength: 8, MemoryWidth: 4, ReadHeads: 2})
	layout := unit.Layout()

	want_count := (3+2)*4 + 3 + 2*2
	if layout.Count != want_count {
		t.Fatalf("Count=%d, want %d", layout.Count, want_count)
	}
	if layout.WriteKey != 0 ||
		layout.WriteStrength != 4 ||
		layout.EraseVector != 5 ||
		layout.WriteVector != 9 ||
		layout.AllocGate != 13 ||
		layout.WriteGate != 14 ||
		layout.ReadKeys != 15 ||
		layout.ReadStrengths != 23 ||
		layout.FreeGates != 25 {
		t.Fatalf("unexpected layout: %+v", layout)
	}

}

func TestADNCInitialization(t *testing.T) {

	options := ADNCOptions(4, 2, 2, 7)
	unit, _ := testUnit(t, options)
	state := unit.NewState()
	second := unit.NewState()
	if reflect.DeepEqual(state, second) != true {
		t.Fatalf("ADNC NewState is not deterministic")
	}
	for _, value := range state.Memory {
		if almostEqual(value, 1.0/8.0, 1e-12) != true {
			t.Fatalf("ADNC memory fill=%v, want 0.125", value)
		}
	}
	for _, value := range state.WriteWeighting {
		if value < 0 || value >= 0.25 {
			t.Fatalf("write weighting %v outside [0, 1/N)", value)
		}
	}
	for _, value := range state.ReadWeighting {
		if value < 0 || value >= 0.25 {
			t.Fatalf("read weighting %v outside [0, 1/N)", value)
		}
	}

}

func TestMagnitudeFloorSuppressesSpillover(t *testing.T) {

	build := func(floor float64) []float64 {

		options := Options{MemoryLength: 4, MemoryWidth: 2, ReadHeads: 1, Seed: 5, MagnitudeFloor: floor}
		unit, state := testUnit(t, options)
		layout := unit.Layout()
		signals := rawSignals(layout)
		readout := make([]float64, unit.ReadoutSize())
		setWrite(signals, layout, 2, []float64{1, 0}, []float64{1, 0}, 10, 10, 10)
		setReadHead(signals, layout, 2, 0, []float64{1, 0}, 10)
		if err := unit.Step(&state, signals, readout); err != nil {
			t.Fatalf("Step: %v", err)
		}
		return readout

	}

	strict := build(0)
	damped := build(1e-3)
	if strict[0] > 0.5 {
		t.Fatalf("expected strict cosine spillover, got %v", strict[0])
	}
	if damped[0] < 0.9 {
		t.Fatalf("expected damped readout to recover written row, got %v", damped[0])
	}

}

func TestInitialStateDeterministic(t *testing.T) {

	unit, _ := testUnit(t, defaultOptions())
	first := unit.NewState()
	second := unit.NewState()

	if reflect.DeepEqual(first, second) != true {
		t.Fatalf("NewState is not deterministic")
	}
	if len(first.Memory) != 8 || len(first.Usage) != 4 || len(first.WriteWeighting) != 4 || len(first.ReadWeighting) != 4 {
		t.Fatalf("unexpected state lengths: %+v", first)
	}
	for _, value := range first.Memory {
		if value != 0 {
			t.Fatalf("initial memory must be zero, got %v", value)
		}
	}

}

func TestWriteThenRead(t *testing.T) {

	unit, state := testUnit(t, defaultOptions())
	layout := unit.Layout()
	signals := rawSignals(layout)
	readout := make([]float64, unit.ReadoutSize())

	setWrite(signals, layout, 2, []float64{1, 0}, []float64{1, 0}, 100, 100, 100)
	setReadHead(signals, layout, 2, 0, []float64{1, 0}, 10)
	if err := unit.Step(&state, signals, readout); err != nil {
		t.Fatalf("Step: %v", err)
	}

	if readout[0] < 0.9 || math.Abs(readout[1]) > 0.1 {
		t.Fatalf("unexpected readout %v", readout)
	}
	if almostEqual(state.Memory[0], 1, 1e-3) != true || almostEqual(state.Memory[1], 0, 1e-3) != true {
		t.Fatalf("unexpected memory row %v", state.Memory[:2])
	}
	sum := 0.0
	for _, weight := range state.ReadWeighting {
		sum += weight
	}
	if almostEqual(sum, 1, 1e-9) != true {
		t.Fatalf("read weighting sum=%v, want 1", sum)
	}

}

func TestEraseAndOverwrite(t *testing.T) {

	unit, state := testUnit(t, defaultOptions())
	layout := unit.Layout()
	signals := rawSignals(layout)
	readout := make([]float64, unit.ReadoutSize())

	setWrite(signals, layout, 2, []float64{1, 0}, []float64{1, 0}, 100, 100, 100)
	if err := unit.Step(&state, signals, readout); err != nil {
		t.Fatalf("write: %v", err)
	}

	// Content-addressed write with full erase into the existing matching slot.
	signals = rawSignals(layout)
	setWrite(signals, layout, 2, []float64{1, 0}, []float64{0, 0}, 100, 100, -10)
	signals[layout.WriteStrength] = 10
	if err := unit.Step(&state, signals, readout); err != nil {
		t.Fatalf("erase: %v", err)
	}
	if almostEqual(state.Memory[0], 0, 1e-3) != true {
		t.Fatalf("expected erased memory, got row %v", state.Memory[:2])
	}

	signals = rawSignals(layout)
	setWrite(signals, layout, 2, []float64{1, 0}, []float64{0, 1}, 100, 100, 100)
	if err := unit.Step(&state, signals, readout); err != nil {
		t.Fatalf("overwrite: %v", err)
	}
	found := false
	for slot := 0; slot < 4; slot++ {

		row := state.Memory[slot*2 : (slot+1)*2]
		if almostEqual(row[0], 0, 1e-3) == true && almostEqual(row[1], 1, 1e-3) == true {
			found = true
		}

	}
	if found != true {
		t.Fatalf("expected overwrite into an unused slot, got memory %v", state.Memory)
	}

}

func TestUsageAllocationRotatesSlots(t *testing.T) {

	unit, state := testUnit(t, defaultOptions())
	layout := unit.Layout()
	signals := rawSignals(layout)
	readout := make([]float64, unit.ReadoutSize())

	setWrite(signals, layout, 2, []float64{1, 0}, []float64{1, 0}, 100, 100, 100)
	if err := unit.Step(&state, signals, readout); err != nil {
		t.Fatalf("step 1: %v", err)
	}

	setWrite(signals, layout, 2, []float64{0, 1}, []float64{0, 1}, 100, 100, 100)
	if err := unit.Step(&state, signals, readout); err != nil {
		t.Fatalf("step 2: %v", err)
	}
	if state.Usage[0] <= state.Usage[1] {
		t.Fatalf("expected slot 0 usage from first write, usage=%v", state.Usage)
	}
	if state.Memory[2] > 0.1 || state.Memory[3] < 0.9 {
		t.Fatalf("expected slot 1 to be allocated second, memory=%v", state.Memory[:4])
	}

	for _, value := range state.Usage {
		if value < 0 || value > 1 {
			t.Fatalf("usage out of range: %v", state.Usage)
		}
	}

}

func TestMultipleReadHeads(t *testing.T) {

	options := Options{MemoryLength: 4, MemoryWidth: 2, ReadHeads: 2, Seed: 3}
	unit, state := testUnit(t, options)
	layout := unit.Layout()
	readout := make([]float64, unit.ReadoutSize())

	signals := rawSignals(layout)
	setWrite(signals, layout, 2, []float64{1, 0}, []float64{1, 0}, 100, 100, 100)
	if err := unit.Step(&state, signals, readout); err != nil {
		t.Fatalf("write 1: %v", err)
	}
	signals = rawSignals(layout)
	setWrite(signals, layout, 2, []float64{0, 1}, []float64{0, 1}, 100, 100, 100)
	if err := unit.Step(&state, signals, readout); err != nil {
		t.Fatalf("write 2: %v", err)
	}

	signals = rawSignals(layout)
	setReadHead(signals, layout, 2, 0, []float64{1, 0}, 10)
	setReadHead(signals, layout, 2, 1, []float64{0, 1}, 10)
	if err := unit.Step(&state, signals, readout); err != nil {
		t.Fatalf("read: %v", err)
	}
	if readout[0] < 0.9 || math.Abs(readout[1]) > 0.1 {
		t.Fatalf("head 0 readout %v", readout[:2])
	}
	if readout[3] < 0.9 || math.Abs(readout[2]) > 0.1 {
		t.Fatalf("head 1 readout %v", readout[2:])
	}

}

func TestLongHorizonStability(t *testing.T) {

	options := Options{MemoryLength: 8, MemoryWidth: 4, ReadHeads: 2, Seed: 11}
	unit, state := testUnit(t, options)
	layout := unit.Layout()
	readout := make([]float64, unit.ReadoutSize())
	rng := uint64(12345)

	next := func() float64 {

		rng = rng*6364136223846793005 + 1442695040888963407
		return float64(int64(rng>>11)%2001-1000) / 1000

	}

	for step := 0; step < 1000; step++ {

		signals := rawSignals(layout)
		for i := range signals {
			signals[i] = next() * 5
		}
		if err := unit.Step(&state, signals, readout); err != nil {
			t.Fatalf("step %d: %v", step, err)
		}
		for _, value := range state.Memory {
			if math.IsNaN(value) || math.IsInf(value, 0) {
				t.Fatalf("step %d: non-finite memory value", step)
			}
		}
		for _, value := range readout {
			if math.IsNaN(value) || math.IsInf(value, 0) {
				t.Fatalf("step %d: non-finite readout", step)
			}
		}
		for _, value := range state.Usage {
			if value < 0 || value > 1 || math.IsNaN(value) {
				t.Fatalf("step %d: invalid usage %v", step, value)
			}
		}
		for head := 0; head < options.ReadHeads; head++ {

			sum := 0.0
			for slot := 0; slot < options.MemoryLength; slot++ {

				weight := state.ReadWeighting[head*options.MemoryLength+slot]
				if weight < 0 || math.IsNaN(weight) {
					t.Fatalf("step %d: invalid read weight %v", step, weight)
				}
				sum += weight

			}
			if almostEqual(sum, 1, 1e-9) != true {
				t.Fatalf("step %d: read weight sum %v", step, sum)
			}

		}

	}

}

func TestSnapshotRoundTripReplay(t *testing.T) {

	unit, state := testUnit(t, defaultOptions())
	layout := unit.Layout()
	readout := make([]float64, unit.ReadoutSize())

	signals := rawSignals(layout)
	setWrite(signals, layout, 2, []float64{1, 0}, []float64{0.5, -0.25}, 100, 100, 100)
	if err := unit.Step(&state, signals, readout); err != nil {
		t.Fatalf("write: %v", err)
	}

	encoded, err := unit.EncodeState(state)
	if err != nil {
		t.Fatalf("EncodeState: %v", err)
	}
	decoded, err := unit.DecodeState(encoded)
	if err != nil {
		t.Fatalf("DecodeState: %v", err)
	}
	if reflect.DeepEqual(state, decoded) != true {
		t.Fatalf("decoded state differs")
	}

	next_signals := rawSignals(layout)
	setReadHead(next_signals, layout, 2, 0, []float64{1, 0}, 10)
	setWrite(next_signals, layout, 2, []float64{1, 0}, []float64{0.1, 0.2}, 100, 100, 100)

	first_out := make([]float64, unit.ReadoutSize())
	second_out := make([]float64, unit.ReadoutSize())
	if err := unit.Step(&state, next_signals, first_out); err != nil {
		t.Fatalf("step original: %v", err)
	}
	if err := unit.Step(&decoded, next_signals, second_out); err != nil {
		t.Fatalf("step decoded: %v", err)
	}
	if reflect.DeepEqual(first_out, second_out) != true || reflect.DeepEqual(state, decoded) != true {
		t.Fatalf("replay diverged: %v vs %v", first_out, second_out)
	}

	// Corrupt envelopes are rejected.
	if _, err := unit.DecodeState([]byte(`{"format":"wrong","version":1}`)); err == nil {
		t.Fatalf("expected format error")
	}

}

func TestInvalidStepDoesNotMutateState(t *testing.T) {

	unit, state := testUnit(t, defaultOptions())
	before := state.Clone()
	layout := unit.Layout()
	readout := make([]float64, unit.ReadoutSize())

	short_signals := make([]float64, layout.Count-1)
	if err := unit.Step(&state, short_signals, readout); err == nil {
		t.Fatalf("expected signal length error")
	}
	if reflect.DeepEqual(before, state) != true {
		t.Fatalf("state mutated on invalid signals")
	}

	signals := rawSignals(layout)
	short_readout := make([]float64, unit.ReadoutSize()-1)
	if err := unit.Step(&state, signals, short_readout); err == nil {
		t.Fatalf("expected readout length error")
	}
	if reflect.DeepEqual(before, state) != true {
		t.Fatalf("state mutated on invalid readout")
	}

	wrong := State{Memory: make([]float64, 1)}
	if err := unit.Step(&wrong, signals, readout); err == nil {
		t.Fatalf("expected state shape error")
	}

}

func TestMultiWriteLayoutAndWriteRead(t *testing.T) {

	options := Options{
		MemoryLength:   4,
		MemoryWidth:    2,
		ReadHeads:      1,
		WriteHeads:     2,
		Seed:           5,
		Initialization: InitializationADNC,
		MagnitudeFloor: 1e-3,
	}
	unit, state := testUnit(t, options)
	layout := unit.Layout()
	if layout.WriteHeads != 2 {
		t.Fatalf("layout write heads=%d, want 2", layout.WriteHeads)
	}
	want_count := 1*(2+2) + 2*(3+3*2)
	if layout.Count != want_count {
		t.Fatalf("multi-write layout count=%d, want %d", layout.Count, want_count)
	}
	if layout.AllocGate != 0 || layout.FreeGates != 2 || layout.WriteGate != 3 ||
		layout.WriteKey != 5 || layout.WriteStrength != 9 || layout.WriteVector != 11 ||
		layout.EraseVector != 15 || layout.ReadKeys != 19 || layout.ReadStrengths != 21 {
		t.Fatalf("unexpected multi-write layout: %+v", layout)
	}
	if len(state.WriteWeighting) != 2*4 {
		t.Fatalf("write weighting length=%d, want 8", len(state.WriteWeighting))
	}

	signals := rawSignals(layout)
	readout := make([]float64, unit.ReadoutSize())

	// Two write heads write [1,0] and [0,1] into separate allocated slots.
	setMultiWrite := func(head int, key, vector []float64, erase, gate, alloc float64) {

		signals[layout.AllocGate+head] = alloc
		signals[layout.WriteGate+head] = gate
		signals[layout.WriteStrength+head] = 0
		for i := 0; i < 2; i++ {

			signals[layout.WriteKey+head*2+i] = key[i]
			signals[layout.WriteVector+head*2+i] = vector[i]
			signals[layout.EraseVector+head*2+i] = erase

		}

	}
	setMultiWrite(0, []float64{1, 0}, []float64{1, 0}, 100, 100, 100)
	setMultiWrite(1, []float64{0, 1}, []float64{0, 1}, 100, 100, 100)
	setReadHead(signals, layout, 2, 0, []float64{1, 0}, 10)
	if err := unit.Step(&state, signals, readout); err != nil {
		t.Fatalf("Step multi-write: %v", err)
	}
	if readout[0] < 0.8 || almostEqual(readout[1], 0, 5e-2) != true {
		t.Fatalf("multi-write readout=%v", readout)
	}
	found_first := false
	found_second := false
	for slot := 0; slot < 4; slot++ {

		row := state.Memory[slot*2 : (slot+1)*2]
		if row[0] > 0.5 && row[1] < 0.2 {
			found_first = true
		}
		if row[1] > 0.5 && row[0] < 0.2 {
			found_second = true
		}

	}
	if found_first != true || found_second != true {
		t.Fatalf("multi-write memory=%v", state.Memory)
	}

}
