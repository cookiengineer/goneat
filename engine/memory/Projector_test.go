package memory

import "reflect"
import "testing"

func TestDNCLayoutAndInitialization(t *testing.T) {

	options := Options{
		MemoryLength:   2,
		MemoryWidth:    2,
		ReadHeads:      2,
		Seed:           3,
		Initialization: InitializationADNC,
		TemporalLinks:  true,
	}
	unit, state := testUnit(t, options)
	layout := unit.Layout()
	want_count := (3+2)*2 + 5*2 + 3
	if layout.Count != want_count {
		t.Fatalf("dnc layout count=%d, want %d", layout.Count, want_count)
	}
	if layout.WriteKey != 0 || layout.WriteStrength != 2 || layout.EraseVector != 3 ||
		layout.WriteVector != 5 || layout.AllocGate != 7 || layout.WriteGate != 8 ||
		layout.ReadKeys != 9 || layout.ReadStrengths != 13 || layout.ReadModes != 15 ||
		layout.FreeGates != 21 {
		t.Fatalf("unexpected dnc layout: %+v", layout)
	}
	for _, value := range state.Memory {
		if almostEqual(value, 0.25, 1e-12) != true {
			t.Fatalf("dnc memory fill=%v", value)
		}
	}
	if len(state.Precedence) != 2 || len(state.LinkMatrix) != 4 {
		t.Fatalf("unexpected temporal state shapes: %+v", state)
	}
	for _, value := range state.Precedence {
		if value != 0 {
			t.Fatalf("initial precedence must be zero")
		}
	}
	for _, value := range state.LinkMatrix {
		if value != 0 {
			t.Fatalf("initial link matrix must be zero")
		}
	}

}

func TestDNCLinkMatrixAndPrecedenceUpdate(t *testing.T) {

	options := Options{
		MemoryLength:   2,
		MemoryWidth:    1,
		ReadHeads:      1,
		Seed:           3,
		Initialization: InitializationZero,
		TemporalLinks:  true,
	}
	unit, state := testUnit(t, options)
	layout := unit.Layout()
	readout := make([]float64, unit.ReadoutSize())

	write := func(value float64) {

		signals := rawSignals(layout)
		signals[layout.WriteKey] = 1
		signals[layout.WriteStrength] = 0
		signals[layout.EraseVector] = 100
		signals[layout.WriteVector] = value
		signals[layout.AllocGate] = 100
		signals[layout.WriteGate] = 100
		if err := unit.Step(&state, signals, readout); err != nil {
			t.Fatalf("write: %v", err)
		}

	}
	write(1)
	write(2)

	if state.Memory[0] < 0.8 || state.Memory[1] < 1.8 {
		t.Fatalf("expected writes in slots 0 and 1, memory=%v", state.Memory)
	}
	if state.Precedence[1] < 0.8 {
		t.Fatalf("expected slot 1 precedence, got %v", state.Precedence)
	}
	if state.LinkMatrix[1*2+0] < 0.8 {
		t.Fatalf("expected link 1 <- 0, got %v", state.LinkMatrix)
	}
	if state.LinkMatrix[0] != 0 || state.LinkMatrix[3] != 0 {
		t.Fatalf("link matrix diagonal must be zero, got %v", state.LinkMatrix)
	}

}

func TestDNCReadModes(t *testing.T) {

	options := Options{
		MemoryLength:   2,
		MemoryWidth:    1,
		ReadHeads:      1,
		Seed:           3,
		Initialization: InitializationZero,
		TemporalLinks:  true,
	}
	unit, _ := testUnit(t, options)
	layout := unit.Layout()

	runMode := func(modes [3]float64, memory []float64, key float64) []float64 {

		state := State{
			Memory:         append([]float64(nil), memory...),
			Usage:          []float64{0, 0},
			WriteWeighting: []float64{0, 0},
			ReadWeighting:  []float64{1, 0},
			Precedence:     []float64{0, 0},
			LinkMatrix:     []float64{0, 0.8, 0.2, 0},
		}
		signals := rawSignals(layout)
		signals[layout.WriteGate] = -100
		signals[layout.AllocGate] = -100
		signals[layout.ReadKeys] = key
		signals[layout.ReadStrengths] = 10
		for i := 0; i < 3; i++ {
			signals[layout.ReadModes+i] = modes[i]
		}
		readout := make([]float64, unit.ReadoutSize())
		if err := unit.Step(&state, signals, readout); err != nil {
			t.Fatalf("Step: %v", err)
		}
		return readout

	}

	forward := runMode([3]float64{-100, -100, 100}, []float64{10, 20}, 1)
	if almostEqual(forward[0], 16, 1e-3) != true {
		t.Fatalf("forward readout=%v, want 16", forward)
	}
	backward := runMode([3]float64{100, -100, -100}, []float64{10, 20}, 1)
	if almostEqual(backward[0], 4, 1e-3) != true {
		t.Fatalf("backward readout=%v, want 4", backward)
	}
	content := runMode([3]float64{-100, 100, -100}, []float64{10, -20}, 1)
	if almostEqual(content[0], 10, 1e-3) != true {
		t.Fatalf("content readout=%v, want 10", content)
	}

}

func TestDNCSnapshotRoundTrip(t *testing.T) {

	options := Options{
		MemoryLength:   2,
		MemoryWidth:    1,
		ReadHeads:      1,
		Seed:           4,
		Initialization: InitializationADNC,
		TemporalLinks:  true,
	}
	unit, state := testUnit(t, options)
	layout := unit.Layout()
	readout := make([]float64, unit.ReadoutSize())
	signals := rawSignals(layout)
	signals[layout.WriteVector] = 0.5
	signals[layout.WriteGate] = 1
	signals[layout.AllocGate] = 1
	if err := unit.Step(&state, signals, readout); err != nil {
		t.Fatalf("Step: %v", err)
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
		t.Fatalf("dnc state round trip mismatch")
	}

}
