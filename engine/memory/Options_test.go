package memory

import "math"
import "testing"

func sequenceFixture() (Options, State, [][]float64, [][]float64, *State) {

	options := Options{
		MemoryLength:   3,
		MemoryWidth:    2,
		ReadHeads:      2,
		Seed:           7,
		Initialization: InitializationADNC,
		MagnitudeFloor: 1e-3,
	}
	state := State{
		Memory:         []float64{0.2, -0.1, 0.4, 0.3, -0.2, 0.5},
		Usage:          []float64{0.1, 0.4, 0.25},
		WriteWeighting: []float64{0.2, 0.5, 0.1},
		ReadWeighting:  []float64{0.2, 0.3, 0.5, 0.6, 0.2, 0.2},
	}
	unit, _ := New(options)
	layout := unit.Layout()
	steps := 3
	signals := make([][]float64, steps)
	for tick := 0; tick < steps; tick++ {

		signals[tick] = make([]float64, layout.Count)
		for i := range signals[tick] {
			signals[tick][i] = 0.25*math.Sin(float64(tick+1)*0.7+float64(i)*1.3) + 0.05
		}

	}
	readout_targets := make([][]float64, steps)
	for tick := 0; tick < steps; tick++ {

		readout_targets[tick] = make([]float64, unit.ReadoutSize())
		for i := range readout_targets[tick] {
			readout_targets[tick][i] = 0.3 * math.Cos(float64(tick)*1.1+float64(i)*0.8)
		}

	}
	dFinal := &State{
		Memory:         make([]float64, len(state.Memory)),
		Usage:          make([]float64, len(state.Usage)),
		WriteWeighting: make([]float64, len(state.WriteWeighting)),
		ReadWeighting:  make([]float64, len(state.ReadWeighting)),
	}
	for i := range dFinal.Memory {
		dFinal.Memory[i] = 0.1 * math.Sin(float64(i+1))
	}
	for i := range dFinal.Usage {
		dFinal.Usage[i] = 0.2 * math.Cos(float64(i+1))
	}
	for i := range dFinal.WriteWeighting {
		dFinal.WriteWeighting[i] = 0.15 * math.Sin(float64(i)*1.3)
	}
	for i := range dFinal.ReadWeighting {
		dFinal.ReadWeighting[i] = 0.12 * math.Cos(float64(i)*0.8)
	}
	return options, state, signals, readout_targets, dFinal

}

func TestSequenceBackwardGradients(t *testing.T) {

	options, state, signals, targets, dFinal := sequenceFixture()
	unit, err := New(options)
	if err != nil {
		t.Fatalf("New: %v", err)
	}
	steps := len(signals)
	layout := unit.Layout()

	caches := make([]*StepCache, steps)
	work := state.Clone()
	readouts := make([][]float64, steps)
	for tick := 0; tick < steps; tick++ {

		readouts[tick] = make([]float64, unit.ReadoutSize())
		cache, err := unit.StepCached(&work, signals[tick], readouts[tick])
		if err != nil {
			t.Fatalf("StepCached %d: %v", tick, err)
		}
		caches[tick] = cache

	}
	dSignals := make([][]float64, steps)
	for tick := range dSignals {
		dSignals[tick] = make([]float64, layout.Count)
	}
	dInitial, err := unit.StepSequenceBackward(caches, targets, dFinal, dSignals)
	if err != nil {
		t.Fatalf("StepSequenceBackward: %v", err)
	}

	lossAt := func(initial State, sig [][]float64) float64 {

		work := initial.Clone()
		loss := 0.0
		for tick := 0; tick < steps; tick++ {

			out := make([]float64, unit.ReadoutSize())
			if err := unit.Step(&work, sig[tick], out); err != nil {
				panic(err)
			}
			for i := range out {
				loss += out[i] * targets[tick][i]
			}

		}
		for i := range work.Memory {
			loss += work.Memory[i] * dFinal.Memory[i]
		}
		for i := range work.Usage {
			loss += work.Usage[i] * dFinal.Usage[i]
		}
		for i := range work.WriteWeighting {
			loss += work.WriteWeighting[i] * dFinal.WriteWeighting[i]
		}
		for i := range work.ReadWeighting {
			loss += work.ReadWeighting[i] * dFinal.ReadWeighting[i]
		}
		return loss

	}

	const epsilon = 1e-6
	const tolerance = 5e-5

	for tick := 0; tick < steps; tick++ {
		for i := range signals[tick] {

			perturbed := make([][]float64, steps)
			for s := range signals {
				perturbed[s] = append([]float64(nil), signals[s]...)
			}
			perturbed[tick][i] += epsilon
			high := lossAt(state, perturbed)
			perturbed[tick][i] -= 2 * epsilon
			low := lossAt(state, perturbed)
			numeric := (high - low) / (2 * epsilon)
			if almostEqual(dSignals[tick][i], numeric, tolerance) != true {
				t.Fatalf("step %d signal %d: analytic %v numeric %v", tick, i, dSignals[tick][i], numeric)
			}

		}
	}

	check := func(name string, base []float64, analytic []float64, rebuild func([]float64) State) {

		t.Helper()
		for i := range base {

			values := append([]float64(nil), base...)
			values[i] += epsilon
			high := lossAt(rebuild(values), signals)
			values[i] -= 2 * epsilon
			low := lossAt(rebuild(values), signals)
			numeric := (high - low) / (2 * epsilon)
			if almostEqual(analytic[i], numeric, tolerance) != true {
				t.Fatalf("%s[%d]: analytic %v numeric %v", name, i, analytic[i], numeric)
			}

		}

	}
	check("memory", state.Memory, dInitial.Memory, func(values []float64) State {

		s := state.Clone()
		s.Memory = append([]float64(nil), values...)
		return s

	})
	check("usage", state.Usage, dInitial.Usage, func(values []float64) State {

		s := state.Clone()
		s.Usage = append([]float64(nil), values...)
		return s

	})
	check("write", state.WriteWeighting, dInitial.WriteWeighting, func(values []float64) State {

		s := state.Clone()
		s.WriteWeighting = append([]float64(nil), values...)
		return s

	})
	check("read", state.ReadWeighting, dInitial.ReadWeighting, func(values []float64) State {

		s := state.Clone()
		s.ReadWeighting = append([]float64(nil), values...)
		return s

	})

}
