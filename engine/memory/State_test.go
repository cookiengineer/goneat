package memory

import "math"
import "testing"

func dncBackwardFixture() (Options, State, []float64, []float64, State) {

	options := Options{
		MemoryLength:   2,
		MemoryWidth:    1,
		ReadHeads:      1,
		Seed:           7,
		Initialization: InitializationADNC,
		MagnitudeFloor: 1e-3,
		TemporalLinks:  true,
	}
	state := State{
		Memory:         []float64{0.3, -0.2},
		Usage:          []float64{0.2, 0.5},
		WriteWeighting: []float64{0.4, 0.1},
		ReadWeighting:  []float64{0.6, 0.4},
		Precedence:     []float64{0.3, 0.2},
		LinkMatrix:     []float64{0, 0.35, 0.25, 0},
	}
	unit, _ := New(options)
	layout := unit.Layout()
	signals := make([]float64, layout.Count)
	for i := range signals {
		signals[i] = 0.35*math.Sin(float64(i)*1.4+0.3) + 0.07*math.Cos(float64(i)*0.8)
	}
	target := []float64{0.25}
	dNext := State{
		Memory:         []float64{0.12, -0.07},
		Usage:          []float64{0.08, 0.11},
		WriteWeighting: []float64{0.05, -0.03},
		ReadWeighting:  []float64{0.09, -0.04},
		Precedence:     []float64{0.06, -0.02},
		LinkMatrix:     []float64{0, 0.04, -0.05, 0},
	}
	return options, state, signals, target, dNext

}

func TestDNCStepBackwardGradients(t *testing.T) {

	options, state, signals, target, dNext := dncBackwardFixture()
	unit, err := New(options)
	if err != nil {
		t.Fatalf("New: %v", err)
	}
	work := state.Clone()
	readout := make([]float64, unit.ReadoutSize())
	cache, err := unit.StepCached(&work, signals, readout)
	if err != nil {
		t.Fatalf("StepCached: %v", err)
	}
	dPrev := state.Clone()
	dSignals := make([]float64, unit.Layout().Count)
	if err := unit.StepBackward(cache, target, &dNext, &dPrev, dSignals); err != nil {
		t.Fatalf("StepBackward: %v", err)
	}

	lossAt := func(s State, sig []float64) float64 {

		out := make([]float64, unit.ReadoutSize())
		if err := unit.Step(&s, sig, out); err != nil {
			panic(err)
		}
		loss := out[0] * target[0]
		for i := range s.Memory {
			loss += s.Memory[i] * dNext.Memory[i]
		}
		for i := range s.Usage {
			loss += s.Usage[i] * dNext.Usage[i]
		}
		for i := range s.WriteWeighting {
			loss += s.WriteWeighting[i] * dNext.WriteWeighting[i]
		}
		for i := range s.ReadWeighting {
			loss += s.ReadWeighting[i] * dNext.ReadWeighting[i]
		}
		for i := range s.Precedence {
			loss += s.Precedence[i] * dNext.Precedence[i]
		}
		for i := range s.LinkMatrix {
			loss += s.LinkMatrix[i] * dNext.LinkMatrix[i]
		}
		return loss

	}

	const epsilon = 1e-6
	const tolerance = 8e-5

	for i := range signals {

		perturbed := append([]float64(nil), signals...)
		perturbed[i] += epsilon
		high := lossAt(state.Clone(), perturbed)
		perturbed[i] -= 2 * epsilon
		low := lossAt(state.Clone(), perturbed)
		numeric := (high - low) / (2 * epsilon)
		if almostEqual(dSignals[i], numeric, tolerance) != true {
			t.Fatalf("signal %d: analytic %v numeric %v", i, dSignals[i], numeric)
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
	check("memory", state.Memory, dPrev.Memory, func(values []float64) State {

		s := state.Clone()
		s.Memory = append([]float64(nil), values...)
		return s

	})
	check("usage", state.Usage, dPrev.Usage, func(values []float64) State {

		s := state.Clone()
		s.Usage = append([]float64(nil), values...)
		return s

	})
	check("write", state.WriteWeighting, dPrev.WriteWeighting, func(values []float64) State {

		s := state.Clone()
		s.WriteWeighting = append([]float64(nil), values...)
		return s

	})
	check("read", state.ReadWeighting, dPrev.ReadWeighting, func(values []float64) State {

		s := state.Clone()
		s.ReadWeighting = append([]float64(nil), values...)
		return s

	})
	check("precedence", state.Precedence, dPrev.Precedence, func(values []float64) State {

		s := state.Clone()
		s.Precedence = append([]float64(nil), values...)
		return s

	})
	check("link", state.LinkMatrix, dPrev.LinkMatrix, func(values []float64) State {

		s := state.Clone()
		s.LinkMatrix = append([]float64(nil), values...)
		return s

	})

}
