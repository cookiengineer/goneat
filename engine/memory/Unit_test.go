package memory

import "math"
import "testing"

func backwardFixture() (Options, State, []float64, []float64, State) {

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
	signals := make([]float64, layout.Count)
	for i := range signals {
		signals[i] = 0.4*math.Sin(float64(i)*1.7) + 0.1*math.Cos(float64(i)*0.6)
	}
	target := make([]float64, unit.ReadoutSize())
	for i := range target {
		target[i] = 0.3 * math.Cos(float64(i)*0.9+0.2)
	}
	dNext := State{
		Memory:         make([]float64, len(state.Memory)),
		Usage:          make([]float64, len(state.Usage)),
		WriteWeighting: make([]float64, len(state.WriteWeighting)),
		ReadWeighting:  make([]float64, len(state.ReadWeighting)),
	}
	for i := range dNext.Memory {
		dNext.Memory[i] = 0.1 * math.Sin(float64(i+1))
	}
	for i := range dNext.Usage {
		dNext.Usage[i] = 0.2 * math.Cos(float64(i+1))
	}
	for i := range dNext.WriteWeighting {
		dNext.WriteWeighting[i] = 0.15 * math.Sin(float64(i)*1.3)
	}
	for i := range dNext.ReadWeighting {
		dNext.ReadWeighting[i] = 0.12 * math.Cos(float64(i)*0.8)
	}
	return options, state, signals, target, dNext

}

func stateLoss(readout, target []float64, state State, dNext State) float64 {

	loss := 0.0
	for i := range target {
		loss += readout[i] * target[i]
	}
	for i := range state.Memory {
		loss += state.Memory[i] * dNext.Memory[i]
	}
	for i := range state.Usage {
		loss += state.Usage[i] * dNext.Usage[i]
	}
	for i := range state.WriteWeighting {
		loss += state.WriteWeighting[i] * dNext.WriteWeighting[i]
	}
	for i := range state.ReadWeighting {
		loss += state.ReadWeighting[i] * dNext.ReadWeighting[i]
	}
	return loss

}

func TestStepBackwardGradients(t *testing.T) {

	for _, floor := range []float64{0, 1e-3} {

		options, state, signals, target, dNext := backwardFixture()
		options.MagnitudeFloor = floor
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

		const epsilon = 1e-6
		const tolerance = 5e-5

		for i := range signals {

			perturbed := append([]float64(nil), signals...)
			perturbed[i] += epsilon
			high_state := state.Clone()
			high_out := make([]float64, unit.ReadoutSize())
			if err := unit.Step(&high_state, perturbed, high_out); err != nil {
				t.Fatalf("high step: %v", err)
			}
			high := stateLoss(high_out, target, high_state, dNext)

			perturbed[i] -= 2 * epsilon
			low_state := state.Clone()
			low_out := make([]float64, unit.ReadoutSize())
			if err := unit.Step(&low_state, perturbed, low_out); err != nil {
				t.Fatalf("low step: %v", err)
			}
			low := stateLoss(low_out, target, low_state, dNext)

			numeric := (high - low) / (2 * epsilon)
			if almostEqual(dSignals[i], numeric, tolerance) != true {
				t.Fatalf("floor=%v signal %d: analytic %v numeric %v", floor, i, dSignals[i], numeric)
			}

		}

		checkStateGradients := func(name string, base []float64, analytic []float64, rebuild func([]float64) State) {

			t.Helper()
			for i := range base {

				values := append([]float64(nil), base...)
				values[i] += epsilon
				high_state := rebuild(values)
				high_out := make([]float64, unit.ReadoutSize())
				if err := unit.Step(&high_state, signals, high_out); err != nil {
					t.Fatalf("high state: %v", err)
				}
				high := stateLoss(high_out, target, high_state, dNext)

				values[i] -= 2 * epsilon
				low_state := rebuild(values)
				low_out := make([]float64, unit.ReadoutSize())
				if err := unit.Step(&low_state, signals, low_out); err != nil {
					t.Fatalf("low state: %v", err)
				}
				low := stateLoss(low_out, target, low_state, dNext)

				numeric := (high - low) / (2 * epsilon)
				if almostEqual(analytic[i], numeric, tolerance) != true {
					t.Fatalf("floor=%v %s[%d]: analytic %v numeric %v", floor, name, i, analytic[i], numeric)
				}

			}

		}

		checkStateGradients("memory", state.Memory, dPrev.Memory, func(values []float64) State {

			s := state.Clone()
			s.Memory = append([]float64(nil), values...)
			return s

		})
		checkStateGradients("usage", state.Usage, dPrev.Usage, func(values []float64) State {

			s := state.Clone()
			s.Usage = append([]float64(nil), values...)
			return s

		})
		checkStateGradients("write", state.WriteWeighting, dPrev.WriteWeighting, func(values []float64) State {

			s := state.Clone()
			s.WriteWeighting = append([]float64(nil), values...)
			return s

		})
		checkStateGradients("read", state.ReadWeighting, dPrev.ReadWeighting, func(values []float64) State {

			s := state.Clone()
			s.ReadWeighting = append([]float64(nil), values...)
			return s

		})

	}

}

func TestStepBackwardValidation(t *testing.T) {

	unit, state := testUnit(t, defaultOptions())
	signals := rawSignals(unit.Layout())
	readout := make([]float64, unit.ReadoutSize())
	cache, err := unit.StepCached(&state, signals, readout)
	if err != nil {
		t.Fatalf("StepCached: %v", err)
	}
	dPrev := unit.NewState()
	if err := unit.StepBackward(cache, make([]float64, 1), nil, &dPrev, make([]float64, unit.Layout().Count)); err == nil {
		t.Fatalf("expected dReadout length error")
	}
	if err := unit.StepBackward(cache, readout, nil, &dPrev, make([]float64, 1)); err == nil {
		t.Fatalf("expected dSignals length error")
	}
	if err := unit.StepBackward(nil, readout, nil, &dPrev, make([]float64, unit.Layout().Count)); err == nil {
		t.Fatalf("expected nil cache error")
	}

}
