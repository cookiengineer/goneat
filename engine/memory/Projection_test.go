package memory

import "testing"

func projectorLoss(projector *Projector, latent, targets []float64) float64 {

	signals := make([]float64, projector.OutputCount)
	if err := projector.Apply(latent, signals); err != nil {
		panic(err)
	}
	loss := 0.0
	for i := range signals {
		loss += signals[i] * targets[i]
	}
	return loss

}

func checkProjectorGradients(t *testing.T, layer_norm bool) {

	t.Helper()
	projector, err := NewProjector(3, 4, ProjectorOptions{Seed: 11, LayerNorm: layer_norm})
	if err != nil {
		t.Fatalf("NewProjector: %v", err)
	}
	latent := []float64{0.4, -0.7, 0.2}
	targets := []float64{0.8, -0.3, 0.5, 0.1}

	projector.ZeroGradients()
	dLatent := make([]float64, len(latent))
	if err := projector.Backward(latent, targets, dLatent); err != nil {
		t.Fatalf("Backward: %v", err)
	}

	const epsilon = 1e-6
	const tolerance = 2e-5

	for i := range projector.Weights {

		original := projector.Weights[i]
		projector.Weights[i] = original + epsilon
		high := projectorLoss(projector, latent, targets)
		projector.Weights[i] = original - epsilon
		low := projectorLoss(projector, latent, targets)
		projector.Weights[i] = original
		numeric := (high - low) / (2 * epsilon)
		if almostEqual(projector.WeightGradients()[i], numeric, tolerance) != true {
			t.Fatalf("layernorm=%v weight %d: analytic %v numeric %v", layer_norm, i, projector.WeightGradients()[i], numeric)
		}

	}
	for i := range projector.Bias {

		original := projector.Bias[i]
		projector.Bias[i] = original + epsilon
		high := projectorLoss(projector, latent, targets)
		projector.Bias[i] = original - epsilon
		low := projectorLoss(projector, latent, targets)
		projector.Bias[i] = original
		numeric := (high - low) / (2 * epsilon)
		if almostEqual(projector.BiasGradients()[i], numeric, tolerance) != true {
			t.Fatalf("layernorm=%v bias %d: analytic %v numeric %v", layer_norm, i, projector.BiasGradients()[i], numeric)
		}

	}
	if layer_norm == true {

		for i := range projector.Scale {

			original := projector.Scale[i]
			projector.Scale[i] = original + epsilon
			high := projectorLoss(projector, latent, targets)
			projector.Scale[i] = original - epsilon
			low := projectorLoss(projector, latent, targets)
			projector.Scale[i] = original
			numeric := (high - low) / (2 * epsilon)
			if almostEqual(projector.ScaleGradients()[i], numeric, tolerance) != true {
				t.Fatalf("scale %d: analytic %v numeric %v", i, projector.ScaleGradients()[i], numeric)
			}

		}
		for i := range projector.Beta {

			original := projector.Beta[i]
			projector.Beta[i] = original + epsilon
			high := projectorLoss(projector, latent, targets)
			projector.Beta[i] = original - epsilon
			low := projectorLoss(projector, latent, targets)
			projector.Beta[i] = original
			numeric := (high - low) / (2 * epsilon)
			if almostEqual(projector.BetaGradients()[i], numeric, tolerance) != true {
				t.Fatalf("beta %d: analytic %v numeric %v", i, projector.BetaGradients()[i], numeric)
			}

		}

	}
	for i := range latent {

		original := latent[i]
		latent[i] = original + epsilon
		high := projectorLoss(projector, latent, targets)
		latent[i] = original - epsilon
		low := projectorLoss(projector, latent, targets)
		latent[i] = original
		numeric := (high - low) / (2 * epsilon)
		if almostEqual(dLatent[i], numeric, tolerance) != true {
			t.Fatalf("layernorm=%v latent %d: analytic %v numeric %v", layer_norm, i, dLatent[i], numeric)
		}

	}

}

func TestProjectorGradients(t *testing.T) {

	checkProjectorGradients(t, false)
	checkProjectorGradients(t, true)

}

func TestProjectorLayerNormNormalizes(t *testing.T) {

	projector, err := NewProjector(2, 4, ProjectorOptions{Seed: 7, LayerNorm: true})
	if err != nil {
		t.Fatalf("NewProjector: %v", err)
	}
	for i := range projector.Weights {
		projector.Weights[i] = 0
	}
	projector.Bias = []float64{1, 2, 3, 4}
	signals := make([]float64, 4)
	if err := projector.Apply([]float64{0.2, 0.8}, signals); err != nil {
		t.Fatalf("Apply: %v", err)
	}
	mean := 0.0
	for _, value := range signals {
		mean += value
	}
	mean /= float64(len(signals))
	variance := 0.0
	for _, value := range signals {

		diff := value - mean
		variance += diff * diff

	}
	variance /= float64(len(signals))
	if almostEqual(mean, 0, 1e-6) != true {
		t.Fatalf("normalized mean=%v", mean)
	}
	if almostEqual(variance, 1, 1e-4) != true {
		t.Fatalf("normalized variance=%v", variance)
	}

}

func TestProjectorValidationAndClone(t *testing.T) {

	if _, err := NewProjector(0, 2, ProjectorOptions{}); err == nil {
		t.Fatalf("expected input error")
	}
	if _, err := NewProjector(2, 0, ProjectorOptions{}); err == nil {
		t.Fatalf("expected output error")
	}
	projector, err := NewProjector(2, 3, ProjectorOptions{Seed: 9, LayerNorm: true})
	if err != nil {
		t.Fatalf("NewProjector: %v", err)
	}
	clone := projector.Clone()
	clone.Weights[0] += 1
	if clone.Weights[0] == projector.Weights[0] {
		t.Fatalf("clone aliases weights")
	}
	signals := make([]float64, 2)
	if err := projector.Apply([]float64{1, 2}, signals); err == nil {
		t.Fatalf("expected output length error")
	}

}
