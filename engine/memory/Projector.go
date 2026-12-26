package memory

import "github.com/cookiengineer/goneat/engine/random"
import "fmt"
import "math"

// Projector implements ADNC's memory input projection:
//
//	signals = (latent * W + b), optionally layer-normalized with scale/beta.
//
// Weights are stored output-major: Weights[out*InputCount+in].
type Projector struct {
	InputCount   int       `json:"input_count"`
	OutputCount  int       `json:"output_count"`
	Weights      []float64 `json:"weights"`
	Bias         []float64 `json:"bias"`
	UseLayerNorm bool      `json:"use_layer_norm"`
	Epsilon      float64   `json:"epsilon"`
	Scale        []float64 `json:"scale,omitempty"`
	Beta         []float64 `json:"beta,omitempty"`

	preNorm  []float64
	norm     []float64
	dPre     []float64
	dWeights []float64
	dBias    []float64
	dScale   []float64
	dBeta    []float64
}

// NewProjector creates an ADNC-style projection with Xavier-uniform weights.
func NewProjector(input_count, output_count int, options ProjectorOptions) (*Projector, error) {

	if input_count >= 1 {

		if output_count >= 1 {

			epsilon := options.Epsilon
			if options.LayerNorm == true && epsilon <= 0 {
				epsilon = 1e-6
			}
			if math.IsNaN(epsilon) == false && math.IsInf(epsilon, 0) == false && epsilon >= 0 {

				seed := options.Seed
				if seed == 0 {
					seed = 1
				}
				rng := random.New(seed)
				limit := math.Sqrt(6 / float64(input_count+output_count))

				projector := &Projector{
					InputCount:   input_count,
					OutputCount:  output_count,
					Weights:      make([]float64, output_count*input_count),
					Bias:         make([]float64, output_count),
					UseLayerNorm: options.LayerNorm,
					Epsilon:      epsilon,
					preNorm:      make([]float64, output_count),
					norm:         make([]float64, output_count),
					dPre:         make([]float64, output_count),
					dWeights:     make([]float64, output_count*input_count),
					dBias:        make([]float64, output_count),
				}
				for i := range projector.Weights {
					projector.Weights[i] = (rng.Float64()*2 - 1) * limit
				}
				if options.LayerNorm == true {

					projector.Scale = make([]float64, output_count)
					projector.Beta = make([]float64, output_count)
					projector.dScale = make([]float64, output_count)
					projector.dBeta = make([]float64, output_count)
					for i := range projector.Scale {
						projector.Scale[i] = 1
					}

				}
				return projector, nil

			} else {
				return nil, fmt.Errorf("memory.NewProjector: Epsilon must be finite and non-negative")
			}

		} else {
			return nil, fmt.Errorf("memory.NewProjector: Output count must be at least 1, got %d", output_count)
		}
	} else {
		return nil, fmt.Errorf("memory.NewProjector: Input count must be at least 1, got %d", input_count)
	}

}

// NewIdentityProjector creates a projector with an identity weight matrix,
// zero bias and optional layer normalization. The result is initialized
// deterministically and does not draw random weights.
func NewIdentityProjector(size int, options ProjectorOptions) (*Projector, error) {

	projector, err := NewProjector(size, size, options)
	if err == nil {

		for i := range projector.Weights {
			projector.Weights[i] = 0
		}
		for i := 0; i < size; i++ {
			projector.Weights[i*size+i] = 1
		}
		return projector, nil

	} else {
		return nil, err
	}

}

// LatentSize implements Projection.
func (p *Projector) LatentSize() int { return p.InputCount }

// SignalSize implements Projection.
func (p *Projector) SignalSize() int { return p.OutputCount }

// Clone returns a deep copy of the projector parameters.
func (p *Projector) Clone() *Projector {

	clone := &Projector{
		InputCount:   p.InputCount,
		OutputCount:  p.OutputCount,
		Weights:      append([]float64(nil), p.Weights...),
		Bias:         append([]float64(nil), p.Bias...),
		UseLayerNorm: p.UseLayerNorm,
		Epsilon:      p.Epsilon,
		Scale:        append([]float64(nil), p.Scale...),
		Beta:         append([]float64(nil), p.Beta...),
		preNorm:      make([]float64, p.OutputCount),
		norm:         make([]float64, p.OutputCount),
		dPre:         make([]float64, p.OutputCount),
		dWeights:     make([]float64, len(p.Weights)),
		dBias:        make([]float64, p.OutputCount),
	}
	if p.UseLayerNorm == true {

		clone.dScale = make([]float64, p.OutputCount)
		clone.dBeta = make([]float64, p.OutputCount)

	}
	return clone

}

func (p *Projector) validate() error {

	if p.InputCount >= 1 && p.OutputCount >= 1 {

		if len(p.Weights) == p.InputCount*p.OutputCount {

			if len(p.Bias) == p.OutputCount {

				if p.UseLayerNorm == true {
					if math.IsNaN(p.Epsilon) == false && math.IsInf(p.Epsilon, 0) == false && p.Epsilon >= 0 {

						if len(p.Scale) == p.OutputCount && len(p.Beta) == p.OutputCount {
						} else {
							return fmt.Errorf("memory.Projector: Layer norm parameters have wrong shape")
						}
					} else {
						return fmt.Errorf("memory.Projector: Invalid epsilon")
					}

				}
				return nil

			} else {
				return fmt.Errorf("memory.Projector: Bias length %d, want %d", len(p.Bias), p.OutputCount)
			}
		} else {
			return fmt.Errorf("memory.Projector: Weights length %d, want %d", len(p.Weights), p.InputCount*p.OutputCount)
		}
	} else {
		return fmt.Errorf("memory.Projector: Invalid dimensions (%d -> %d)", p.InputCount, p.OutputCount)
	}

}

func (p *Projector) compute(latent []float64) {

	for out := 0; out < p.OutputCount; out++ {

		sum := p.Bias[out]
		row := p.Weights[out*p.InputCount : (out+1)*p.InputCount]
		for in := 0; in < p.InputCount; in++ {
			sum += row[in] * latent[in]
		}
		p.preNorm[out] = sum

	}

	if p.UseLayerNorm != false {

		mean := 0.0
		for _, value := range p.preNorm {
			mean += value
		}
		mean /= float64(p.OutputCount)
		variance := 0.0
		for _, value := range p.preNorm {

			diff := value - mean
			variance += diff * diff

		}
		variance /= float64(p.OutputCount)
		inv := 1 / math.Sqrt(variance+p.Epsilon)
		for out := 0; out < p.OutputCount; out++ {
			p.norm[out] = (p.preNorm[out] - mean) * inv
		}

	} else {

		copy(p.norm, p.preNorm)
		return

	}

}

// Apply projects the latent vector into the signal output buffer. The
// projector caches the pre-normalized activations for Backward, so one
// Projector must not be used concurrently by multiple goroutines.
func (p *Projector) Apply(latent []float64, signals []float64) error {

	if len(latent) >= p.InputCount {

		if len(signals) >= p.OutputCount {

			if err := p.validate(); err == nil {

				p.compute(latent)
				if p.UseLayerNorm != false {

					for out := 0; out < p.OutputCount; out++ {
						signals[out] = p.norm[out]*p.Scale[out] + p.Beta[out]
					}
					return nil

				} else {

					copy(signals, p.norm)
					return nil

				}

			} else {
				return err
			}
		} else {
			return fmt.Errorf("memory.Projector.Apply: Signals has %d values, want at least %d", len(signals), p.OutputCount)
		}
	} else {
		return fmt.Errorf("memory.Projector.Apply: Latent has %d values, want at least %d", len(latent), p.InputCount)
	}

}

// ZeroGradients clears accumulated parameter gradients.
func (p *Projector) ZeroGradients() {

	for i := range p.dWeights {
		p.dWeights[i] = 0
	}
	for i := range p.dBias {
		p.dBias[i] = 0
	}
	for i := range p.dScale {
		p.dScale[i] = 0
	}
	for i := range p.dBeta {
		p.dBeta[i] = 0
	}

}

// Backward accumulates parameter gradients and writes dLatent when non-nil.
func (p *Projector) Backward(latent []float64, d_signals []float64, d_latent []float64) error {

	if len(latent) >= p.InputCount {

		if len(d_signals) >= p.OutputCount {

			if d_latent == nil || len(d_latent) >= p.InputCount {

				if err := p.validate(); err == nil {

					p.compute(latent)

					if p.UseLayerNorm == false {
						for out := 0; out < p.OutputCount; out++ {
							p.dPre[out] = d_signals[out]
						}
					} else {

						sum_dxhat := 0.0
						sum_dxhat_xhat := 0.0
						for out := 0; out < p.OutputCount; out++ {

							xhat := p.norm[out]
							p.dScale[out] += d_signals[out] * xhat
							p.dBeta[out] += d_signals[out]
							dxhat := d_signals[out] * p.Scale[out]
							p.dPre[out] = dxhat
							sum_dxhat += dxhat
							sum_dxhat_xhat += dxhat * xhat

						}
						mean := 0.0
						for _, value := range p.preNorm {
							mean += value
						}
						mean /= float64(p.OutputCount)
						variance := 0.0
						for _, value := range p.preNorm {

							diff := value - mean
							variance += diff * diff

						}
						variance /= float64(p.OutputCount)
						inv := 1 / math.Sqrt(variance+p.Epsilon)
						scale := inv / float64(p.OutputCount)
						for out := 0; out < p.OutputCount; out++ {

							xhat := p.norm[out]
							p.dPre[out] = scale * (float64(p.OutputCount)*p.dPre[out] - sum_dxhat - xhat*sum_dxhat_xhat)

						}

					}

					if d_latent != nil {
						for in := 0; in < p.InputCount; in++ {
							d_latent[in] = 0
						}
					}

					for out := 0; out < p.OutputCount; out++ {

						dpre := p.dPre[out]
						p.dBias[out] += dpre
						row := p.Weights[out*p.InputCount : (out+1)*p.InputCount]
						for in := 0; in < p.InputCount; in++ {

							p.dWeights[out*p.InputCount+in] += dpre * latent[in]
							if d_latent != nil {
								d_latent[in] += dpre * row[in]
							}

						}

					}
					return nil

				} else {
					return err
				}
			} else {
				return fmt.Errorf("memory.Projector.Backward: DLatent has %d values, want at least %d", len(d_latent), p.InputCount)
			}
		} else {
			return fmt.Errorf("memory.Projector.Backward: DSignals has %d values, want at least %d", len(d_signals), p.OutputCount)
		}
	} else {
		return fmt.Errorf("memory.Projector.Backward: Latent has %d values, want at least %d", len(latent), p.InputCount)
	}

}

// WeightGradients returns accumulated dLoss/dWeights.
func (p *Projector) WeightGradients() []float64 { return p.dWeights }

// BiasGradients returns accumulated dLoss/dBias.
func (p *Projector) BiasGradients() []float64 { return p.dBias }

// ScaleGradients returns accumulated dLoss/dScale.
func (p *Projector) ScaleGradients() []float64 { return p.dScale }

// BetaGradients returns accumulated dLoss/dBeta.
func (p *Projector) BetaGradients() []float64 { return p.dBeta }
