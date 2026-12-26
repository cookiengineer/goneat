package memorytask

import "github.com/cookiengineer/goneat/engine/memory"

type noWriteProjection struct {
	inner memory.Projection
	gate  int
}

func (p *noWriteProjection) LatentSize() int { return p.inner.LatentSize() }

func (p *noWriteProjection) SignalSize() int { return p.inner.SignalSize() }

func (p *noWriteProjection) ZeroGradients() { p.inner.ZeroGradients() }

func (p *noWriteProjection) Apply(latent []float64, signals []float64) error {
	if err := p.inner.Apply(latent, signals); err == nil {

		signals[p.gate] = -1000
		return nil

	} else {
		return err
	}

}

func (p *noWriteProjection) Backward(latent []float64, d_signals []float64, d_latent []float64) error {
	return p.inner.Backward(latent, d_signals, d_latent)
}
