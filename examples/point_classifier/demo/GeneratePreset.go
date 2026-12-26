package pointclassifier

import "github.com/cookiengineer/goneat/engine/random"
import "errors"
import "math"

// GeneratePreset creates a deterministic preset classification dataset.
func GeneratePreset(kind string, count int, seed int64) ([]Point, error) {

	if count < 2 {
		count = 2
	}
	rng := random.New(seed)
	points := make([]Point, 0, count)

	switch kind {

	case DatasetXOR:
		for i := 0; i < count; i++ {

			x := randomRange(rng, -1, 1)
			y := randomRange(rng, -1, 1)
			label := 0.0
			if x*y >= 0 {
				label = 1
			}
			points = append(points, Point{X: x, Y: y, Label: label})

		}

	case DatasetCircle:
		half := count / 2
		for i := 0; i < half; i++ {

			angle := randomRange(rng, 0, 2*math.Pi)
			radius := math.Sqrt(rng.Float64()) * 0.45
			points = append(points, Point{
				X:     radius * math.Cos(angle),
				Y:     radius * math.Sin(angle),
				Label: 1,
			})

		}
		for i := half; i < count; i++ {

			angle := randomRange(rng, 0, 2*math.Pi)
			radius := randomRange(rng, 0.65, 0.95)
			points = append(points, Point{
				X:     radius * math.Cos(angle),
				Y:     radius * math.Sin(angle),
				Label: 0,
			})

		}

	case DatasetGaussians:
		half := count / 2
		for i := 0; i < count; i++ {

			centre := 0.5
			label := 1.0
			if i >= half {

				centre = -0.5
				label = 0

			}
			x := clampPoint(centre + rng.NormFloat64()*0.18)
			y := clampPoint(centre + rng.NormFloat64()*0.18)
			points = append(points, Point{X: x, Y: y, Label: label})

		}

	case DatasetSpiral:
		half := count / 2
		for arm := 0; arm < 2; arm++ {

			delta := 0.0
			if arm == 1 {
				delta = math.Pi
			}
			for i := 0; i < half; i++ {

				t := float64(i) / float64(max(1, half-1))
				radius := 0.08 + 0.86*t
				angle := 2*math.Pi*1.35*t + delta
				x := clampPoint(radius*math.Sin(angle) + rng.NormFloat64()*0.025)
				y := clampPoint(radius*math.Cos(angle) + rng.NormFloat64()*0.025)
				label := float64(arm)
				points = append(points, Point{X: x, Y: y, Label: label})

			}

		}

	default:
		return nil, errors.New("GeneratePreset: unknown dataset " + kind)

	}
	return points, nil

}
