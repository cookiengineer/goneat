package hyperneat

import "math"

// expressWeight decides whether a CPPN output expresses a link and returns its
// scaled weight. With LEO, the second output gates the first. Otherwise the
// absolute first output must exceed the link threshold and is normalized into
// the weight range.
func expressWeight(outputs []float64, options Options) (float64, bool) {

	if len(outputs) > 0 {

		if options.UseLEO == true && len(outputs) > 1 {

			if outputs[1] <= 0 {
				return 0, false
			} else {
				return outputs[0] * options.WeightRange, true
			}

		}
		magnitude := math.Abs(outputs[0])
		if magnitude >= options.LinkThreshold {

			denominator := 1 - options.LinkThreshold
			if denominator <= 0 {
				denominator = 1
			}
			weight := (magnitude - options.LinkThreshold) / denominator * options.WeightRange
			if math.Signbit(outputs[0]) == true {
				weight = -weight
			}
			return weight, true

		} else {
			return 0, false
		}

	} else {
		return 0, false
	}

}
