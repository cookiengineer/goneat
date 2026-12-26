package memorydemo

import "fmt"
import "math"

func validateVector(name string, values []float64, expected int) error {
	if len(values) == expected {

		for _, value := range values {
			if math.IsNaN(value) || math.IsInf(value, 0) {
				return fmt.Errorf("memorydemo.ValidateVector: %s contains a non-finite value", name)
			}
		}
		return nil

	} else {
		return fmt.Errorf("memorydemo.ValidateVector: %s has %d values, want %d", name, len(values), expected)
	}

}
