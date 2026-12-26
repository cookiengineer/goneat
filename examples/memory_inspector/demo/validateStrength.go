package memorydemo

import "fmt"
import "math"

func validateStrength(name string, strength float64) error {
	if math.IsNaN(strength) == false && math.IsInf(strength, 0) == false {

		if strength >= -10 && strength <= 20 {

			return nil
		} else

		// Read performs one direct content read on the inspector clone. The write gate
		// is forced closed so memory cells stay unchanged.
		{
			return fmt.Errorf("memorydemo.ValidateStrength: %s %g out of supported range [-10,20]", name, strength)
		}
	} else {
		return fmt.Errorf("memorydemo.ValidateStrength: %s must be finite", name)
	}

}
