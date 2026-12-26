package memory

import "fmt"

// Initialization selects how a new state's memory and weightings are seeded.
type Initialization uint8

// String returns the canonical initialization name.
func (i Initialization) String() string {

	switch i {

	case InitializationZero:
		return "zero"

	case InitializationADNC:
		return "adnc"

	default:
		return fmt.Sprintf("initialization(%d)", uint8(i))

	}

}
