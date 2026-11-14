package adapter

import "fmt"
import "math"
import "unicode"

// RuneAdapter vectorizes a Unicode code point within a configurable range.
// The default range covers the full Unicode space; a narrower range such as
// printable ASCII gives finer resolution.
type RuneAdapter struct {
	name         string
	minimum      rune
	maximum      rune
	value        rune
	placement    Point
	hasPlacement bool
}

// NewRune creates a rune adapter covering all of Unicode.
func NewRune(name string) *RuneAdapter {
	return NewRuneRange(name, 0, unicode.MaxRune)
}

// NewRuneRange creates a rune adapter for the inclusive range [minimum,
// maximum].
func NewRuneRange(name string, minimum, maximum rune) *RuneAdapter {

	if maximum < minimum {
		minimum, maximum = maximum, minimum
	}
	return &RuneAdapter{name: name, minimum: minimum, maximum: maximum}

}

// WithPlacement assigns a substrate placement coordinate.
func (a *RuneAdapter) WithPlacement(point Point) *RuneAdapter {

	a.placement = point
	a.hasPlacement = true
	return a

}

// Name returns the adapter name.
func (a *RuneAdapter) Name() string { return a.name }

// Placement implements Placed.
func (a *RuneAdapter) Placement() (Point, bool) { return a.placement, a.hasPlacement }

// Dimensions is always 1.
func (a *RuneAdapter) Dimensions() int { return 1 }

// SetValue sets the current rune, clamped to the configured range.
func (a *RuneAdapter) SetValue(value rune) {

	if value < a.minimum {
		value = a.minimum
	}
	if value > a.maximum {
		value = a.maximum
	}
	a.value = value

}

// Value returns the current rune.
func (a *RuneAdapter) Value() rune { return a.value }

// Sense encodes the rune.
func (a *RuneAdapter) Sense() []float64 {
	return []float64{normalize(float64(a.value), float64(a.minimum), float64(a.maximum))}
}

// Control decodes a normalized value into a rune.
func (a *RuneAdapter) Control(values []float64) error {

	if len(values) >= 1 {

		decoded := math.Round(denormalize(values[0], float64(a.minimum), float64(a.maximum)))

		if decoded < float64(a.minimum) {
			decoded = float64(a.minimum)
		} else if decoded > float64(a.maximum) {
			decoded = float64(a.maximum)
		}

		a.value = rune(decoded)
		return nil

	} else {
		return fmt.Errorf("RuneAdapter.Control: rune %q expects 1 value, got %d", a.name, len(values))
	}

}
