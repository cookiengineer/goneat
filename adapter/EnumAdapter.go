package adapter

import "fmt"
import "math"

// EnumAdapter vectorizes a categorical value.
//
// In ordinal mode (default) a category is mapped onto a single dimension:
// the first category becomes -1, the last becomes +1, and intermediate
// categories are evenly spaced. In one-hot mode each category gets its own
// dimension: +1 for the active category and -1 for the rest.
type EnumAdapter struct {
	name         string
	values       []string
	oneHot       bool
	index        int
	placement    Point
	hasPlacement bool
}

// NewEnum creates an enum adapter for the given ordered categories.
func NewEnum(name string, values []string) *EnumAdapter {
	return &EnumAdapter{
		name:   name,
		values: append([]string(nil), values...),
	}
}

// AsOneHot switches the adapter to one-hot encoding.
func (e *EnumAdapter) AsOneHot() *EnumAdapter {

	e.oneHot = true
	return e

}

// WithPlacement assigns a substrate placement coordinate.
func (e *EnumAdapter) WithPlacement(point Point) *EnumAdapter {

	e.placement = point
	e.hasPlacement = true
	return e

}

// Name returns the adapter name.
func (e *EnumAdapter) Name() string { return e.name }

// Values returns the ordered categories.
func (e *EnumAdapter) Values() []string { return append([]string(nil), e.values...) }

// OneHot reports whether one-hot encoding is active.
func (e *EnumAdapter) OneHot() bool { return e.oneHot }

// Placement implements Placed.
func (e *EnumAdapter) Placement() (Point, bool) { return e.placement, e.hasPlacement }

// Dimensions returns 1 for ordinal mode and len(values) for one-hot mode.
func (e *EnumAdapter) Dimensions() int {

	if e.oneHot == true {
		return len(e.values)
	} else {
		return 1
	}

}

// SetIndex sets the current category by index.
func (e *EnumAdapter) SetIndex(index int) error {

	if index >= 0 && index < len(e.values) {

		e.index = index
		return nil

	} else {
		return fmt.Errorf("EnumAdapter.SetIndex: enum %q index %d out of range", e.name, index)
	}

}

// SetValue sets the current category by name.
func (e *EnumAdapter) SetValue(value string) error {

	is_found := false

	for i, candidate := range e.values {

		if candidate == value {

			e.index = i
			is_found = true
			break

		}

	}

	if is_found == true {
		return nil
	} else {
		return fmt.Errorf("EnumAdapter.SetValue: enum %q has no value %q", e.name, value)
	}

}

// Index returns the current category index.
func (e *EnumAdapter) Index() int { return e.index }

// Value returns the current category name.
func (e *EnumAdapter) Value() string {

	if e.index >= 0 && e.index < len(e.values) {
		return e.values[e.index]
	} else {
		return ""
	}

}

// Sense encodes the current category.
func (e *EnumAdapter) Sense() []float64 {

	if e.oneHot == true {

		encoded := make([]float64, len(e.values))
		for i := range encoded {
			if i == e.index {
				encoded[i] = 1
			} else {
				encoded[i] = -1
			}
		}
		return encoded

	} else {
		return []float64{normalizeOrdinal(e.index, len(e.values))}
	}

}

// Control decodes a normalized vector back into the current category.
func (e *EnumAdapter) Control(values []float64) error {

	if e.oneHot == true {

		if len(values) >= len(e.values) {

			best, best_value := 0, math.Inf(-1)

			for i := 0; i < len(e.values); i++ {

				if values[i] > best_value {

					best_value = values[i]
					best = i

				}

			}

			e.index = best
			return nil

		} else {
			return fmt.Errorf("EnumAdapter.Control: enum %q expects %d values, got %d", e.name, len(e.values), len(values))
		}

	} else {

		if len(values) >= 1 {

			e.index = denormalizeOrdinal(values[0], len(e.values))
			return nil

		} else {
			return fmt.Errorf("EnumAdapter.Control: enum %q expects 1 value, got %d", e.name, len(values))
		}

	}

}
