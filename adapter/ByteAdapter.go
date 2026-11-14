package adapter

import "fmt"
import "math"

// ByteAdapter vectorizes a byte (uint8) across the full 0..255 range.
type ByteAdapter struct {
	name         string
	value        byte
	placement    Point
	hasPlacement bool
}

// NewByte creates a byte adapter.
func NewByte(name string) *ByteAdapter { return &ByteAdapter{name: name} }

// WithPlacement assigns a substrate placement coordinate.
func (a *ByteAdapter) WithPlacement(point Point) *ByteAdapter {

	a.placement = point
	a.hasPlacement = true
	return a

}

// Name returns the adapter name.
func (a *ByteAdapter) Name() string { return a.name }

// Placement implements Placed.
func (a *ByteAdapter) Placement() (Point, bool) { return a.placement, a.hasPlacement }

// Dimensions is always 1.
func (a *ByteAdapter) Dimensions() int { return 1 }

// SetValue sets the current byte.
func (a *ByteAdapter) SetValue(value byte) { a.value = value }

// Value returns the current byte.
func (a *ByteAdapter) Value() byte { return a.value }

// Sense encodes the byte into [-1, 1].
func (a *ByteAdapter) Sense() []float64 {
	return []float64{normalize(float64(a.value), 0, 255)}
}

// Control decodes a normalized value into a byte.
func (a *ByteAdapter) Control(values []float64) error {

	if len(values) >= 1 {

		decoded := math.Round(denormalize(values[0], 0, 255))

		if decoded < 0 {
			decoded = 0
		} else if decoded > 255 {
			decoded = 255
		}

		a.value = byte(decoded)
		return nil

	} else {
		return fmt.Errorf("ByteAdapter.Control: byte %q expects 1 value, got %d", a.name, len(values))
	}

}
