package adapter

import "fmt"

// StringAdapter vectorizes arbitrary strings against a dictionary of anchor
// strings. Encoding produces a weighted average of the anchor positions,
// weighted by string similarity; decoding returns the anchor nearest to the
// supplied position. The mapping is intentionally lossy: strings are projected
// onto a single similarity axis.
type StringAdapter struct {
	name         string
	anchors      []StringAnchor
	value        string
	placement    Point
	hasPlacement bool
}

// NewString creates a string adapter from anchors. At least one anchor is
// required.
func NewString(name string, anchors []StringAnchor) *StringAdapter {
	return &StringAdapter{
		name:    name,
		anchors: append([]StringAnchor(nil), anchors...),
	}
}

// WithPlacement assigns a substrate placement coordinate.
func (s *StringAdapter) WithPlacement(point Point) *StringAdapter {

	s.placement = point
	s.hasPlacement = true
	return s

}

// Name returns the adapter name.
func (s *StringAdapter) Name() string { return s.name }

// Anchors returns a copy of the configured anchors.
func (s *StringAdapter) Anchors() []StringAnchor { return append([]StringAnchor(nil), s.anchors...) }

// Placement implements Placed.
func (s *StringAdapter) Placement() (Point, bool) { return s.placement, s.hasPlacement }

// Dimensions is always 1.
func (s *StringAdapter) Dimensions() int { return 1 }

// SetValue sets the current string.
func (s *StringAdapter) SetValue(value string) { s.value = value }

// Value returns the current string.
func (s *StringAdapter) Value() string { return s.value }

// Sense projects the current string onto the similarity axis.
func (s *StringAdapter) Sense() []float64 {

	if len(s.anchors) > 0 {

		var weighted_sum, weight_total, nearest_position float64
		nearest_similarity := -1.0

		for _, anchor := range s.anchors {

			similarity := Similarity(s.value, anchor.Value)

			if similarity > nearest_similarity {

				nearest_similarity = similarity
				nearest_position = anchor.Position

			}

			weighted_sum += similarity * anchor.Position
			weight_total += similarity

		}

		if weight_total > 0 {
			return []float64{clampUnit(weighted_sum / weight_total)}
		} else {
			return []float64{clampUnit(nearest_position)}
		}

	} else {
		return []float64{0}
	}

}

// Control snaps the current string to the anchor nearest to the encoded
// position.
func (s *StringAdapter) Control(values []float64) error {

	if len(values) >= 1 {

		if len(s.anchors) > 0 {

			s.value = s.nearestAnchor(clampUnit(values[0])).Value
			return nil

		} else {
			return fmt.Errorf("StringAdapter.Control: String %q has no anchors", s.name)
		}

	} else {
		return fmt.Errorf("StringAdapter.Control: String %q expects 1 value, got %d", s.name, len(values))
	}

}

// nearestAnchor returns the anchor whose position is closest to target.
func (s *StringAdapter) nearestAnchor(target float64) StringAnchor {

	best := s.anchors[0]
	best_distance := absFloat(target - best.Position)

	for _, anchor := range s.anchors[1:] {

		if distance := absFloat(target - anchor.Position); distance < best_distance {

			best = anchor
			best_distance = distance

		}

	}
	return best

}
