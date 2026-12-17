package hyperneat

// DiscoverHiddenPoints runs a variance-driven quadtree from a single source at
// the origin and returns the centers of stable regions. It is retained for
// simple CPPN inspection; use DiscoverESSubstrate or BuildESSolver for
// source-specific ES-HyperNEAT discovery.
func DiscoverHiddenPoints(cppn *CPPN, options ESEvolvableOptions) ([]Point, error) {

	if cppn == nil {
		return nil, nil
	}
	points, err := discoverQuadtreePoints(cppnScalarQuery(cppn, Point{}), options)
	if err != nil {
		return nil, err
	}
	return uniquePoints(points), nil

}
