package benchmarks

// Higher-order boundaries are sampled on a denser x axis than y axis. On a
// coarse square grid, x^5 and x^7 produce identical labels because the two
// curves only differ inside a thin band that no sample lands in. The extra x
// resolution exposes the difference without the cost of a fine square grid.
const (
	higherOrderXResolution = 11
	higherOrderYResolution = 9
)
