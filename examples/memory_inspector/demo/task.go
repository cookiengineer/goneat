package memorydemo

// MemoryWidth is the number of features per memory slot.
const MemoryWidth = memoryWidth

const (
	observationCount = 7 // is_write, key x, key y, value, is_query, query x, query y
	actionCount      = 2 // recalled value sign
	latentCount      = 4
	memorySlots      = 6
	memoryWidth      = 3
	memoryReadHeads  = 1
)
