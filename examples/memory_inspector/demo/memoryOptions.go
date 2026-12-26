package memorydemo

import "github.com/cookiengineer/goneat/engine/memory"

func memoryOptions(seed int64) memory.Options {

	options := memory.ADNCOptions(memorySlots, memoryWidth, memoryReadHeads, seed+5)
	options.MagnitudeFloor = 1e-3
	return options

}
