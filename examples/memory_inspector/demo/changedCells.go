package memorydemo

import "github.com/cookiengineer/goneat/engine/memory"
import "math"

func changedCells(before, after memory.State) []cellChange {

	result := make([]cellChange, 0)
	for slot := 0; slot < memorySlots; slot++ {
		for dim := 0; dim < memoryWidth; dim++ {

			index := slot*memoryWidth + dim
			if index < len(before.Memory) && index < len(after.Memory) {

				delta := after.Memory[index] - before.Memory[index]
				if math.Abs(delta) > directChangeEps {
					result = append(result, cellChange{
						Slot:   slot,
						Dim:    dim,
						Before: before.Memory[index],
						After:  after.Memory[index],
						Delta:  delta,
					})
				}

			} else {
				continue
			}

		}
	}
	return result

}
