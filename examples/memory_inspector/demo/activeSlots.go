package memorydemo

import "sort"

func activeSlots(weighting []float64, slots int) []int {

	type slotWeight struct {
		slot   int
		weight float64
	}
	items := make([]slotWeight, 0, slots)
	best := 0
	for slot := 0; slot < slots && slot < len(weighting); slot++ {

		items = append(items, slotWeight{slot: slot, weight: weighting[slot]})
		if weighting[slot] > weighting[best] {
			best = slot
		}

	}
	if len(items) != 0 {

		sort.SliceStable(items, func(i, j int) bool {
			if items[i].weight == items[j].weight {

				return items[i].slot < items[j].slot
			} else {
				return items[i].weight > items[j].weight
			}

		})
		result := make([]int, 0, 3)
		for _, item := range items {
			if item.weight >= directSlotEps {

				result = append(result, item.slot)
				if len(result) == 3 {
					break
				}

			} else {
				break
			}

		}
		if len(result) == 0 {
			result = append(result, items[0].slot)
		}
		sort.Ints(result)
		return result

	} else {
		return nil
	}

}
