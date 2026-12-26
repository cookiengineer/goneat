package memorybabi

import "sort"

func topSlots(weighting []float64, limit int) []int {

	type item struct {
		slot   int
		weight float64
	}
	items := make([]item, 0, len(weighting))
	for slot, weight := range weighting {
		items = append(items, item{slot: slot, weight: weight})
	}
	sort.SliceStable(items, func(i, j int) bool {
		if items[i].weight == items[j].weight {

			return items[i].slot < items[j].slot
		} else {
			return items[i].weight > items[j].weight
		}

	})
	if len(items) > limit {
		items = items[:limit]
	}
	result := make([]int, 0, len(items))
	for _, item := range items {
		if item.weight > 0 {
			result = append(result, item.slot)
		}
	}
	sort.Ints(result)
	return result

}
