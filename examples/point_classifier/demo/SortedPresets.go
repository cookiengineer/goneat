package pointclassifier

import "sort"

func SortedPresets() []string {

	presets := []string{DatasetCustom, DatasetCircle, DatasetXOR, DatasetGaussians, DatasetSpiral}
	sort.Strings(presets)
	return presets

}
