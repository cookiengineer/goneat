package memorybabi

import "github.com/cookiengineer/goneat/engine/memory"
import "fmt"
import "sort"

func signalInfos(layout memory.SignalLayout, width, read_heads, write_heads int) []signalInfo {

	result := make([]signalInfo, 0, layout.Count)
	add := func(offset, count int, group, prefix string) {
		for i := 0; i < count; i++ {

			label := group
			if count > 1 {
				label = fmt.Sprintf("%s %d", prefix, i)
			}
			result = append(result, signalInfo{Index: offset + i, Label: label, Group: group})

		}
	}
	add(layout.WriteKey, write_heads*width, "write key", "write key")
	add(layout.WriteStrength, write_heads, "write strength", "write strength")
	add(layout.EraseVector, write_heads*width, "erase", "erase")
	add(layout.WriteVector, write_heads*width, "write value", "write value")
	add(layout.AllocGate, write_heads, "allocation gate", "allocation")
	add(layout.WriteGate, write_heads, "write gate", "write gate")
	add(layout.ReadKeys, read_heads*width, "read key", "read key")
	add(layout.ReadStrengths, read_heads, "read strength", "read strength")
	add(layout.FreeGates, read_heads, "free gate", "free gate")
	sort.SliceStable(result, func(i, j int) bool {
		return result[i].Index < result[j].Index
	})
	return result

}
