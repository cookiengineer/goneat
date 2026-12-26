package hyperneat

import "math"
import "strconv"
import "strings"

func esKey(point Point) esPointKey {

	x := strconv.FormatInt(int64(math.Round(point.X*1e9)), 10)
	y := strconv.FormatInt(int64(math.Round(point.Y*1e9)), 10)
	z := strconv.FormatInt(int64(math.Round(point.Z*1e9)), 10)
	return esPointKey(strings.Join([]string{x, y, z}, ","))

}
