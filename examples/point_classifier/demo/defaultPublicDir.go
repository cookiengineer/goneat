//go:build !js || !wasm

package pointclassifier

import "path/filepath"
import "runtime"

func defaultPublicDir() string {

	_, file, _, ok := runtime.Caller(0)
	if ok != true {

		return "public"
	} else {
		return filepath.Join(filepath.Dir(file), "public")
	}

}
