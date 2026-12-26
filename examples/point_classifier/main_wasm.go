//go:build js && wasm

// Command point_classifier exposes the classifier demo to JavaScript through a
// small JSON bridge for use in a browser WebAssembly page.
package main

import "syscall/js"

func toString(value any) string {
	if err, ok := value.(error); ok != true {

		if text, ok := value.(string); ok != true {

			return "unknown error"
		} else {
			return text
		}
	} else {
		return err.Error()
	}

}

func main() {

	bridge := &jsBridge{}
	js.Global().Set("goneatPointClassifier", bridge.object())
	select {}

}
