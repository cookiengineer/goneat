//go:build !js || !wasm

// Command point_classifier serves the interactive WebAssembly classifier demo.
package main

import demo "github.com/cookiengineer/goneat/examples/point_classifier/demo"
import "flag"
import "log"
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

func main() {

	serve := flag.Bool("serve", true, "serve the WebAssembly demo through the Go static server")
	addr := flag.String("addr", "127.0.0.1:8080", "address for the static server")
	public_dir := flag.String("public", defaultPublicDir(), "static public directory")
	flag.Parse()

	if *serve != false {

		if err := demo.RunStaticServer(*public_dir, *addr); err != nil {
			log.Fatal(err)
		}
	} else {

		flag.Usage()
		return

	}

}
