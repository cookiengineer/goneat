//go:build !js || !wasm

// Command point_classifier serves the interactive WebAssembly classifier demo.
package main

import (
	"flag"
	"log"
	"path/filepath"
	"runtime"

	demo "github.com/cookiengineer/goneat/examples/point_classifier/demo"
)

func defaultPublicDir() string {
	_, file, _, ok := runtime.Caller(0)
	if ok {
		return filepath.Join(filepath.Dir(file), "public")
	}
	return "public"
}

func main() {

	serve := flag.Bool("serve", true, "serve the WebAssembly demo through the Go static server")
	addr := flag.String("addr", "127.0.0.1:8080", "address for the static server")
	publicDir := flag.String("public", defaultPublicDir(), "static public directory")
	flag.Parse()

	if *serve == false {
		flag.Usage()
		return
	}
	if err := demo.RunStaticServer(*publicDir, *addr); err != nil {
		log.Fatal(err)
	}

}
