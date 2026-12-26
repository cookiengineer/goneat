//go:build !js || !wasm

package memorydemo

import "fmt"
import "net/http"
import "time"

// RunStaticServer serves dir on addr until the server exits.
func RunStaticServer(dir, addr string) error {

	handler, err := NewStaticHandler(dir)
	if err == nil {

		server := &http.Server{
			Addr:              addr,
			Handler:           handler,
			ReadHeaderTimeout: 5 * time.Second,
		}
		fmt.Printf("Serving %s at http://%s\n", dir, addr)
		return server.ListenAndServe()

	} else {
		return err
	}

}
