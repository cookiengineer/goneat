//go:build !js || !wasm

package memorybabi

import (
	"fmt"
	"net/http"
	"os"
	"path/filepath"
	"strings"
	"time"
)

// NewStaticHandler serves the demo's public directory with no-store caching
// and the application/wasm content type.
func NewStaticHandler(dir string) (http.Handler, error) {

	info, err := os.Stat(dir)
	if err != nil {
		return nil, fmt.Errorf("static server: public directory %q: %w", dir, err)
	}
	if info.IsDir() != true {
		return nil, fmt.Errorf("static server: %q is not a directory", dir)
	}
	index := filepath.Join(dir, "index.html")
	if _, err := os.Stat(index); err != nil {
		return nil, fmt.Errorf("static server: index.html missing in %q: %w", dir, err)
	}
	files := http.FileServer(http.Dir(dir))
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if strings.HasSuffix(r.URL.Path, ".wasm") == true {
			w.Header().Set("Content-Type", "application/wasm")
		}
		w.Header().Set("Cache-Control", "no-store")
		files.ServeHTTP(w, r)
	}), nil

}

// RunStaticServer starts the local demo server.
func RunStaticServer(dir, addr string) error {

	handler, err := NewStaticHandler(dir)
	if err != nil {
		return err
	}
	server := &http.Server{
		Addr:              addr,
		Handler:           handler,
		ReadHeaderTimeout: 5 * time.Second,
	}
	fmt.Printf("Serving %s at http://%s\n", dir, addr)
	return server.ListenAndServe()

}
