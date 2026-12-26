//go:build !js || !wasm

package memorydemo

import "fmt"
import "net/http"
import "os"
import "path/filepath"
import "strings"

// NewStaticHandler serves the WebAssembly demo assets with WASM MIME and
// no-cache headers.
func NewStaticHandler(dir string) (http.Handler, error) {

	info, err := os.Stat(dir)
	if err == nil {

		if info.IsDir() == true {

			index := filepath.Join(dir, "index.html")
			if _, err := os.Stat(index); err == nil {

				files := http.FileServer(http.Dir(dir))
				return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {

					if strings.HasSuffix(r.URL.Path, ".wasm") == true {
						w.Header().Set("Content-Type", "application/wasm")
					}
					w.Header().Set("Cache-Control", "no-store")
					files.ServeHTTP(w, r)

				}), nil

			} else {
				return nil, fmt.Errorf("memorydemo.NewStaticHandler: Static server: index.html missing in %q: %w", dir, err)
			}

		} else {
			return nil, fmt.Errorf("memorydemo.NewStaticHandler: Static server: %q is not a directory", dir)
		}
	} else {
		return nil, fmt.Errorf("memorydemo.NewStaticHandler: Static server: public directory %q: %w", dir, err)
	}

}
