//go:build !js || !wasm

package main_test

import (
	. "github.com/cookiengineer/goneat/examples/point_classifier/demo"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestStaticServerServesWebArtifacts(t *testing.T) {

	dir := t.TempDir()
	if err := os.WriteFile(filepath.Join(dir, "index.html"), []byte("<!doctype html><title>demo</title>"), 0o644); err != nil {
		t.Fatalf("write index: %v", err)
	}
	if err := os.WriteFile(filepath.Join(dir, "app.js"), []byte("console.log('demo');"), 0o644); err != nil {
		t.Fatalf("write app.js: %v", err)
	}
	if err := os.WriteFile(filepath.Join(dir, "point_classifier.wasm"), []byte{0x00, 0x61, 0x73, 0x6d}, 0o644); err != nil {
		t.Fatalf("write wasm: %v", err)
	}

	handler, err := NewStaticHandler(dir)
	if err != nil {
		t.Fatalf("newStaticHandler: %v", err)
	}
	server := httptest.NewServer(handler)
	defer server.Close()

	response, err := http.Get(server.URL + "/")
	if err != nil {
		t.Fatalf("GET /: %v", err)
	}
	body, _ := io.ReadAll(response.Body)
	response.Body.Close()
	if response.StatusCode != http.StatusOK || strings.Contains(string(body), "<title>demo</title>") != true {
		t.Fatalf("GET / status=%d body=%q", response.StatusCode, string(body))
	}
	if response.Header.Get("Cache-Control") != "no-store" {
		t.Fatalf("Cache-Control = %q, want no-store", response.Header.Get("Cache-Control"))
	}

	response, err = http.Get(server.URL + "/app.js")
	if err != nil {
		t.Fatalf("GET /app.js: %v", err)
	}
	response.Body.Close()
	if response.StatusCode != http.StatusOK {
		t.Fatalf("GET /app.js status = %d", response.StatusCode)
	}

	response, err = http.Get(server.URL + "/point_classifier.wasm")
	if err != nil {
		t.Fatalf("GET wasm: %v", err)
	}
	response.Body.Close()
	if response.StatusCode != http.StatusOK {
		t.Fatalf("GET wasm status = %d", response.StatusCode)
	}
	if response.Header.Get("Content-Type") != "application/wasm" {
		t.Fatalf("wasm Content-Type = %q, want application/wasm", response.Header.Get("Content-Type"))
	}

}

func TestStaticServerRejectsMissingDirectory(t *testing.T) {

	if _, err := NewStaticHandler(filepath.Join(t.TempDir(), "missing")); err == nil {
		t.Fatal("missing public directory was accepted")
	}

	empty := t.TempDir()
	if _, err := NewStaticHandler(empty); err == nil {
		t.Fatal("directory without index.html was accepted")
	}

}
