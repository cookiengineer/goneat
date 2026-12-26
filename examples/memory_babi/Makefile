GO ?= go
PUBLIC_DIR := public
WASM_OUT := $(PUBLIC_DIR)/memory_babi.wasm
WASM_EXEC := $(PUBLIC_DIR)/wasm_exec.js
THEME_OUT := $(PUBLIC_DIR)/theme.css
GO_SOURCES := $(wildcard *.go) $(wildcard demo/*.go) demo/checkpoint.json

.PHONY: build serve test clean

build: $(WASM_OUT) $(WASM_EXEC) $(THEME_OUT)

$(WASM_OUT): $(GO_SOURCES)
	GOOS=js GOARCH=wasm $(GO) build -o $@ .

$(THEME_OUT): ../shared/theme.css
	cp $< $@

$(WASM_EXEC):
	@GOROOT=$$($(GO) env GOROOT); \
	if [ -f "$$GOROOT/lib/wasm/wasm_exec.js" ]; then \
		cp "$$GOROOT/lib/wasm/wasm_exec.js" "$@"; \
	elif [ -f "$$GOROOT/misc/wasm/wasm_exec.js" ]; then \
		cp "$$GOROOT/misc/wasm/wasm_exec.js" "$@"; \
	else \
		echo "wasm_exec.js not found under $$GOROOT" >&2; \
		exit 1; \
	fi

serve: build
	$(GO) run . -serve

test:
	$(GO) test ./...

clean:
	rm -f $(WASM_OUT) $(WASM_EXEC) $(THEME_OUT)
