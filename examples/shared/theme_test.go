package shared_test

import "os"
import "path/filepath"
import "strings"
import "testing"

func TestExamplesUseSharedTheme(t *testing.T) {

	demos := []string{"point_classifier", "memory_inspector", "memory_babi"}
	theme, err := os.ReadFile("theme.css")
	if err != nil {
		t.Fatalf("read shared theme: %v", err)
	}
	theme_text := string(theme)
	for _, token := range []string{
		"--header-bg:",
		"--panel-bg:",
		"--control-bg:",
		"--palette-1:",
		"--heat-negative:",
		"--font-ui:",
		"*::-webkit-scrollbar",
		".layout {",
		"grid-template-columns: repeat(2, minmax(0, 1fr));",
		".controls-panel {",
	} {
		if strings.Contains(theme_text, token) != true {
			t.Fatalf("shared theme is missing %q", token)
		}
	}

	for _, demo := range demos {
		t.Run(demo, func(t *testing.T) {

			root := filepath.Join("..", demo)
			index, err := os.ReadFile(filepath.Join(root, "public", "index.html"))
			if err != nil {
				t.Fatalf("read index: %v", err)
			}
			index_text := string(index)
			theme_pos := strings.Index(index_text, `href="theme.css"`)
			styles_pos := strings.Index(index_text, `href="styles.css"`)
			if theme_pos < 0 {
				t.Fatalf("index.html does not load theme.css")
			}
			if styles_pos < 0 || theme_pos > styles_pos {
				t.Fatalf("theme.css must load before styles.css")
			}
			for _, required := range []string{
				`<main class="layout">`,
				`<section class="panel controls-panel`,
			} {
				if strings.Contains(index_text, required) != true {
					t.Fatalf("index.html does not use canonical layout markup %q", required)
				}
			}
			for _, forbidden := range []string{
				`<article class="panel`,
				`<main class="page">`,
				`class="top-grid"`,
				`class="workspace"`,
				`class="bottom-grid"`,
			} {
				if strings.Contains(index_text, forbidden) == true {
					t.Fatalf("index.html still contains legacy layout markup %q", forbidden)
				}
			}

			makefile, err := os.ReadFile(filepath.Join(root, "Makefile"))
			if err != nil {
				t.Fatalf("read Makefile: %v", err)
			}
			make_text := string(makefile)
			if strings.Contains(make_text, "THEME_OUT := $(PUBLIC_DIR)/theme.css") != true {
				t.Fatalf("Makefile does not declare the theme output")
			}
			if strings.Contains(make_text, "../shared/theme.css") != true {
				t.Fatalf("Makefile does not copy the shared theme")
			}

			styles, err := os.ReadFile(filepath.Join(root, "public", "styles.css"))
			if err != nil {
				t.Fatalf("read local styles: %v", err)
			}
			if strings.Contains(string(styles), ":root") == true {
				t.Fatalf("local styles.css redefines shared design tokens")
			}

		})
	}

}
