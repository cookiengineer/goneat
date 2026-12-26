package random

import "testing"

func TestSeedIsIdempotent(t *testing.T) {

	expected := New(42)
	actual := New(1)
	actual.Seed(42)
	actual.Seed(42)
	for i := 0; i < 100; i++ {
		if expected.Uint64() != actual.Uint64() {
			t.Fatalf("re-seeded stream diverged at %d", i)
		}
	}

}
