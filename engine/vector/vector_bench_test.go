package vector

import "math/rand"
import "testing"

const benchmarkSize = 1024

func benchmarkSlices() (dst, a, b []float64) {

	rng := rand.New(rand.NewSource(42))
	dst = randomSlice(rng, benchmarkSize)
	a = randomSlice(rng, benchmarkSize)
	b = randomSlice(rng, benchmarkSize)
	return dst, a, b

}

func BenchmarkDot(b *testing.B) {

	_, a, b_values := benchmarkSlices()
	b.ReportAllocs()
	b.ResetTimer()
	var sink float64
	for i := 0; i < b.N; i++ {
		sink += Dot(a, b_values)
	}
	_ = sink

}

func BenchmarkAdd(b *testing.B) {

	dst, a, b_values := benchmarkSlices()
	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		Add(dst, a, b_values)
	}

}

func BenchmarkSub(b *testing.B) {

	dst, a, b_values := benchmarkSlices()
	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		Sub(dst, a, b_values)
	}

}

func BenchmarkScale(b *testing.B) {

	dst, a, _ := benchmarkSlices()
	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		Scale(dst, a, 0.5)
	}

}

func BenchmarkMulAdd(b *testing.B) {

	dst, a, b_values := benchmarkSlices()
	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		MulAdd(dst, a, b_values, 0.5)
	}

}

func BenchmarkSum(b *testing.B) {

	_, a, _ := benchmarkSlices()
	b.ReportAllocs()
	b.ResetTimer()
	var sink float64
	for i := 0; i < b.N; i++ {
		sink += Sum(a)
	}
	_ = sink

}
