package memory

// StepCache stores the forward intermediates needed for StepBackward.
type StepCache struct {
	Signals         []float64
	PrevState       State
	WriteStrength   float64
	AllocGate       float64
	WriteGate       float64
	FreeGates       []float64
	Erase           []float64
	ReadStrengths   []float64
	UsageDerivative []float64
	NextUsage       []float64
	AllocWeighting  []float64
	AllocOrder      []int
	AllocPrefix     []float64
	WriteContent    []float64
	WriteWeighting  []float64
	NewMemory       []float64
	ReadWeighting   []float64

	Multi               bool
	WriteHeads          int
	WriteGates          []float64
	AllocGates          []float64
	MultiErase          []float64
	MultiWriteStrengths []float64
	MultiUsageWork      []float64

	Temporal        bool
	NewPrecedence   []float64
	NewLinkMatrix   []float64
	DNCReadForward  []float64
	DNCReadBackward []float64
	DNCReadContent  []float64
	DNCReadModes    []float64
}
