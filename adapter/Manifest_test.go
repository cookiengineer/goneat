package adapter

import "testing"

type badLengthSensor struct {
	name string
}

func (s badLengthSensor) Name() string     { return s.name }
func (s badLengthSensor) Dimensions() int  { return 2 }
func (s badLengthSensor) Sense() []float64 { return []float64{0.5} }

type fixedControl struct {
	name string
}

func (c fixedControl) Name() string            { return c.name }
func (c fixedControl) Dimensions() int         { return 1 }
func (c fixedControl) Control([]float64) error { return nil }

func TestSensorsNeverEmitOutOfRangeValues(t *testing.T) {

	scalar := NewClampedScalar("scalar", 0, 10)
	scalar.SetValue(100)
	if value := scalar.Sense()[0]; value != 1 {
		t.Fatalf("scalar above range encoded to %v, want 1", value)
	}
	scalar.SetValue(-100)
	if value := scalar.Sense()[0]; value != -1 {
		t.Fatalf("scalar below range encoded to %v, want -1", value)
	}
	position := NewPosition2D("position", -1, 1, -1, 1)
	position.SetXY(5, -5)
	for index, value := range position.Sense() {
		if value < -1 || value > 1 {
			t.Fatalf("position[%d] = %v outside [-1,1]", index, value)
		}
	}
	mapped := NewMap("map", []string{"a"}, 0, 1)
	mapped.SetValues(map[string]float64{"a": 10})
	if value := mapped.Sense()[0]; value != 1 {
		t.Fatalf("map above range encoded to %v, want 1", value)
	}

}

func TestManifestValidationRejectsMalformedLayouts(t *testing.T) {

	valid := Manifest{
		Sensors:          []Entry{{Name: "a", Kind: KindSensor, Offset: 0, Dimensions: 1}},
		Controls:         []Entry{{Name: "c", Kind: KindControl, Offset: 0, Dimensions: 1}},
		InputDimensions:  1,
		OutputDimensions: 1,
	}
	if err := valid.Validate(); err != nil {
		t.Fatalf("valid manifest failed: %v", err)
	}

	cases := []Manifest{
		{
			Sensors:          []Entry{{Name: "a", Kind: KindSensor, Offset: 1, Dimensions: 1}},
			Controls:         valid.Controls,
			InputDimensions:  1,
			OutputDimensions: 1,
		},
		{
			Sensors:          valid.Sensors,
			Controls:         valid.Controls,
			InputDimensions:  2,
			OutputDimensions: 1,
		},
		{
			Sensors:          []Entry{{Name: "a", Kind: KindControl, Offset: 0, Dimensions: 1}},
			Controls:         valid.Controls,
			InputDimensions:  1,
			OutputDimensions: 1,
		},
		{
			Sensors:          []Entry{{Name: "", Kind: KindSensor, Offset: 0, Dimensions: 1}},
			Controls:         valid.Controls,
			InputDimensions:  1,
			OutputDimensions: 1,
		},
	}
	for index, candidate := range cases {
		if err := candidate.Validate(); err == nil {
			t.Fatalf("malformed manifest %d was accepted", index)
		}
	}

}

func TestVectorizerSenseCheckedRejectsAdapterLengthMismatch(t *testing.T) {

	vectorizer, err := NewVectorizer([]Sensor{badLengthSensor{name: "bad"}}, []Control{fixedControl{name: "control"}})
	if err != nil {
		t.Fatalf("NewVectorizer: %v", err)
	}
	if _, err := vectorizer.SenseChecked(nil); err == nil {
		t.Fatal("SenseChecked accepted a short adapter frame")
	}
	frame := vectorizer.Sense([]float64{9, 9})
	if len(frame) != 2 || frame[0] != 0 || frame[1] != 0 {
		t.Fatalf("fallback Sense left stale values: %v", frame)
	}

}
