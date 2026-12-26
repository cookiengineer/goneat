//go:build js && wasm

package main

import demo "github.com/cookiengineer/goneat/examples/point_classifier/demo"
import "encoding/base64"
import "encoding/json"
import "errors"
import "syscall/js"

type jsBridge struct {
	session *demo.Session
}

func (b *jsBridge) invoke(method func([]js.Value) (apiResponse, error), args []js.Value) (result string) {

	defer func() {
		if recovered := recover(); recovered != nil {

			payload, _ := json.Marshal(apiResponse{OK: false, Error: "panic: " + toString(recovered)})
			result = string(payload)

		}
	}()

	response, err := method(args)
	if err != nil {
		response = apiResponse{OK: false, Error: err.Error()}
	} else {
		response.OK = true
	}
	payload, marshal_err := json.Marshal(response)
	if marshal_err == nil {

		return string(payload)
	} else {

		fallback, _ := json.Marshal(apiResponse{OK: false, Error: marshal_err.Error()})
		return string(fallback)

	}

}

func (b *jsBridge) stateResponse() (apiResponse, error) {
	if b.session != nil {

		state := b.session.State()
		return apiResponse{State: &state}, nil

	} else {
		return apiResponse{}, errors.New("session is not initialized")
	}

}

func (b *jsBridge) addPoint(x, y, label float64) (apiResponse, error) {

	if b.session != nil {

		if err := b.session.AddPoint(x, y, label); err == nil {

			return b.stateResponse()
		} else {
			return apiResponse{}, err
		}
	} else {
		return apiResponse{}, errors.New("session is not initialized")
	}

}

func (b *jsBridge) create(args []js.Value) (apiResponse, error) {

	config := demo.DefaultConfig()
	if len(args) > 0 && args[0].Type() == js.TypeString && args[0].String() != "" {
		if err := json.Unmarshal([]byte(args[0].String()), &config); err != nil {
			return apiResponse{}, err
		}
	}
	session, err := demo.NewSession(config)
	if err == nil {

		b.session = session
		return b.stateResponse()

	} else {
		return apiResponse{}, err
	}

}

func (b *jsBridge) setConfig(args []js.Value) (apiResponse, error) {

	if b.session != nil {

		if len(args) != 0 {

			var config demo.Config
			if err := json.Unmarshal([]byte(args[0].String()), &config); err == nil {

				if err := b.session.SetConfig(config); err == nil {

					return b.stateResponse()
				} else {
					return apiResponse{}, err
				}
			} else {
				return apiResponse{}, err
			}

		} else {
			return apiResponse{}, errors.New("setConfig requires a JSON configuration object")
		}
	} else {
		return apiResponse{}, errors.New("session is not initialized")
	}

}

func (b *jsBridge) setDataset(args []js.Value) (apiResponse, error) {

	if b.session != nil {

		if len(args) != 0 {

			if err := b.session.SetPreset(args[0].String(), demo.DefaultPresetPoints); err == nil {

				return b.stateResponse()
			} else {
				return apiResponse{}, err
			}
		} else {
			return apiResponse{}, errors.New("setDataset requires a dataset name")
		}
	} else {
		return apiResponse{}, errors.New("session is not initialized")
	}

}

func (b *jsBridge) clearPoints(args []js.Value) (apiResponse, error) {

	if b.session != nil {

		if err := b.session.ClearPoints(); err == nil {

			return b.stateResponse()
		} else {
			return apiResponse{}, err
		}
	} else {
		return apiResponse{}, errors.New("session is not initialized")
	}

}

func (b *jsBridge) evolve(args []js.Value) (apiResponse, error) {

	if b.session != nil {

		if err := b.session.Evolve(); err == nil {

			return b.stateResponse()
		} else {
			return apiResponse{}, err
		}
	} else {
		return apiResponse{}, errors.New("session is not initialized")
	}

}

func (b *jsBridge) backprop(args []js.Value) (apiResponse, error) {

	if b.session != nil {

		iterations := b.session.Config().BackpropIterations
		if len(args) > 0 && args[0].Type() == js.TypeNumber {
			iterations = args[0].Int()
		}
		if err := b.session.BackpropMore(iterations); err == nil {

			return b.stateResponse()
		} else {
			return apiResponse{}, err
		}

	} else {
		return apiResponse{}, errors.New("session is not initialized")
	}

}

func (b *jsBridge) resetPopulation(args []js.Value) (apiResponse, error) {

	if b.session != nil {

		if err := b.session.ResetPopulation(); err == nil {

			return b.stateResponse()
		} else {
			return apiResponse{}, err
		}
	} else {
		return apiResponse{}, errors.New("session is not initialized")
	}

}

func (b *jsBridge) predictGrid(args []js.Value) (apiResponse, error) {

	if b.session != nil {

		width, height := 64, 64
		if len(args) > 0 && args[0].Type() == js.TypeNumber {
			width = args[0].Int()
		}
		if len(args) > 1 && args[1].Type() == js.TypeNumber {
			height = args[1].Int()
		}
		grid, err := b.session.PredictGrid(width, height)
		if err == nil {

			return apiResponse{Grid: &gridResponse{
				Width:  width,
				Height: height,
				Data:   base64.StdEncoding.EncodeToString(grid),
			}}, nil
		} else {
			return apiResponse{}, err
		}

	} else {
		return apiResponse{}, errors.New("session is not initialized")
	}

}

func (b *jsBridge) object() js.Value {

	api := js.Global().Get("Object").New()

	bind := func(name string, method func([]js.Value) (apiResponse, error)) {
		api.Set(name, js.FuncOf(func(this js.Value, args []js.Value) any {
			return b.invoke(method, args)
		}))
	}

	bind("create", b.create)
	bind("setConfig", b.setConfig)
	bind("setDataset", b.setDataset)
	bind("addPoint", func(args []js.Value) (apiResponse, error) {
		if len(args) >= 3 {

			return b.addPoint(args[0].Float(), args[1].Float(), args[2].Float())
		} else {
			return apiResponse{}, errors.New("addPoint requires x, y, label")
		}

	})
	bind("clearPoints", b.clearPoints)
	bind("evolve", b.evolve)
	bind("backprop", b.backprop)
	bind("resetPopulation", b.resetPopulation)
	bind("predictGrid", b.predictGrid)
	bind("getState", func(args []js.Value) (apiResponse, error) {
		return b.stateResponse()
	})

	return api

}
