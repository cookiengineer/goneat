//go:build js && wasm

package main

import demo "github.com/cookiengineer/goneat/examples/memory_inspector/demo"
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

func (b *jsBridge) train(args []js.Value) (apiResponse, error) {

	if b.session != nil {

		epochs := b.session.Config().Epochs
		if len(args) > 0 && args[0].Type() == js.TypeNumber {
			epochs = args[0].Int()
		}
		if err := b.session.Train(epochs); err == nil {

			return b.stateResponse()
		} else {
			return apiResponse{}, err
		}

	} else {
		return apiResponse{}, errors.New("session is not initialized")
	}

}

func (b *jsBridge) resetTraining(args []js.Value) (apiResponse, error) {

	if b.session != nil {

		if err := b.session.Reset(); err == nil {

			return b.stateResponse()
		} else {
			return apiResponse{}, err
		}
	} else {
		return apiResponse{}, errors.New("session is not initialized")
	}

}

func (b *jsBridge) resetInspector(args []js.Value) (apiResponse, error) {

	if b.session != nil {

		if err := b.session.ResetInspector(); err == nil {

			return b.stateResponse()
		} else {
			return apiResponse{}, err
		}
	} else {
		return apiResponse{}, errors.New("session is not initialized")
	}

}

func (b *jsBridge) read(args []js.Value) (apiResponse, error) {

	if b.session != nil {

		if len(args) != 0 && args[0].Type() == js.TypeString {

			var request directReadRequest
			if err := json.Unmarshal([]byte(args[0].String()), &request); err == nil {

				if err := b.session.Read(request.Key, request.Strength); err == nil {

					return b.stateResponse()
				} else {
					return apiResponse{}, err
				}
			} else {
				return apiResponse{}, err
			}

		} else {
			return apiResponse{}, errors.New("read requires a JSON request")
		}
	} else {
		return apiResponse{}, errors.New("session is not initialized")
	}

}

func (b *jsBridge) write(args []js.Value) (apiResponse, error) {

	if b.session != nil {

		if len(args) != 0 && args[0].Type() == js.TypeString {

			var request directWriteRequest
			if err := json.Unmarshal([]byte(args[0].String()), &request); err == nil {

				if err := b.session.Write(request.Key, request.Value, request.Strength, request.Addressing, request.Overwrite); err == nil {

					return b.stateResponse()
				} else {
					return apiResponse{}, err
				}
			} else {
				return apiResponse{}, err
			}

		} else {
			return apiResponse{}, errors.New("write requires a JSON request")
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
	bind("train", b.train)
	bind("resetTraining", b.resetTraining)
	bind("resetInspector", b.resetInspector)
	bind("read", b.read)
	bind("write", b.write)
	bind("getState", func(args []js.Value) (apiResponse, error) {
		return b.stateResponse()
	})
	return api

}
