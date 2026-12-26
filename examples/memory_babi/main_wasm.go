//go:build js && wasm

// Command memory_babi exposes the mini bAbI story memory session through a
// small JSON bridge for use in a browser WebAssembly page.
package main

import (
	"encoding/json"
	"errors"
	"syscall/js"

	demo "github.com/cookiengineer/goneat/examples/memory_babi/demo"
)

type apiResponse struct {
	OK    bool               `json:"ok"`
	Error string             `json:"error,omitempty"`
	State *demo.SessionState `json:"state,omitempty"`
}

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
	if marshal_err != nil {
		fallback, _ := json.Marshal(apiResponse{OK: false, Error: marshal_err.Error()})
		return string(fallback)
	}
	return string(payload)

}

func toString(value any) string {

	if err, ok := value.(error); ok == true {
		return err.Error()
	}
	if text, ok := value.(string); ok == true {
		return text
	}
	return "unknown error"

}

func (b *jsBridge) stateResponse() (apiResponse, error) {

	if b.session == nil {
		return apiResponse{}, errors.New("session is not initialized")
	}
	state := b.session.State()
	return apiResponse{State: &state}, nil

}

func (b *jsBridge) create(args []js.Value) (apiResponse, error) {

	config := demo.DefaultConfig()
	if len(args) > 0 && args[0].Type() == js.TypeString && args[0].String() != "" {
		if err := json.Unmarshal([]byte(args[0].String()), &config); err != nil {
			return apiResponse{}, err
		}
	}
	session, err := demo.NewSession(config)
	if err != nil {
		return apiResponse{}, err
	}
	b.session = session
	return b.stateResponse()

}

func (b *jsBridge) submit(args []js.Value) (apiResponse, error) {

	if b.session == nil {
		return apiResponse{}, errors.New("session is not initialized")
	}
	if len(args) == 0 || args[0].Type() != js.TypeString {
		return apiResponse{}, errors.New("submit requires a sentence")
	}
	if err := b.session.Submit(args[0].String()); err != nil {
		return apiResponse{}, err
	}
	return b.stateResponse()

}

func (b *jsBridge) undo(args []js.Value) (apiResponse, error) {

	if b.session == nil {
		return apiResponse{}, errors.New("session is not initialized")
	}
	if err := b.session.Undo(); err != nil {
		return apiResponse{}, err
	}
	return b.stateResponse()

}

func (b *jsBridge) restart(args []js.Value) (apiResponse, error) {

	if b.session == nil {
		return apiResponse{}, errors.New("session is not initialized")
	}
	if err := b.session.RestartStory(); err != nil {
		return apiResponse{}, err
	}
	return b.stateResponse()

}

func (b *jsBridge) object() js.Value {

	api := js.Global().Get("Object").New()
	bind := func(name string, method func([]js.Value) (apiResponse, error)) {
		api.Set(name, js.FuncOf(func(this js.Value, args []js.Value) any {
			return b.invoke(method, args)
		}))
	}

	bind("create", b.create)
	bind("submit", b.submit)
	bind("undo", b.undo)
	bind("restart", b.restart)
	bind("getState", func(args []js.Value) (apiResponse, error) {
		return b.stateResponse()
	})
	return api

}

func main() {

	bridge := &jsBridge{}
	js.Global().Set("goneatMemoryBabi", bridge.object())
	select {}

}
