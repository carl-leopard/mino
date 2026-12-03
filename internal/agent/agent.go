// Package agent owns the synchronous Agent loop and its durable session.
package agent

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"mime"
	"net/http"
	"strings"
	"time"

	"github.com/openai/openai-go/v3"
	"github.com/openai/openai-go/v3/option"
	"github.com/openai/openai-go/v3/packages/param"
	"github.com/openai/openai-go/v3/responses"
	"github.com/qshine/mino/internal/tools"
)

const maxModelRequests = 8
const maxToolCalls = 16
const maxResponseBytes = 8 << 20

var errResponseTooLarge = errors.New("Response exceeds the 8 MiB limit")
var ErrBusy = errors.New("The session is already processing a message")

// Handler is the gateway's only access to the Agent and its session.
type Handler interface {
	Start(context.Context, Interaction) error
	Handle(context.Context, string, Interaction) error
}

type Interaction interface {
	Emit(Event) error
	Confirm(context.Context, Confirmation) (bool, error)
}

type Event struct {
	Kind   string // response_started, text, tool_result, notice
	Text   string
	Result tools.Result
}

type Confirmation struct {
	Kind     string // tool
	ToolName string
	Fields   []tools.Field
	Warning  string
}

type Options struct{ BaseURL, APIKey, Model, Instructions string }

type Agent struct {
	session     *Session
	options     Options
	api         responses.ResponseService
	httpClient  *http.Client
	tools       map[string]tools.Tool
	definitions []responses.ToolUnionParam
}

func New(options Options, session *Session, available []tools.Tool) (*Agent, error) {
	if session == nil {
		return nil, errors.New("Agent requires a session")
	}
	registry, err := toolRegistry(available)
	if err != nil {
		return nil, err
	}
	a := &Agent{session: session, options: options, tools: registry, httpClient: &http.Client{
		Timeout:       2 * time.Minute,
		CheckRedirect: func(*http.Request, []*http.Request) error { return http.ErrUseLastResponse },
	}}
	for _, tool := range available {
		d := tool.Definition()
		definition := responses.ToolParamOfFunction(d.Name, d.Parameters, d.Strict)
		definition.OfFunction.Description = openai.String(d.Description)
		a.definitions = append(a.definitions, definition)
	}
	// The service constructor does not load OPENAI_* environment defaults.
	a.api = responses.NewResponseService(option.WithBaseURL(options.BaseURL), option.WithAPIKey(options.APIKey), option.WithHTTPClient(a.httpClient), option.WithMaxRetries(0), option.WithMiddleware(checkResponse))
	studyLog("New: client ready model=%s base_url=%s retries=0 tools=%s instructions_bytes=%d. The API key is not logged.", options.Model, studyEndpoint(options.BaseURL), studyToolNames(registry), len(options.Instructions))
	return a, nil
}

func toolRegistry(available []tools.Tool) (map[string]tools.Tool, error) {
	registry := make(map[string]tools.Tool, len(available))
	for _, tool := range available {
		if tool == nil {
			return nil, errors.New("Tool must not be nil")
		}
		name := tool.Definition().Name
		if strings.TrimSpace(name) == "" || registry[name] != nil {
			return nil, errors.New("Tool names must be non-empty and unique")
		}
		registry[name] = tool
	}
	return registry, nil
}

func (a *Agent) Start(ctx context.Context, interaction Interaction) error {
	if !a.session.busy.TryLock() {
		studyLog("Start: rejected. The session is already processing a message.")
		return ErrBusy
	}
	defer a.session.busy.Unlock()
	if err := ctx.Err(); err != nil {
		studyLog("Start: cancelled before the prompt: %v", err)
		return err
	}
	studyLog("Start: session lock acquired. Show a replay notice, if any, before the prompt. %s", a.session.state.studyLine())
	if a.session.notice != "" {
		studyLog("Start: notice: %s", studyPreview(a.session.notice))
		if err := interaction.Emit(Event{Kind: "notice", Text: a.session.notice}); err != nil {
			return err
		}
	}
	return nil
}

// Handle makes the user message durable before entering runLoop. Session serializes
// the complete turn, including approvals, so different gateways cannot interleave it.
func (a *Agent) Handle(ctx context.Context, message string, interaction Interaction) error {
	if !a.session.busy.TryLock() {
		studyLog("Handle: rejected. The session is already processing a message, so this question is not written.")
		return ErrBusy
	}
	defer a.session.busy.Unlock()
	if err := ctx.Err(); err != nil {
		studyLog("Handle: cancelled before the question is saved: %v", err)
		return err
	}
	if !validHistoryText(message) {
		studyLog("Handle: rejected. Input must be non-empty UTF-8, so nothing is written.")
		return errors.New("Input must be non-empty UTF-8 text")
	}
	studyLog("Handle: start prompt=%q. Save user_message before any model request. %s", studyPreview(message), a.session.state.studyLine())
	if err := a.session.append(historyRecord{TurnID: newHistoryID(), Kind: "user_message", Text: message}); err != nil {
		studyLog("Handle: user_message was not saved. The model request will not be sent.")
		return &StorageError{err}
	}
	studyLog("Handle: user_message is on disk. Enter runLoop. state.input still has only completed turns. %s", a.session.state.studyLine())
	return a.runLoop(ctx, interaction)
}

// runLoop keeps each model request, completed response, and tool step in one place.
func (a *Agent) runLoop(ctx context.Context, interaction Interaction) error {
	s := a.session
	id := s.state.pending.id
	for request := 1; request <= maxModelRequests; request++ {
		if err := ctx.Err(); err != nil {
			studyLog("runLoop: cancelled before model request %d.", request)
			return a.stopTurn(err)
		}
		if err := interaction.Emit(Event{Kind: "response_started"}); err != nil {
			studyLog("runLoop: the gateway could not start the reply display. Stop the turn.")
			return a.stopTurn(err)
		}
		input := append(append(responses.ResponseInputParam{}, s.state.input...), userInput(s.state.pending.prompt))
		input = append(input, s.state.pending.items...)
		studyLog("runLoop: model request %d/%d. input_items=%d = %d completed-history + the current question + %d item(s) saved earlier in this turn. model=%s instructions_bytes=%d tools=%s store=false parallel_tool_calls=false.", request, maxModelRequests, len(input), len(s.state.input), len(s.state.pending.items), a.options.Model, len(a.options.Instructions), studyToolNames(a.tools))

		var response *http.Response
		stream := a.api.NewStreaming(ctx, responses.ResponseNewParams{
			Model: a.options.Model, Instructions: openai.String(a.options.Instructions),
			Input: responses.ResponseNewParamsInputUnion{OfInputItemList: input},
			Store: openai.Bool(false), Include: []responses.ResponseIncludable{responses.ResponseIncludableReasoningEncryptedContent},
			Tools: a.definitions, ParallelToolCalls: openai.Bool(false),
		}, option.WithResponseInto(&response))
		var reply modelReply
		var text strings.Builder
		var responseErr error
		completed, refusing := false, false
		deltas := 0
		for stream.Next() {
			event := stream.Current()
			switch event.Type {
			case "response.output_text.delta", "response.refusal.delta":
				deltas++
				studyLog("runLoop: event %s #%d bytes=%d. Display only; history is unchanged.", event.Type, deltas, len(event.Delta))
				text.WriteString(event.Delta)
				delta := event.Delta
				if event.Type == "response.refusal.delta" && !refusing {
					delta = "Model refused: " + delta
					refusing = true
				}
				responseErr = interaction.Emit(Event{Kind: "text", Text: delta})
			case "response.completed":
				result := event.Response
				studyLog("runLoop: event response.completed status=%s output_items=%d deltas=%d", result.Status, len(result.Output), deltas)
				rawError := result.JSON.Error.Raw()
				if result.Status == "failed" || (rawError != "" && rawError != "null") {
					responseErr = errors.New("Model generation failed. Check the service status and model settings.")
				} else if result.Status != "completed" {
					responseErr = errors.New("Model response is incomplete. Try again or shorten your question.")
				} else {
					reply.Text = text.String()
					for _, item := range result.Output {
						reply.Output = append(reply.Output, json.RawMessage(item.RawJSON()))
					}
					_, responseErr = reply.inputItems()
					completed = responseErr == nil
					if responseErr != nil {
						studyLog("runLoop: completed output cannot be saved: %v", responseErr)
					}
				}
			case "response.failed", "error":
				studyLog("runLoop: event %s", event.Type)
				responseErr = errors.New("Model generation failed. Check the service status and model settings.")
			case "response.incomplete":
				studyLog("runLoop: event response.incomplete")
				responseErr = errors.New("Model response is incomplete. Try again or shorten your question.")
			default:
				studyLog("runLoop: ignore event %s", event.Type)
			}
			if responseErr != nil || completed {
				break
			}
		}
		if responseErr == nil && !completed {
			responseErr = streamFailure(stream.Err(), response)
			studyLog("runLoop: stream ended before a completed response: %v", responseErr)
		}
		stream.Close()
		if responseErr != nil {
			studyLog("runLoop: model request %d failed. No tool call from this response will run.", request)
			return a.stopTurn(responseErr)
		}

		calls := reply.calls()
		studyLog("runLoop: response %d is complete. text=%q calls=%s. Fragments already on screen are not history until model_response is saved.", request, studyPreview(reply.Text), studyCallList(calls))
		for _, call := range calls {
			for _, old := range s.state.pending.calls {
				if old.call.CallID == call.CallID {
					studyLog("runLoop: model reused call_id %s. No call from this response will execute.", call.CallID)
					return a.stopTurn(errors.New("Model reused a tool call identifier; no calls from this response were executed"))
				}
			}
		}
		// Sync before asking for approval or acting on any tool request.
		studyLog("runLoop: SAVE model_response before approval or execution. calls=%d.", len(calls))
		if err := s.append(historyRecord{TurnID: id, Kind: "model_response", Text: reply.Text, Output: reply.Output}); err != nil {
			studyLog("runLoop: model_response was not saved. Do not approve or execute calls from this response.")
			return &StorageError{fmt.Errorf("Answer displayed or response received, but saving history could not be confirmed: %w", err)}
		}
		if len(calls) == 0 {
			studyLog("runLoop: no tool calls. SAVE turn_end completed so this turn can be replayed.")
			if err := s.finishTurn("completed"); err != nil {
				return &StorageError{err}
			}
			studyLog("runLoop: turn %s completed. %s", id, s.state.studyLine())
			return nil
		}
		if request == maxModelRequests || len(s.state.pending.calls) > maxToolCalls {
			studyLog("runLoop: this batch will not run. request=%d/%d calls_in_turn=%d limit=%d. Unstarted calls are closed as not_executed.", request, maxModelRequests, len(s.state.pending.calls), maxToolCalls)
			return a.stopTurn(errors.New("Tool limit reached."))
		}
		for i, call := range calls {
			if err := ctx.Err(); err != nil {
				studyLog("runLoop: cancelled before call %s. It has no tool_start, so recovery will mark it not_executed.", call.CallID)
				return a.stopTurn(err)
			}
			studyLog("runLoop: call %d/%d name=%s call_id=%s arguments=%q. Approve, save tool_start, execute, then save tool_result before the next model request.", i+1, len(calls), call.Name, call.CallID, studyPreview(call.Arguments))
			result, err := a.runCall(ctx, id, call, interaction)
			if err != nil {
				var storage *StorageError
				if errors.As(err, &storage) {
					studyLog("runLoop: stopping because history could not be saved. %v", err)
					return err
				}
				studyLog("runLoop: call %s stopped the turn: %v", call.CallID, err)
				return a.stopTurn(err)
			}
			studyLog("runLoop: SAVE tool_result before another model request. call_id=%s status=%s", call.CallID, result.Status)
			if err := s.append(historyRecord{TurnID: id, Kind: "tool_result", CallID: call.CallID, Result: &result}); err != nil {
				studyLog("runLoop: tool_result was not saved. Do not retry the command and do not ask the model again.")
				return &StorageError{fmt.Errorf("Tool result was not reliably saved. The command will not be retried: %w", err)}
			}
			if err := interaction.Emit(Event{Kind: "tool_result", Result: result}); err != nil {
				return a.stopTurn(err)
			}
			if ctx.Err() != nil || result.Status == "cancelled" {
				studyLog("runLoop: call %s ended cancelled. Stop without another model request.", call.CallID)
				return a.stopTurn(context.Canceled)
			}
			studyLog("runLoop: call %s is paired in this turn. Ask the model again or finish on the next response. %s", call.CallID, s.state.studyLine())
		}
	}
	studyLog("runLoop: request limit exhausted.")
	return a.stopTurn(errors.New("Tool limit reached."))
}

func (a *Agent) runCall(ctx context.Context, id string, call toolCall, interaction Interaction) (tools.Result, error) {
	tool, ok := a.tools[call.Name]
	if !ok {
		studyLog("runCall: unknown tool %q. No approval and no Execute. Result status=unknown_tool.", call.Name)
		return tools.Result{Status: "unknown_tool", Output: "Unknown tool. Use a tool from the supplied definitions."}, nil
	}
	prepared, err := tool.Prepare(call.Arguments)
	if err != nil {
		studyLog("runCall: Prepare failed for %s. No approval and no Execute. Result status=invalid_arguments.", call.CallID)
		return tools.Result{Status: "invalid_arguments", Output: err.Error()}, nil
	}
	studyLog("runCall: Prepare succeeded call_id=%s. Ask the gateway to confirm display fields only. Execute has not been called. %s", call.CallID, studyFields(prepared.Fields))
	// Give the gateway a copy of display data, never the executable arguments.
	approved, err := interaction.Confirm(ctx, Confirmation{Kind: "tool", ToolName: call.Name, Fields: append([]tools.Field(nil), prepared.Fields...), Warning: prepared.Warning})
	if err != nil {
		studyLog("runCall: confirmation ended without a decision. No tool_start was written. %v", err)
		return tools.Result{}, err
	}
	if !approved {
		studyLog("runCall: user did not approve call_id=%s. Result status=denied. No tool_start and no Execute.", call.CallID)
		return tools.Result{Status: "denied", Output: "The user did not approve this command. Do not retry without a new user request."}, nil
	}
	if err := ctx.Err(); err != nil {
		studyLog("runCall: cancelled after approval and before tool_start. call_id=%s was not started.", call.CallID)
		return tools.Result{}, err
	}
	studyLog("runCall: approved. SAVE tool_start before Execute. call_id=%s name=%s cwd=%s", call.CallID, call.Name, prepared.Directory)
	if err := a.session.append(historyRecord{TurnID: id, Kind: "tool_start", CallID: call.CallID, Name: call.Name, Arguments: prepared.Arguments, CWD: prepared.Directory}); err != nil {
		studyLog("runCall: tool_start was not saved. Execute will not run.")
		return tools.Result{}, &StorageError{err}
	}
	studyLog("runCall: tool_start is durable. Execute call_id=%s now. A crash after this line is recovered as unknown, not retried.", call.CallID)
	return tool.Execute(ctx, prepared), nil
}

func (a *Agent) stopTurn(cause error) error {
	status := "failed"
	if errors.Is(cause, context.Canceled) || errors.Is(cause, io.EOF) {
		status = "cancelled"
	}
	studyLog("stopTurn: end the turn as %s. Unresolved calls are closed by finishTurn and are not run. cause=%v", status, cause)
	if err := a.session.finishTurn(status); err != nil {
		studyLog("stopTurn: could not save the ending. Chat stops so a later request cannot miss this boundary.")
		return &StorageError{err}
	}
	studyLog("stopTurn: turn closed as %s and left out of context. %s", status, a.session.state.studyLine())
	return cause
}

// StorageError tells any gateway that continuing could lose durable conversation state.
type StorageError struct{ err error }

func (e *StorageError) Error() string { return e.err.Error() }
func (e *StorageError) Unwrap() error { return e.err }

func streamFailure(err error, response *http.Response) error {
	switch {
	case errors.Is(err, context.Canceled):
		return context.Canceled
	case errors.Is(err, context.DeadlineExceeded):
		return fmt.Errorf("Request timed out: %w", err)
	case errors.Is(err, errResponseTooLarge):
		return errResponseTooLarge
	case response != nil && (response.StatusCode < 200 || response.StatusCode >= 300):
		return fmt.Errorf("Responses API returned HTTP %d (%s). Check the URL, API key, model access, or quota.", response.StatusCode, http.StatusText(response.StatusCode))
	case err != nil && response != nil:
		return errors.New("The server returned an invalid or unreadable Responses API stream. Check that your endpoint supports streaming (text/event-stream).")
	case err != nil:
		return errors.New("Request failed. Check your connection and base_url in ~/.mino/config.json.")
	default:
		return errors.New("Model response is incomplete: the stream ended before completion. Try again.")
	}
}

type modelReply struct {
	Text   string
	Output []json.RawMessage
}

func userInput(text string) responses.ResponseInputItemUnionParam {
	return responses.ResponseInputItemParamOfMessage(text, responses.EasyInputMessageRoleUser)
}

func (r modelReply) inputItems() (responses.ResponseInputParam, error) {
	studyLog("inputItems: check %d output item(s) before they can be stored or sent again. text=%q", len(r.Output), studyPreview(r.Text))
	if len(r.Output) == 0 {
		if !validHistoryText(r.Text) {
			studyLog("inputItems: rejected. There is no output item and the streamed text is empty.")
			return nil, errors.New("The model returned no text or tool calls")
		}
		studyLog("inputItems: output is empty. Build one assistant message from streamed text %q.", studyPreview(r.Text))
		return responses.ResponseInputParam{responses.ResponseInputItemParamOfMessage(r.Text, responses.EasyInputMessageRoleAssistant)}, nil
	}
	items := make(responses.ResponseInputParam, 0, len(r.Output))
	hasMessage, hasCall := false, false
	seen := make(map[string]bool)
	var kinds []string
	for _, raw := range r.Output {
		var item struct {
			Type, Role, Status, Phase string
			Content                   []struct{ Type, Text, Refusal string }
		}
		if err := json.Unmarshal(raw, &item); err != nil {
			studyLog("inputItems: rejected. An output item is not JSON.")
			return nil, errors.New("Invalid model output in history")
		}
		kinds = append(kinds, item.Type)
		switch item.Type {
		case "message":
			if item.Role != "assistant" {
				studyLog("inputItems: rejected message role %q.", item.Role)
				return nil, errors.New("History output must contain only assistant messages")
			}
			if (item.Status != "" && item.Status != "completed") || (item.Phase != "" && item.Phase != "commentary" && item.Phase != "final_answer") {
				studyLog("inputItems: rejected message status %q phase %q.", item.Status, item.Phase)
				return nil, errors.New("Invalid assistant status or phase in history")
			}
			hasContent := false
			for _, part := range item.Content {
				switch part.Type {
				case "output_text":
					hasContent = hasContent || validHistoryText(part.Text)
				case "refusal":
					hasContent = hasContent || validHistoryText(part.Refusal)
				default:
					studyLog("inputItems: rejected assistant content type %q.", part.Type)
					return nil, errors.New("Unsupported assistant content in history")
				}
			}
			if !hasContent {
				studyLog("inputItems: rejected. Assistant message has no text.")
				return nil, errors.New("Assistant message in history has no text")
			}
			hasMessage = true
		case "reasoning":
			if item.Role != "" {
				studyLog("inputItems: rejected reasoning item with role %q.", item.Role)
				return nil, errors.New("Invalid reasoning item in history")
			}
		case "function_call":
			var call toolCall
			if err := json.Unmarshal(raw, &call); err != nil || !validHistoryText(call.CallID) || len(call.CallID) > 512 || !validHistoryText(call.Name) || seen[call.CallID] || (item.Status != "" && item.Status != "completed") {
				studyLog("inputItems: rejected function_call call_id=%q name=%q status=%q duplicate=%t.", call.CallID, call.Name, item.Status, seen[call.CallID])
				return nil, errors.New("Invalid or duplicate tool call identifier, name, or status")
			}
			seen[call.CallID], hasCall = true, true
			studyLog("inputItems: accept function_call name=%s call_id=%s. The call_id is what later pairs the result.", call.Name, call.CallID)
		default:
			studyLog("inputItems: rejected unsupported output type %q. This response will not be saved.", item.Type)
			return nil, errors.New("Unsupported model output; this endpoint must support Responses function calls and stateless replay")
		}
		// Preserve the full output item, including phase and encrypted reasoning state.
		// https://developers.openai.com/api/docs/guides/conversation-state
		items = append(items, param.Override[responses.ResponseInputItemUnionParam](raw))
	}
	if !hasMessage && !hasCall {
		studyLog("inputItems: rejected. Output types %v contain neither an assistant message nor a tool call.", kinds)
		return nil, errors.New("The model returned no text or tool calls")
	}
	studyLog("inputItems: keep %d request item(s) types=%v. Text is not a substitute for these items.", len(items), kinds)
	return items, nil
}

type toolCall struct {
	CallID    string `json:"call_id"`
	Name      string `json:"name"`
	Arguments string `json:"arguments"`
}

// Calls are extracted only from the validated, completed response.
func (r modelReply) calls() []toolCall {
	var calls []toolCall
	for _, raw := range r.Output {
		var item struct {
			Type string
			toolCall
		}
		if json.Unmarshal(raw, &item) == nil && item.Type == "function_call" {
			calls = append(calls, item.toolCall)
		}
	}
	return calls
}

// checkResponse enforces HTTP limits without buffering the stream before display.
func checkResponse(req *http.Request, next option.MiddlewareNext) (*http.Response, error) {
	response, err := next(req)
	if err != nil {
		studyLog("respond: HTTP request failed before a response: %v", err)
		return response, err
	}
	studyLog("respond: HTTP %d %s", response.StatusCode, response.Header.Get("Content-Type"))
	if response.StatusCode < 200 || response.StatusCode >= 300 {
		studyLog("respond: unexpected HTTP status. The error body is discarded so private input is not displayed.")
		// Do not read or display a server error body, which may contain private input.
		response.Body.Close()
		return response, errors.New("Unexpected HTTP status")
	}
	mediaType, _, err := mime.ParseMediaType(response.Header.Get("Content-Type"))
	if err != nil || mediaType != "text/event-stream" {
		studyLog("respond: expected text/event-stream. This endpoint cannot be used as a Responses stream.")
		response.Body.Close()
		return response, errors.New("Expected a Responses API stream")
	}
	studyLog("respond: stream accepted. Body is capped at 8 MiB.")
	response.Body = &limitedResponseBody{ReadCloser: response.Body, remaining: maxResponseBytes}
	return response, nil
}

type limitedResponseBody struct {
	io.ReadCloser
	remaining int
}

func (b *limitedResponseBody) Read(p []byte) (int, error) {
	// Read at most one byte past the limit to distinguish exact size from overflow.
	if len(p) > b.remaining+1 {
		p = p[:b.remaining+1]
	}
	n, err := b.ReadCloser.Read(p)
	if n > b.remaining {
		return 0, errResponseTooLarge
	}
	b.remaining -= n
	return n, err
}
