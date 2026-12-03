package agent

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"

	"github.com/openai/openai-go/v3/packages/param"
	"github.com/openai/openai-go/v3/responses"
)

type modelReply struct {
	Text   string
	Output []json.RawMessage
}

func userInput(text string) responses.ResponseInputItemUnionParam {
	return responses.ResponseInputItemParamOfMessage(text, responses.EasyInputMessageRoleUser)
}

func (r modelReply) inputItems() (responses.ResponseInputParam, error) {
	studyLog("inputItems: start. modelReply: %+v", r)
	if !validHistoryText(r.Text) {
		studyLog("inputItems: rejected. Reply text is empty, so nothing can enter state.input.")
		return nil, errors.New("The model returned no text")
	}
	if len(r.Output) == 0 {
		studyLog("inputItems: output is empty. Build one assistant message from streamed text %q.", studyPreview(r.Text))
		return responses.ResponseInputParam{responses.ResponseInputItemParamOfMessage(r.Text, responses.EasyInputMessageRoleAssistant)}, nil
	}
	items := make(responses.ResponseInputParam, 0, len(r.Output))
	var kinds []string
	hasMessage := false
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
		default:
			studyLog("inputItems: rejected unsupported output type %q. This turn will not be saved.", item.Type)
			return nil, errors.New("This chapter supports text replies only; unsupported model output was not saved")
		}
		// Preserve the full output item, including phase and encrypted reasoning state.
		// https://developers.openai.com/api/docs/guides/conversation-state
		items = append(items, param.Override[responses.ResponseInputItemUnionParam](raw))
	}
	if !hasMessage {
		studyLog("inputItems: rejected. Output types %v contain no assistant message.", kinds)
		return nil, errors.New("Model output contains no assistant message")
	}
	studyLog("inputItems: keep %d request item(s) from output types %v. Text %q is not a substitute for these items.", len(items), kinds, studyPreview(r.Text))
	return items, nil
}

type Agent struct {
	history *Session
	client  *responsesClient
}

// A storage failure must stop the terminal even when cancellation happens concurrently.
type StorageError struct{ err error }

func (e *StorageError) Error() string { return e.err.Error() }
func (e *StorageError) Unwrap() error { return e.err }

func (c *Agent) Handle(ctx context.Context, prompt string, emit func(string) error) error {
	if err := ctx.Err(); err != nil {
		return err
	}
	if !validHistoryText(prompt) {
		return errors.New("Input must be non-empty UTF-8 text")
	}
	h := c.history
	id := newHistoryID()
	studyLog("Handle: start turn %s prompt=%q. %s", id, studyPreview(prompt), h.state.studyLine())
	if err := h.append(historyRecord{TurnID: id, Kind: "user_message", Text: prompt}); err != nil {
		studyLog("Handle: user_message was not saved. The model request will not be sent.")
		return &StorageError{err}
	}
	studyLog("Handle: user_message is on disk. state.input still has only completed turns (%d items); the request adds this question separately.", len(h.state.input))
	input := append(append(responses.ResponseInputParam{}, h.state.input...), userInput(prompt))
	studyLog("Handle: request input has %d items (%d completed-history items + the current question).", len(input), len(h.state.input))
	reply, err := c.client.respond(ctx, input, emit)
	if err != nil {
		status := "failed"
		if errors.Is(err, context.Canceled) {
			status = "cancelled"
		}
		studyLog("Handle: respond ended with %s. Append turn_end only; displayed fragments are not stored. %v", status, err)
		if saveErr := h.append(historyRecord{TurnID: id, Kind: "turn_end", Status: status}); saveErr != nil {
			studyLog("Handle: turn_end %s was not saved. Chat stops.", status)
			return &StorageError{saveErr}
		}
		studyLog("Handle: turn %s closed as %s and left out of state.input. %s", id, status, h.state.studyLine())
		return err
	}
	studyLog("Handle: respond completed text=%q output_items=%d. Append assistant_message and turn_end completed together.", studyPreview(reply.Text), len(reply.Output))
	if err := h.append(
		historyRecord{TurnID: id, Kind: "assistant_message", Text: reply.Text, Output: reply.Output},
		historyRecord{TurnID: id, Kind: "turn_end", Status: "completed"},
	); err != nil {
		studyLog("Handle: the answer is already displayed, but saving was not confirmed. Chat stops.")
		return &StorageError{fmt.Errorf("Answer displayed, but saving history could not be confirmed: %w", err)}
	}
	studyLog("Handle: turn %s is completed and now part of state.input. %s", id, h.state.studyLine())
	return nil
}

func New(options Options, instructions string, session *Session) *Agent {
	return &Agent{history: session, client: newResponsesClient(options, instructions)}
}

// Fatal tells a gateway that a storage failure must stop chat, even during cancellation.
func (e *StorageError) Fatal() bool { return true }
