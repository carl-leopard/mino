package agent

import (
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"maps"
	"path/filepath"
	"slices"
	"sync"
	"unicode/utf8"

	"github.com/openai/openai-go/v3"
	"github.com/openai/openai-go/v3/responses"
	"github.com/qshine/mino/internal/tools"
)

// Session owns the in-memory replay state. append commits memory only after the
// complete JSONL write and Sync succeed. Gateways never modify this state.
type Session struct {
	*history
	state historyState
	busy  sync.Mutex
}

type historyRecord struct {
	Version   int               `json:"v"`
	Seq       int               `json:"seq"`
	TurnID    string            `json:"turn_id"`
	Kind      string            `json:"kind"`
	Text      string            `json:"text,omitempty"`
	Output    []json.RawMessage `json:"output,omitempty"`
	Status    string            `json:"status,omitempty"`
	CallID    string            `json:"call_id,omitempty"`
	Name      string            `json:"name,omitempty"`
	Arguments json.RawMessage   `json:"arguments,omitempty"`
	CWD       string            `json:"cwd,omitempty"`
	Result    *tools.Result     `json:"result,omitempty"`
}

type pendingTurn struct {
	id, prompt string
	reply      *modelReply
	items      responses.ResponseInputParam
	calls      []pendingCall
	final      bool
	modelSeen  bool
}

type historyState struct {
	tools   map[string]tools.Tool
	seq     int
	pending pendingTurn
	turns   map[string]bool
	input   responses.ResponseInputParam
}

func (h *Session) append(records ...historyRecord) error {
	if h.broken {
		studyLog("append: refused because an earlier write failed and broken=true. Live memory stays. %s", h.state.studyLine())
		return errors.New("History is unavailable after a write failure. Restart Mino.")
	}
	studyLog("append: validate %d record(s) on a copy. Live memory changes only after write and sync. %s", len(records), h.state.studyLine())
	var data bytes.Buffer
	next := h.state.clone()
	for i := range records {
		r := &records[i]
		r.Version, r.Seq = 2, h.state.seq+i+1
		studyLog("append: prepared %s", r.studyLine())
		if err := next.apply(*r); err != nil {
			studyLog("append: copy rejected the record. Disk and live memory stay unchanged.")
			return fmt.Errorf("Invalid history transition: %w", err)
		}
		line, err := json.Marshal(r)
		if err != nil {
			return errors.New("Failed to encode history record")
		}
		if len(line)+1 > maxHistoryRecordBytes {
			studyLog("append: record exceeds 16 MiB. The copy is discarded and nothing is written.")
			return errors.New("History record exceeds the 16 MiB limit")
		}
		data.Write(line)
		data.WriteByte('\n')
	}
	if h.size+int64(data.Len()) > maxHistoryBytes {
		studyLog("append: refused. History would exceed 64 MiB. Nothing is written.")
		return errors.New("History reached the 64 MiB limit. Back it up and move it aside before restarting.")
	}
	n, err := h.writer.Write(data.Bytes())
	if err == nil && n != data.Len() {
		err = io.ErrShortWrite
	}
	if err == nil {
		err = h.writer.Sync()
	}
	if err != nil {
		h.broken = true
		studyLog("append: write or sync failed; broken=true. The copy is discarded, so live memory stays at the last committed state. %v", err)
		return fmt.Errorf("Failed to save history: %w", err)
	}
	h.size += int64(n)
	h.state = next
	studyLog("append: write and sync confirmed %d bytes. Live memory now matches the copy. %s", n, h.state.studyLine())
	return nil
}

type pendingCall struct {
	call              toolCall
	started, resolved bool
}

func (s historyState) clone() historyState {
	s.turns = maps.Clone(s.turns)
	s.input = slices.Clone(s.input)
	s.pending.items = slices.Clone(s.pending.items)
	s.pending.calls = slices.Clone(s.pending.calls)
	return s
}

func (p *pendingTurn) unresolved() *pendingCall {
	for i := range p.calls {
		if !p.calls[i].resolved {
			return &p.calls[i]
		}
	}
	return nil
}

func (s *historyState) apply(r historyRecord) error {
	studyLog("apply enter %s. working state before: %s", r.studyLine(), s.studyLine())
	detail, err := s.transition(r)
	if err != nil {
		studyLog("apply rejected: %v", err)
		return err
	}
	studyLog("apply result: %s. working state after: %s", detail, s.studyLine())
	return nil
}

func (s *historyState) transition(r historyRecord) (string, error) {
	invalid := errors.New("invalid history fields or turn order")
	if r.Version == 1 {
		studyLog("apply: reading a chapter 02 record (v=1). Tool fields are not allowed on it.")
	}
	if (r.Version != 1 && r.Version != 2) || r.Seq != s.seq+1 || !validHistoryID(r.TurnID) {
		studyLog("apply rejected %s. version=%d (want 1 or 2), seq=%d (want %d), turn_id_valid=%t.", r.studyLine(), r.Version, r.Seq, s.seq+1, validHistoryID(r.TurnID))
		return "", invalid
	}
	toolFields := r.CallID != "" || r.Name != "" || r.Arguments != nil || r.CWD != "" || r.Result != nil
	if toolFields && (r.Version != 2 || (r.Kind != "tool_start" && r.Kind != "tool_result")) {
		studyLog("apply rejected: tool fields belong only on a v=2 tool_start or tool_result.")
		return "", invalid
	}
	if r.Version == 1 && r.Kind != "user_message" && r.Kind != "assistant_message" && r.Kind != "turn_end" {
		studyLog("apply rejected: chapter 02 records cannot use kind %q.", r.Kind)
		return "", invalid
	}
	p := &s.pending
	var detail string
	switch r.Kind {
	case "user_message":
		switch {
		case p.id != "":
			studyLog("apply user_message rejected: turn %s is still pending with prompt %q.", p.id, studyPreview(p.prompt))
			return "", invalid
		case s.turns[r.TurnID]:
			studyLog("apply user_message rejected: turn %s was already used.", r.TurnID)
			return "", invalid
		case !validHistoryText(r.Text):
			studyLog("apply user_message rejected: text must be non-empty UTF-8. bytes=%d.", len(r.Text))
			return "", invalid
		case r.Status != "":
			studyLog("apply user_message rejected: status %q does not belong on a question.", r.Status)
			return "", invalid
		case len(r.Output) != 0:
			studyLog("apply user_message rejected: a question carries %d output item(s).", len(r.Output))
			return "", invalid
		}
		*p = pendingTurn{id: r.TurnID, prompt: r.Text}
		s.turns[r.TurnID] = true
		detail = fmt.Sprintf("user_message: pending holds prompt %q. state.input does not include this question yet.", studyPreview(r.Text))
	case "assistant_message": // Chapter 02 records remain readable.
		if p.id != r.TurnID || p.reply != nil || p.modelSeen || !validHistoryText(r.Text) || r.Status != "" {
			studyLog("apply assistant_message rejected: it must be the first reply of pending turn %q.", p.id)
			return "", invalid
		}
		reply := modelReply{Text: r.Text, Output: r.Output}
		if _, err := reply.inputItems(); err != nil {
			studyLog("apply assistant_message rejected: output cannot be replayed. %v", err)
			return "", err
		}
		if len(reply.calls()) != 0 {
			studyLog("apply assistant_message rejected: a chapter 02 record cannot carry tool calls.")
			return "", invalid
		}
		p.reply = &reply
		detail = fmt.Sprintf("assistant_message: chapter 02 reply %q is held until turn_end. It enters context only if that ending is completed.", studyPreview(r.Text))
	case "model_response":
		if p.id != r.TurnID || p.reply != nil || p.final || p.unresolved() != nil || r.Status != "" {
			studyLog("apply model_response rejected: pending=%q final=%t unresolved=%s. A new response waits until every earlier call has a result.", p.id, p.final, studyPendingCall(p.unresolved()))
			return "", invalid
		}
		reply := modelReply{Text: r.Text, Output: r.Output}
		items, err := reply.inputItems()
		if err != nil {
			studyLog("apply model_response rejected: output cannot be sent again. %v", err)
			return "", err
		}
		calls := reply.calls()
		for _, call := range calls {
			for _, previous := range p.calls {
				if previous.call.CallID == call.CallID {
					studyLog("apply model_response rejected: call_id %s was already used in this turn.", call.CallID)
					return "", errors.New("reused tool call identifier")
				}
			}
			p.calls = append(p.calls, pendingCall{call: call})
		}
		p.items = append(p.items, items...)
		p.modelSeen, p.final = true, len(calls) == 0
		detail = fmt.Sprintf("model_response: this turn gains %d output item(s) %v and calls [%s]. final=%t because a response with no calls can complete the turn. These items stay out of state.input until turn_end completed.", len(items), studyOutputTypes(r.Output), studyCallList(calls), p.final)
	case "tool_start":
		call := p.unresolved()
		if p.id != r.TurnID || call == nil || call.started || call.call.CallID != r.CallID || call.call.Name != r.Name || r.Arguments == nil || (r.CWD != "" && !filepath.IsAbs(r.CWD)) || r.Result != nil || r.Text != "" || len(r.Output) != 0 || r.Status != "" {
			studyLog("apply tool_start rejected: it must match the next unresolved call. pending=%q next=%s record_call=%s record_name=%s arguments_present=%t cwd=%q", p.id, studyPendingCall(call), r.CallID, r.Name, r.Arguments != nil, r.CWD)
			return "", invalid
		}
		tool := s.tools[r.Name]
		if tool == nil {
			studyLog("apply tool_start rejected: tool %q is not available, so the started call cannot be checked.", r.Name)
			return "", errors.New("History contains a started call for an unavailable tool")
		}
		prepared, err := tool.Prepare(call.call.Arguments)
		if err != nil || !sameArguments(prepared.Arguments, r.Arguments) {
			studyLog("apply tool_start rejected: stored arguments do not match Prepare. Replay will not run the call.")
			return "", invalid
		}
		if prepared.Directory != "" && !filepath.IsAbs(r.CWD) {
			studyLog("apply tool_start rejected: a command with a directory needs an absolute cwd.")
			return "", invalid
		}
		call.started = true
		detail = fmt.Sprintf("tool_start: call %s is marked started. Replay does not run it. A crash before tool_result closes it as unknown.", r.CallID)
	case "tool_result":
		call := p.unresolved()
		if p.id != r.TurnID || call == nil || call.call.CallID != r.CallID || r.Result == nil || r.Text != "" || len(r.Output) != 0 || r.Status != "" || r.Name != "" || r.Arguments != nil || r.CWD != "" {
			studyLog("apply tool_result rejected: it must pair with the next unresolved call. pending=%q next=%s record_call=%s result_present=%t", p.id, studyPendingCall(call), r.CallID, r.Result != nil)
			return "", invalid
		}
		if err := validateToolResult(*r.Result, call.started); err != nil {
			studyLog("apply tool_result rejected: status=%s started=%t. A call without tool_start can only be denied, invalid, unknown, or not_executed. %v", r.Result.Status, call.started, err)
			return "", err
		}
		started := call.started
		p.items = append(p.items, toolResultInput(r.CallID, *r.Result))
		call.resolved = true
		meaning := "Bash was not started"
		if started {
			meaning = "a start record exists, so this is the saved outcome and must not be rerun"
		}
		detail = fmt.Sprintf("tool_result: call %s is resolved as %s (%s). A function_call_output joins this turn's items. state.input is unchanged until turn_end completed.", r.CallID, r.Result.Status, meaning)
	case "turn_end":
		if p.id != r.TurnID || r.Text != "" || len(r.Output) != 0 || p.unresolved() != nil {
			studyLog("apply turn_end rejected: pending=%q unresolved=%s. An ending waits until every call has a result.", p.id, studyPendingCall(p.unresolved()))
			return "", invalid
		}
		prompt := p.prompt
		before := len(s.input)
		pendingItems := len(p.items)
		switch r.Status {
		case "completed":
			if p.reply != nil {
				items, err := p.reply.inputItems()
				if err != nil {
					studyLog("apply turn_end completed rejected: the chapter 02 reply cannot enter context. %v", err)
					return "", err
				}
				p.items = items
				pendingItems = len(p.items)
			} else if !p.final {
				studyLog("apply turn_end completed rejected: turn %s has prompt %q but the last model response still requested tools.", r.TurnID, studyPreview(prompt))
				return "", errors.New("completed turn has no answer")
			}
		case "failed", "cancelled", "interrupted":
		default:
			studyLog("apply turn_end rejected: status %q is not completed, failed, cancelled, or interrupted.", r.Status)
			return "", invalid
		}
		// Only completed turns enter context. A failed tool turn stays on disk,
		// including results that may describe real effects, but is not replayed.
		if r.Status == "completed" {
			s.input = append(s.input, userInput(p.prompt))
			s.input = append(s.input, p.items...)
			detail = fmt.Sprintf("turn_end completed: context gains prompt %q plus %d item(s). state.input %d -> %d. Later requests can replay this turn. Pending is cleared.", studyPreview(prompt), pendingItems, before, len(s.input))
		} else {
			detail = fmt.Sprintf("turn_end %s: prompt %q and %d in-turn item(s) stay in the file and out of state.input (%d items). The model will not see this turn. Pending is cleared.", r.Status, studyPreview(prompt), pendingItems, before)
		}
		*p = pendingTurn{}
	default:
		studyLog("apply rejected: kind %q is not a session record.", r.Kind)
		return "", errors.New("unknown record kind")
	}
	s.seq = r.Seq
	return detail, nil
}

func toolResultInput(id string, result tools.Result) responses.ResponseInputItemUnionParam {
	raw, _ := json.Marshal(result)
	item := responses.ResponseInputItemParamOfFunctionCallOutput(string(raw))
	item.OfFunctionCallOutput.CallID = openai.String(id)
	return item
}

func validateToolResult(r tools.Result, started bool) error {
	invalid := errors.New("invalid tool result")
	if !utf8.ValidString(r.Output) || len(r.Output) > tools.OutputLimit {
		return invalid
	}
	switch r.Status {
	case "completed", "failed", "timed_out", "output_limit", "cancelled":
		if !started {
			return invalid
		}
	case "unknown":
		if !started || r.ExitCode != nil || r.Truncated {
			return invalid
		}
	case "denied", "invalid_arguments", "unknown_tool", "not_executed":
		if started || r.ExitCode != nil || r.Truncated {
			return invalid
		}
	default:
		return invalid
	}
	if r.ExitCode != nil && *r.ExitCode < 0 {
		return invalid
	}
	if r.Status == "completed" && r.ExitCode != nil && *r.ExitCode != 0 {
		return invalid
	}
	if r.Status == "output_limit" && !r.Truncated {
		return invalid
	}
	return nil
}

// finishTurn closes every outstanding call without ever running it. A start
// without a result is unknown, including a crash just before process creation.
func (h *Session) finishTurn(status string) error {
	studyLog("finishTurn: close turn %s as %s. Unresolved calls are recorded and are not run. %s", h.state.pending.id, status, h.state.studyLine())
	var records []historyRecord
	for _, call := range h.state.pending.calls {
		if call.resolved {
			studyLog("finishTurn: call %s already has a result. Leave it.", call.call.CallID)
			continue
		}
		result := tools.Result{Status: "not_executed", Output: "Command was not executed; the turn stopped."}
		if call.started {
			result = tools.Result{Status: "unknown", Output: "Execution was started but its result was not saved. The operation may have happened. Do not automatically retry it."}
			studyLog("finishTurn: call %s has tool_start but no result. Record unknown. The command may have run; it will not be retried.", call.call.CallID)
		} else {
			studyLog("finishTurn: call %s has no tool_start. Record not_executed.", call.call.CallID)
		}
		records = append(records, historyRecord{TurnID: h.state.pending.id, Kind: "tool_result", CallID: call.call.CallID, Result: &result})
	}
	studyLog("finishTurn: append the closures and turn_end %s. Only a completed ending enters context.", status)
	records = append(records, historyRecord{TurnID: h.state.pending.id, Kind: "turn_end", Status: status})
	return h.append(records...)
}

// Compare complete JSON values, including whitespace-insensitive object fields.
func sameArguments(a, b json.RawMessage) bool {
	var left, right any
	if !json.Valid(a) || !json.Valid(b) {
		return false
	}
	// Tool arguments may contain integers beyond float64's exact range.
	ldecoder, rdecoder := json.NewDecoder(bytes.NewReader(a)), json.NewDecoder(bytes.NewReader(b))
	ldecoder.UseNumber()
	rdecoder.UseNumber()
	if ldecoder.Decode(&left) != nil || rdecoder.Decode(&right) != nil {
		return false
	}
	l, _ := json.Marshal(left)
	r, _ := json.Marshal(right)
	return bytes.Equal(l, r)
}
