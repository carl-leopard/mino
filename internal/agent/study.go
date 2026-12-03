package agent

import (
	"encoding/json"
	"fmt"
	"log"
	"path/filepath"
	"runtime"
	"slices"
	"strings"
	"unicode/utf8"

	"github.com/openai/openai-go/v3/responses"
	"github.com/qshine/mino/internal/tools"
)

// study logs trace the Agent loop and the session state machine. They go to stderr
// and are not written to the JSONL session.
func studyLog(format string, args ...any) {
	_, file, line, ok := runtime.Caller(1)
	if !ok {
		file, line = "?", 0
	}
	log.Printf("study: %s:%d: "+format, append([]any{filepath.Base(file), line}, args...)...)
}

func studyPreview(text string) string {
	return studyCap(text, 80)
}

func studyCap(text string, limit int) string {
	if len(text) <= limit {
		return text
	}
	i := 0
	for n := 0; n < limit && i < len(text); n++ {
		_, size := utf8.DecodeRuneInString(text[i:])
		if size <= 0 {
			break
		}
		i += size
	}
	return text[:i] + "..."
}

func studyEndpoint(baseURL string) string {
	if strings.ContainsAny(baseURL, "@?#") || baseURL == "" {
		return "(not logged)"
	}
	return baseURL
}

func studyToolNames(registry map[string]tools.Tool) string {
	names := make([]string, 0, len(registry))
	for name := range registry {
		names = append(names, name)
	}
	slices.Sort(names)
	if len(names) == 0 {
		return "none"
	}
	return strings.Join(names, ",")
}

func studyCallList(calls []toolCall) string {
	if len(calls) == 0 {
		return "none"
	}
	parts := make([]string, len(calls))
	for i, call := range calls {
		parts[i] = call.Name + ":" + call.CallID
	}
	return strings.Join(parts, ", ")
}

func studyPendingCall(call *pendingCall) string {
	if call == nil {
		return "none"
	}
	return fmt.Sprintf("%s:%s started=%t resolved=%t", call.call.Name, call.call.CallID, call.started, call.resolved)
}

func studyOutputTypes(raws []json.RawMessage) []string {
	kinds := make([]string, 0, len(raws))
	for _, raw := range raws {
		var item struct{ Type string }
		if json.Unmarshal(raw, &item) != nil || item.Type == "" {
			kinds = append(kinds, "?")
			continue
		}
		kinds = append(kinds, item.Type)
	}
	return kinds
}

func studyFields(fields []tools.Field) string {
	if len(fields) == 0 {
		return "none"
	}
	parts := make([]string, len(fields))
	for i, field := range fields {
		parts[i] = field.Label + "=" + studyPreview(field.Value)
	}
	return strings.Join(parts, " | ")
}

func (s historyState) studyLine() string {
	turns := make([]string, 0, len(s.turns))
	for id := range s.turns {
		turns = append(turns, id)
	}
	slices.Sort(turns)
	calls := make([]string, len(s.pending.calls))
	for i, call := range s.pending.calls {
		calls[i] = studyPendingCall(&call)
	}
	var reply any
	if s.pending.reply != nil {
		reply = map[string]any{
			"text":         studyPreview(s.pending.reply.Text),
			"output_items": len(s.pending.reply.Output),
		}
	}
	encoded, err := json.Marshal(map[string]any{
		"seq": s.seq,
		"pending": map[string]any{
			"id":            s.pending.id,
			"prompt":        studyPreview(s.pending.prompt),
			"model_seen":    s.pending.modelSeen,
			"final":         s.pending.final,
			"reply":         reply,
			"calls":         calls,
			"pending_items": studyItems(s.pending.items),
		},
		"turns": turns,
		"input": studyItems(s.input),
	})
	if err != nil {
		return fmt.Sprintf("historyState{seq:%d,input_items:%d,pending:%s}", s.seq, len(s.input), s.pending.id)
	}
	return "historyState" + studyCap(string(encoded), 2000)
}

func studyItems(items responses.ResponseInputParam) []string {
	described := make([]string, len(items))
	for i, item := range items {
		described[i] = studyInputItem(item)
	}
	return described
}

func studyInputItem(item responses.ResponseInputItemUnionParam) string {
	raw, err := json.Marshal(item)
	if err != nil {
		return fmt.Sprintf("<unmarshalable:%T>", item)
	}
	if len(raw) > 8192 {
		return fmt.Sprintf("item bytes=%d", len(raw))
	}
	var head struct {
		Type, Role, Status, Name, CallID string
		Content, Output, Arguments       json.RawMessage
	}
	if err := json.Unmarshal(raw, &head); err != nil {
		return studyPreview(string(raw))
	}
	switch head.Type {
	case "function_call":
		return fmt.Sprintf("function_call name=%s call_id=%s args=%q", head.Name, head.CallID, studyPreview(string(head.Arguments)))
	case "function_call_output":
		return fmt.Sprintf("function_call_output call_id=%s output=%q", head.CallID, studyPreview(studyContentText(head.Output)))
	default:
		kind := head.Type
		if kind == "" {
			kind = "message"
		}
		return fmt.Sprintf("%s role=%s status=%s text=%q", kind, head.Role, head.Status, studyPreview(studyContentText(head.Content)))
	}
}

func studyContentText(content json.RawMessage) string {
	if len(content) == 0 {
		return ""
	}
	var text string
	if err := json.Unmarshal(content, &text); err == nil {
		return text
	}
	var parts []struct{ Type, Text, Refusal string }
	if err := json.Unmarshal(content, &parts); err != nil {
		return studyPreview(string(content))
	}
	var b strings.Builder
	for _, part := range parts {
		switch part.Type {
		case "output_text", "input_text", "text", "":
			b.WriteString(part.Text)
		case "refusal":
			b.WriteString(part.Refusal)
		}
	}
	return b.String()
}

func (r historyRecord) studyLine() string {
	result := "none"
	if r.Result != nil {
		exit := "none"
		if r.Result.ExitCode != nil {
			exit = fmt.Sprintf("%d", *r.Result.ExitCode)
		}
		result = fmt.Sprintf("%s exit=%s truncated=%t output_bytes=%d output=%q", r.Result.Status, exit, r.Result.Truncated, len(r.Result.Output), studyPreview(r.Result.Output))
	}
	args := ""
	if len(r.Arguments) > 0 {
		args = studyPreview(string(r.Arguments))
	}
	return fmt.Sprintf("v=%d seq=%d turn=%s kind=%s status=%s call_id=%s name=%s cwd=%s args=%q text=%q output_items=%d result=%s",
		r.Version, r.Seq, r.TurnID, r.Kind, r.Status, r.CallID, r.Name, r.CWD, args, studyPreview(r.Text), len(r.Output), result)
}
