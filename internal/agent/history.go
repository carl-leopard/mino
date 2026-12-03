package agent

import (
	"bytes"
	"crypto/rand"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"log"
	"os"
	"path/filepath"
	"runtime"
	"slices"
	"strings"
	"syscall"
	"unicode/utf8"

	"github.com/openai/openai-go/v3/responses"
)

const maxHistoryRecordBytes = 16 << 20
const maxHistoryBytes = 64 << 20

type historyRecord struct {
	Version int               `json:"v"`
	Seq     int               `json:"seq"`
	TurnID  string            `json:"turn_id"`
	Kind    string            `json:"kind"`
	Text    string            `json:"text,omitempty"`
	Output  []json.RawMessage `json:"output,omitempty"`
	Status  string            `json:"status,omitempty"`
}

type pendingTurn struct {
	id, prompt string
	reply      *modelReply
}

type historyState struct {
	seq     int
	pending pendingTurn
	turns   map[string]bool
	input   responses.ResponseInputParam
}

// Only the write/sync boundary is replaceable, to test short writes and disk failures.
type historyWriter interface {
	Write([]byte) (int, error)
	Sync() error
}

type Session struct {
	file, lock *os.File
	writer     historyWriter
	state      historyState
	size       int64
	broken     bool
	notice     string
}

func newHistoryID() string {
	var id [16]byte
	rand.Read(id[:])
	return hex.EncodeToString(id[:])
}

func validHistoryID(id string) bool {
	if len(id) != 32 || strings.ToLower(id) != id {
		return false
	}
	_, err := hex.DecodeString(id)
	return err == nil
}

// OpenSession opens the one saved conversation in the private application
// directory prepared at startup. The file is named by its session ID, so later
// releases can add more conversations beside it without moving this one.
func OpenSession(dir string) (_ *Session, err error) {
	h := &Session{state: historyState{turns: make(map[string]bool)}}
	defer func() {
		if err != nil {
			h.Close()
		}
	}()
	h.lock, err = openPrivateHistoryFile(filepath.Join(dir, "sessions.lock"))
	if err != nil {
		return nil, err
	}
	if err = syscall.Flock(int(h.lock.Fd()), syscall.LOCK_EX|syscall.LOCK_NB); err != nil {
		return nil, errors.New("History is in use by another Mino process. Close it and try again.")
	}
	sessions := filepath.Join(dir, "sessions")
	if err = secureSessionDirectory(sessions); err != nil {
		return nil, err
	}
	path, err := conversationPath(sessions)
	if err != nil {
		return nil, err
	}
	h.file, err = openPrivateHistoryFile(path)
	if err != nil {
		return nil, err
	}
	studyLog("OpenSession: lock held. Session file %s", path)
	h.writer = h.file
	for _, d := range []string{sessions, dir} {
		if err = syncHistoryDirectory(d); err != nil {
			return nil, fmt.Errorf("Failed to sync history directory: %w", err)
		}
	}
	info, err := h.file.Stat()
	if err != nil {
		return nil, fmt.Errorf("Failed to inspect history: %w", err)
	}
	if info.Size() > maxHistoryBytes {
		return nil, errors.New("History exceeds the 64 MiB limit. Back it up and move it aside before restarting.")
	}
	data, err := io.ReadAll(io.LimitReader(h.file, maxHistoryBytes+1))
	if err != nil {
		return nil, fmt.Errorf("Failed to read history: %w", err)
	}
	if len(data) > maxHistoryBytes {
		return nil, errors.New("History exceeds the 64 MiB limit")
	}
	if err = h.load(data); err != nil {
		return nil, err
	}
	if h.state.pending.id != "" {
		studyLog("OpenSession: pending turn %s has no turn_end after replay; appending interrupted. It stays out of state.input. %s", h.state.pending.id, h.state.studyLine())
		if err = h.append(historyRecord{TurnID: h.state.pending.id, Kind: "turn_end", Status: "interrupted"}); err != nil {
			return nil, err
		}
		h.notice += "An interrupted turn was retained but excluded from context. It was not retried.\n"
		studyLog("OpenSession: interrupted turn_end stored. %s", h.state.studyLine())
	} else {
		studyLog("OpenSession: replay left no pending turn. Context is ready. %s", h.state.studyLine())
	}
	return h, nil
}

func secureSessionDirectory(dir string) error {
	if !filepath.IsAbs(dir) {
		return errors.New("Session directory must be absolute")
	}
	if err := os.Mkdir(dir, 0700); err != nil && !errors.Is(err, os.ErrExist) {
		return err
	}
	info, err := os.Lstat(dir)
	if err != nil {
		return err
	}
	if !info.IsDir() {
		return errors.New("Session directory must not be a file or symbolic link")
	}
	return os.Chmod(dir, 0700)
}

// conversationPath finds the saved conversation, or names a new one on first use.
func conversationPath(dir string) (string, error) {
	entries, err := os.ReadDir(dir)
	if err != nil {
		return "", fmt.Errorf("Failed to read saved conversations: %w", err)
	}
	var found []string
	for _, entry := range entries {
		id := strings.TrimSuffix(entry.Name(), ".jsonl")
		if entry.Name() == id+".jsonl" && validHistoryID(id) {
			found = append(found, entry.Name())
		}
	}
	switch len(found) {
	case 0:
		return filepath.Join(dir, newHistoryID()+".jsonl"), nil
	case 1:
		return filepath.Join(dir, found[0]), nil
	}
	return "", errors.New("~/.mino/sessions contains more than one conversation. This release keeps one conversation; use a release that supports multiple sessions.")
}

func openPrivateHistoryFile(path string) (*os.File, error) {
	// O_NOFOLLOW closes the check/open symlink race; NONBLOCK avoids blocking on a FIFO.
	fd, err := syscall.Open(path, syscall.O_RDWR|syscall.O_CREAT|syscall.O_APPEND|syscall.O_NOFOLLOW|syscall.O_NONBLOCK|syscall.O_CLOEXEC, 0600)
	if err != nil {
		return nil, fmt.Errorf("Failed to open %s safely: %w", filepath.Base(path), err)
	}
	f := os.NewFile(uintptr(fd), path)
	info, err := f.Stat()
	if err == nil && !info.Mode().IsRegular() {
		err = errors.New("must be a regular file")
	}
	if err == nil {
		err = f.Chmod(0600)
	}
	if err != nil {
		f.Close()
		return nil, fmt.Errorf("Failed to secure %s: %w", filepath.Base(path), err)
	}
	return f, nil
}

func (h *Session) Close() error {
	var err error
	if h.file != nil {
		err = h.file.Close()
	}
	// Closing releases flock; never unlink the stable lock file.
	if h.lock != nil {
		err = errors.Join(err, h.lock.Close())
	}
	return err
}

func (h *Session) append(records ...historyRecord) error {
	if h.broken {
		studyLog("append: refused because an earlier write failed and broken=true. %s", h.state.studyLine())
		return errors.New("History is unavailable after a write failure. Restart Mino.")
	}
	var data bytes.Buffer
	for i := range records {
		r := &records[i]
		r.Version, r.Seq = 1, h.state.seq+i+1
		line, err := json.Marshal(r)
		if err != nil {
			return errors.New("Failed to encode history record")
		}
		if len(line)+1 > maxHistoryRecordBytes {
			return errors.New("History record exceeds the 16 MiB limit")
		}
		data.Write(line)
		data.WriteByte('\n')
		studyLog("append: prepared %s", r.studyLine())
	}
	if h.size+int64(data.Len()) > maxHistoryBytes {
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
		studyLog("append: write or sync failed; broken=true, so apply will not run. %v", err)
		return fmt.Errorf("Failed to save history: %w", err)
	}
	h.size += int64(n)
	studyLog("append: write and sync confirmed %d bytes. Applying %d record(s) to memory.", n, len(records))
	for _, record := range records {
		if err := h.state.apply(record); err != nil {
			h.broken = true
			studyLog("append: apply failed; broken=true. %s: %v", record.studyLine(), err)
			return fmt.Errorf("Invalid history transition: %w", err)
		}
	}
	return nil
}

func (s *historyState) apply(r historyRecord) error {
	studyLog("apply enter %s. memory before: %s", r.studyLine(), s.studyLine())
	if r.Version != 1 || r.Seq != s.seq+1 || !validHistoryID(r.TurnID) {
		studyLog("apply rejected %s. version=%d (want 1), seq=%d (want %d), turn_id_valid=%t.", r.studyLine(), r.Version, r.Seq, s.seq+1, validHistoryID(r.TurnID))
		return errors.New("invalid version, sequence, or identifier")
	}
	before := len(s.input)
	var detail string
	switch r.Kind {
	case "user_message":
		switch {
		case s.pending.id != "":
			studyLog("apply user_message rejected: turn %s is still pending with prompt %q. A new question cannot start.", s.pending.id, studyPreview(s.pending.prompt))
			return errors.New("invalid user message or turn order")
		case s.turns[r.TurnID]:
			studyLog("apply user_message rejected: turn %s was already used.", r.TurnID)
			return errors.New("invalid user message or turn order")
		case !validHistoryText(r.Text):
			studyLog("apply user_message rejected: text must be non-empty UTF-8. bytes=%d.", len(r.Text))
			return errors.New("invalid user message or turn order")
		case r.Status != "":
			studyLog("apply user_message rejected: status %q does not belong on a question.", r.Status)
			return errors.New("invalid user message or turn order")
		case len(r.Output) != 0:
			studyLog("apply user_message rejected: a question carries %d output item(s).", len(r.Output))
			return errors.New("invalid user message or turn order")
		}
		s.pending = pendingTurn{id: r.TurnID, prompt: r.Text}
		s.turns[r.TurnID] = true
		detail = fmt.Sprintf("user_message: pending now holds prompt %q. seen_turns gains %s. state.input stays %d and does not include this question yet.", studyPreview(r.Text), r.TurnID, before)
	case "assistant_message":
		switch {
		case s.pending.id != r.TurnID:
			studyLog("apply assistant_message rejected: record turn %s does not match pending %q.", r.TurnID, s.pending.id)
			return errors.New("invalid assistant message or turn order")
		case s.pending.reply != nil:
			studyLog("apply assistant_message rejected: turn %s already holds reply %q.", r.TurnID, studyPreview(s.pending.reply.Text))
			return errors.New("invalid assistant message or turn order")
		case !validHistoryText(r.Text):
			studyLog("apply assistant_message rejected: text must be non-empty UTF-8. bytes=%d.", len(r.Text))
			return errors.New("invalid assistant message or turn order")
		case r.Status != "":
			studyLog("apply assistant_message rejected: status %q belongs on turn_end.", r.Status)
			return errors.New("invalid assistant message or turn order")
		}
		reply := modelReply{Text: r.Text, Output: r.Output}
		if _, err := reply.inputItems(); err != nil {
			studyLog("apply assistant_message rejected: output cannot be replayed later. text=%q output_items=%d err=%v", studyPreview(r.Text), len(r.Output), err)
			return err
		}
		s.pending.reply = &reply
		detail = fmt.Sprintf("assistant_message: pending.reply holds text %q and %d output item(s) for prompt %q. state.input stays %d until turn_end completed.", studyPreview(r.Text), len(r.Output), studyPreview(s.pending.prompt), before)
	case "turn_end":
		switch {
		case s.pending.id != r.TurnID:
			studyLog("apply turn_end rejected: record turn %s does not match pending %q.", r.TurnID, s.pending.id)
			return errors.New("invalid turn ending")
		case r.Text != "":
			studyLog("apply turn_end rejected: ending record contains text %q. Answer text belongs on assistant_message.", studyPreview(r.Text))
			return errors.New("invalid turn ending")
		case len(r.Output) != 0:
			studyLog("apply turn_end rejected: ending record contains %d output item(s).", len(r.Output))
			return errors.New("invalid turn ending")
		}
		switch r.Status {
		case "completed":
			if s.pending.reply == nil {
				studyLog("apply turn_end completed rejected: turn %s has prompt %q but no assistant_message.", r.TurnID, studyPreview(s.pending.prompt))
				return errors.New("completed turn has no answer")
			}
			items, err := s.pending.reply.inputItems()
			if err != nil {
				studyLog("apply turn_end completed rejected: reply %q cannot enter state.input. %v", studyPreview(s.pending.reply.Text), err)
				return err
			}
			s.input = append(s.input, userInput(s.pending.prompt))
			s.input = append(s.input, items...)
			detail = fmt.Sprintf("turn_end completed: context gains prompt %q plus reply %q as 1 user item and %d output item(s). state.input %d -> %d. pending %s is cleared.", studyPreview(s.pending.prompt), studyPreview(s.pending.reply.Text), len(items), before, len(s.input), s.pending.id)
		case "failed", "cancelled", "interrupted":
			reply := "no reply was held"
			if s.pending.reply != nil {
				reply = fmt.Sprintf("held reply %q is discarded from context", studyPreview(s.pending.reply.Text))
			}
			detail = fmt.Sprintf("turn_end %s: prompt %q stays in the file and out of state.input (%d items). %s. pending %s is cleared.", r.Status, studyPreview(s.pending.prompt), before, reply, s.pending.id)
		default:
			studyLog("apply turn_end rejected: status %q is not completed, failed, cancelled, or interrupted.", r.Status)
			return errors.New("unknown turn status")
		}
		s.pending = pendingTurn{}
	default:
		studyLog("apply rejected: kind %q is not user_message, assistant_message, or turn_end.", r.Kind)
		return errors.New("unknown record kind")
	}
	s.seq = r.Seq
	studyLog("apply result: %s memory after: %s", detail, s.studyLine())
	return nil
}

func validHistoryText(text string) bool {
	return utf8.ValidString(text) && strings.TrimSpace(text) != ""
}

func (h *Session) load(data []byte) error {
	studyLog("load: replaying %d bytes through apply. state.input starts empty.", len(data))
	for offset, lineNo := 0, 1; offset < len(data); lineNo++ {
		end := bytes.IndexByte(data[offset:], '\n')
		if end < 0 {
			return h.recoverTail(data, offset)
		}
		end += offset
		line := data[offset:end]
		if len(line)+1 > maxHistoryRecordBytes {
			return fmt.Errorf("History line %d exceeds the 16 MiB limit", lineNo)
		}
		if !json.Valid(line) {
			if end+1 == len(data) {
				return h.recoverTail(data, offset)
			}
			studyLog("load: line %d is invalid JSON in the middle of the file. Stop without changing the file.", lineNo)
			return fmt.Errorf("Invalid JSON in history at line %d. Restore a valid backup before restarting.", lineNo)
		}
		var record historyRecord
		decoder := json.NewDecoder(bytes.NewReader(line))
		decoder.DisallowUnknownFields()
		if !utf8.Valid(line) {
			return fmt.Errorf("Invalid UTF-8 in history at line %d", lineNo)
		}
		if err := decoder.Decode(&record); err != nil {
			return fmt.Errorf("Invalid history fields at line %d", lineNo)
		}
		studyLog("load: line %d %s", lineNo, record.studyLine())
		if err := h.state.apply(record); err != nil {
			studyLog("load: stopped at line %d. File is unchanged. %v", lineNo, err)
			return fmt.Errorf("Invalid history at line %d: %w", lineNo, err)
		}
		offset = end + 1
	}
	h.size = int64(len(data))
	studyLog("load: replay finished. %s", h.state.studyLine())
	return nil
}

func (h *Session) recoverTail(data []byte, offset int) error {
	studyLog("load: incomplete tail at byte %d of %d. Backup the file, truncate the tail, and do not apply those bytes.", offset, len(data))
	backup, err := os.CreateTemp(filepath.Dir(h.file.Name()), strings.TrimSuffix(filepath.Base(h.file.Name()), ".jsonl")+"-recovery-*.jsonl")
	if err != nil {
		return fmt.Errorf("Failed to create history recovery backup: %w", err)
	}
	name := backup.Name()
	n, err := backup.Write(data)
	if err == nil && n != len(data) {
		err = io.ErrShortWrite
	}
	if err == nil {
		err = backup.Sync()
	}
	err = errors.Join(err, backup.Close())
	if err == nil {
		err = syncHistoryDirectory(filepath.Dir(name))
	}
	if err != nil {
		return fmt.Errorf("Failed to save recovery backup; history was not changed: %w", err)
	}
	if err := h.file.Truncate(int64(offset)); err != nil {
		return fmt.Errorf("Failed to repair history; backup at %s: %w", name, err)
	}
	if err := h.file.Sync(); err != nil {
		return fmt.Errorf("Failed to sync repaired history; backup at %s: %w", name, err)
	}
	h.size = int64(offset)
	h.notice = fmt.Sprintf("Recovered an incomplete history tail. Original saved to %s.\n", name)
	studyLog("load: tail removed. Backup %s. Replayed bytes=%d. %s", name, offset, h.state.studyLine())
	return nil
}

func (s historyState) studyLine() string {
	turns := make([]string, 0, len(s.turns))
	for id := range s.turns {
		turns = append(turns, id)
	}
	slices.Sort(turns)
	input := make([]string, len(s.input))
	for i, item := range s.input {
		input[i] = studyInputItem(item)
	}
	var reply any
	if s.pending.reply != nil {
		reply = map[string]any{
			"text":         s.pending.reply.Text,
			"output_items": len(s.pending.reply.Output),
		}
	}
	encoded, err := json.Marshal(map[string]any{
		"seq": s.seq,
		"pending": map[string]any{
			"id":     s.pending.id,
			"prompt": s.pending.prompt,
			"reply":  reply,
		},
		"turns": turns,
		"input": input,
	})
	if err != nil {
		return fmt.Sprintf("historyState{seq:%d,input_items:%d}", s.seq, len(s.input))
	}
	return "historyState" + string(encoded)
}

func studyInputItem(item responses.ResponseInputItemUnionParam) string {
	raw, err := json.Marshal(item)
	if err != nil {
		return fmt.Sprintf("<unmarshalable:%T>", item)
	}
	var head struct {
		Type, Role, Status string
		Content            json.RawMessage
	}
	if err := json.Unmarshal(raw, &head); err != nil {
		return studyPreview(string(raw))
	}
	text := studyContentText(head.Content)
	kind := head.Type
	if kind == "" {
		kind = "message"
	}
	return fmt.Sprintf("%s role=%s status=%s text=%q bytes=%d", kind, head.Role, head.Status, studyPreview(text), len(raw))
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
	return fmt.Sprintf("v=%d seq=%d turn=%s kind=%s status=%s text=%q output_items=%d", r.Version, r.Seq, r.TurnID, r.Kind, r.Status, studyPreview(r.Text), len(r.Output))
}

func studyPreview(text string) string {
	const limit = 60
	runes := []rune(text)
	if len(runes) <= limit {
		return text
	}
	return string(runes[:limit]) + "..."
}

func studyLog(format string, args ...any) {
	_, file, line, ok := runtime.Caller(1)
	if !ok {
		file, line = "?", 0
	}
	log.Printf("study: %s:%d: "+format, append([]any{filepath.Base(file), line}, args...)...)
}

func syncHistoryDirectory(path string) error {
	dir, err := os.Open(path)
	if err != nil {
		return err
	}
	defer dir.Close()
	return dir.Sync()
}

func (h *Session) Notice() string { return h.notice }
