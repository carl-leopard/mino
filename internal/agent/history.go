package agent

import (
	"bytes"
	"crypto/rand"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"strings"
	"syscall"
	"unicode/utf8"

	"github.com/qshine/mino/internal/tools"
)

const maxHistoryRecordBytes = 16 << 20
const maxHistoryBytes = 64 << 20

// Only the write/sync boundary is replaceable, to test short writes and disk failures.
type historyWriter interface {
	Write([]byte) (int, error)
	Sync() error
}

type history struct {
	file, lock *os.File
	writer     historyWriter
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

// OpenSession restores the one saved conversation without executing tools. The
// file is named by its session ID, so later releases can add more conversations
// beside it without moving this one.
func OpenSession(dir string, available []tools.Tool) (_ *Session, err error) {
	registry, err := toolRegistry(available)
	if err != nil {
		return nil, err
	}
	if err := secureSessionDirectory(dir); err != nil {
		return nil, err
	}
	h := &Session{history: &history{}, state: historyState{turns: make(map[string]bool), tools: registry}}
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
	h.writer = h.file
	studyLog("OpenSession: lock held. Session file %s. Replay does not execute tools or call the model.", path)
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
		studyLog("OpenSession: replay failed. The session is not used. %v", err)
		return nil, err
	}
	if h.state.pending.id != "" {
		hadTools := len(h.state.pending.calls) > 0
		studyLog("OpenSession: pending turn %s has no turn_end. Close it as interrupted without running anything. had_tool_calls=%t. %s", h.state.pending.id, hadTools, h.state.studyLine())
		if err = h.finishTurn("interrupted"); err != nil {
			studyLog("OpenSession: could not close the pending turn: %v", err)
			return nil, err
		}
		if hadTools {
			h.notice += "An interrupted tool turn was retained but excluded from context. Commands it started may already have run; none was retried.\n"
		} else {
			h.notice += "An interrupted turn was retained but excluded from context. It was not retried.\n"
		}
		studyLog("OpenSession: interrupted turn is on disk and out of context. %s", h.state.studyLine())
	} else {
		studyLog("OpenSession: no pending turn. Context is ready. %s", h.state.studyLine())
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

func (h *history) Close() error {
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

func validHistoryText(text string) bool {
	return utf8.ValidString(text) && strings.TrimSpace(text) != ""
}

func (h *Session) load(data []byte) error {
	studyLog("load: replaying %d bytes through apply. state.input starts empty. Tools are not executed.", len(data))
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
			studyLog("load: stopped at line %d. The file is unchanged and this session is not used. %v", lineNo, err)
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

func syncHistoryDirectory(path string) error {
	dir, err := os.Open(path)
	if err != nil {
		return err
	}
	defer dir.Close()
	return dir.Sync()
}
