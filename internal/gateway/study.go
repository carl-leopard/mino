package gateway

import (
	"log"
	"path/filepath"
	"runtime"
	"unicode/utf8"
)

// study logs trace the terminal side of one turn. They go to stderr and are not history.
func studyLog(format string, args ...any) {
	_, file, line, ok := runtime.Caller(1)
	if !ok {
		file, line = "?", 0
	}
	log.Printf("study: %s:%d: "+format, append([]any{filepath.Base(file), line}, args...)...)
}

func studyPreview(text string) string {
	const limit = 80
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
