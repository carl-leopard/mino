package mino

import (
	"log"
	"path/filepath"
	"runtime"
	"strings"
	"unicode/utf8"
)

// study logs trace startup for learners. They go to stderr and are not part of the session.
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
	// A rejected URL can still contain credentials. Only log one that cannot.
	if strings.ContainsAny(baseURL, "@?#") || baseURL == "" {
		return "(not logged)"
	}
	return baseURL
}
