package gateway

import (
	"bufio"
	"context"
	"errors"
	"fmt"
	"io"
	"log"
	"path/filepath"
	"runtime"
	"strings"
	"unicode"
)

// Run renders input and streamed answers around a synchronous message handler.
func Run(ctx context.Context, input io.Reader, output, errorOutput io.Writer, respond func(context.Context, string, func(string) error) error) error {
	ctx, cancel := context.WithCancel(ctx)
	defer cancel()
	studyLog("terminal: chat loop started")
	fmt.Fprintln(output, "Mino - Chapter 02: Conversation History")
	fmt.Fprintln(output, "History is saved locally and restored on startup. Use /exit, Ctrl+D, or Ctrl+C to quit.")
	lines := scanLines(ctx, input)
	for {
		fmt.Fprint(output, "\nYou> ")
		select {
		case <-ctx.Done():
			studyLog("terminal: cancelled while waiting for input")
			fmt.Fprintln(output)
			return nil
		case line, ok := <-lines:
			if !ok {
				studyLog("terminal: input closed")
				fmt.Fprintln(output)
				return nil
			}
			if line.err != nil {
				return fmt.Errorf("Failed to read input (each line must be smaller than 1 MiB): %w", line.err)
			}
			prompt := strings.TrimSpace(line.text)
			if prompt == "/exit" {
				studyLog("terminal: /exit")
				fmt.Fprintln(output, "Goodbye.")
				return nil
			}
			if prompt == "" {
				studyLog("terminal: blank line ignored; no request")
				continue
			}
			if ctx.Err() != nil {
				return nil
			}
			if _, err := fmt.Fprint(output, "\nAssistant> "); err != nil {
				return errors.New("Failed to write terminal output")
			}
			studyLog("terminal: question %q. Call Handle and emit each delta to the screen.", studyPreview(prompt))
			var writeErr error
			err := respond(ctx, prompt, func(delta string) error {
				_, writeErr = fmt.Fprint(output, Text(delta))
				return writeErr
			})
			if writeErr != nil {
				studyLog("terminal: writing a delta failed. Stop the chat.")
				return errors.New("Failed to write terminal output")
			}
			fmt.Fprintln(output)
			var storageErr interface {
				error
				Fatal() bool
			}
			if errors.As(err, &storageErr) && storageErr.Fatal() {
				studyLog("terminal: history storage failed. Stop the chat: %v", err)
				return err
			}
			if ctx.Err() != nil {
				studyLog("terminal: cancelled during the reply")
				fmt.Fprintln(output)
				return nil
			}
			if err != nil {
				studyLog("terminal: this turn failed and the prompt returns: %v", err)
				fmt.Fprintln(errorOutput, "Error: "+Text(err.Error()))
				continue
			}
			studyLog("terminal: turn finished. Prompt for the next question.")
		}
	}
}

type inputLine struct {
	text string
	err  error
}

// 扫描放在一个 goroutine 中，让主循环等待终端输入时也能响应 Ctrl+C。
// stdin 的阻塞读取由进程退出结束；调用者传入其他流时负责关闭该流。
func scanLines(ctx context.Context, input io.Reader) <-chan inputLine {
	lines := make(chan inputLine)
	go func() {
		defer close(lines)
		scanner := bufio.NewScanner(input)
		scanner.Buffer(make([]byte, 4096), 1<<20)
		for scanner.Scan() {
			select {
			case lines <- inputLine{text: scanner.Text()}:
			case <-ctx.Done():
				return
			}
		}
		if err := scanner.Err(); err != nil {
			select {
			case lines <- inputLine{err: err}:
			case <-ctx.Done():
			}
		}
	}()
	return lines
}

// 模型输出是文本，不能让控制字符在终端执行清屏、改标题等操作。
func studyPreview(text string) string {
	const limit = 80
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

func Text(text string) string {
	return strings.Map(func(r rune) rune {
		if unicode.IsControl(r) && r != '\n' && r != '\t' {
			return -1
		}
		return r
	}, text)
}
