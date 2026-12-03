package mino

import (
	"bufio"
	"context"
	"errors"
	"fmt"
	"github.com/qshine/mino/internal/agent"
	"github.com/qshine/mino/internal/gateway"
	"io"
	"log"
	"os"
	"os/signal"
	"path/filepath"
	"runtime"
	"strings"
)

// Main runs the terminal application and returns its process exit code.
func Main(version string) int {
	studyLog("startup: process version=%s args=%q", version, os.Args[1:])
	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt)
	err := runCLI(ctx, version, os.Args[1:], os.Stdin, os.Stdout, os.Stderr)
	stop()
	if err != nil {
		studyLog("startup: exit 1: %v", err)
		fmt.Fprintln(os.Stderr, "Error: "+gateway.Text(err.Error()))
		return 1
	}
	studyLog("startup: exit 0")
	return 0
}

func run(ctx context.Context, input io.Reader, output, errorOutput io.Writer) (err error) {
	// 配置与聊天共用缓冲区，避免首次配置吞掉已经读入的第一条问题。
	reader := bufio.NewReader(input)
	setup := false
	studyLog("startup: loading ~/.mino/config.json")
	cfg, err := loadConfig(func(label, fallback string, secret bool) (string, error) {
		file, ok := input.(*os.File)
		if !ok {
			return "", fmt.Errorf("Config is incomplete. Start Mino in a terminal to finish setup.")
		}
		if !setup {
			studyLog("startup: config is incomplete; prompting for the missing fields")
			fmt.Fprintln(output, "Complete the missing settings. Press Enter to accept a value in brackets, or Ctrl+C to cancel. Settings will be saved to "+configLocation+".")
			setup = true
		}
		studyLog("startup: prompting for %s", label)
		var validate func(string) error
		if label == "API URL" {
			validate = validateBaseURL
		}
		return gateway.PromptConfigValue(ctx, file, reader, output, label, fallback, secret, validate)
	})
	if errors.Is(err, context.Canceled) || errors.Is(err, io.EOF) {
		studyLog("startup: setup cancelled; existing settings stay unchanged")
		fmt.Fprintln(output, "\nSetup cancelled.")
		return nil
	}
	if err != nil {
		studyLog("startup: config failed: %v", err)
		return err
	}
	studyLog("startup: config ready base_url=%s model=%s api_key_set=%t prompted=%t", cfg.BaseURL, cfg.Model, cfg.APIKey != "", setup)
	if setup {
		fmt.Fprintln(output, "Settings saved. Next time, chat will start immediately.")
	}
	studyLog("startup: loading ~/.mino/SOUL.md into instructions")
	instructions, err := loadInstructions()
	if err != nil {
		studyLog("startup: instructions failed: %v", err)
		return err
	}
	studyLog("startup: instructions loaded bytes=%d preview=%q", len(instructions), studyPreview(instructions))
	directory, err := userDirectory()
	if err != nil {
		return err
	}
	studyLog("startup: opening the single session under %s", directory)
	history, err := agent.OpenSession(directory)
	if err != nil {
		studyLog("startup: session open failed: %v", err)
		return err
	}
	defer func() { err = errors.Join(err, history.Close()) }()
	if history.Notice() != "" {
		studyLog("startup: session notice: %s", strings.TrimSpace(history.Notice()))
		if _, err := fmt.Fprint(errorOutput, gateway.Text(history.Notice())); err != nil {
			return err
		}
	}
	studyLog("startup: terminal loop uses Handle. instructions stay out of the JSONL; state.input supplies completed turns.")
	chat := agent.New(agent.Options{BaseURL: cfg.BaseURL, APIKey: cfg.APIKey, Model: cfg.Model}, instructions, history)
	err = gateway.Run(ctx, reader, output, errorOutput, chat.Handle)
	studyLog("startup: terminal loop returned: %v", err)
	return err
}

func runCLI(ctx context.Context, version string, args []string, input io.Reader, output, errorOutput io.Writer) error {
	if handled, err := gateway.Command(ctx, version, args, output, errorOutput); handled {
		studyLog("startup: command %q handled error=%v", args, err)
		return err
	}
	studyLog("startup: no subcommand; continue to config, SOUL, session, and chat")
	return run(ctx, input, output, errorOutput)
}

func studyPreview(text string) string {
	const limit = 80
	runes := []rune(strings.TrimSpace(text))
	if len(runes) <= limit {
		return string(runes)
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
