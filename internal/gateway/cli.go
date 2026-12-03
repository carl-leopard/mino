// Package gateway adapts terminal input and output to the Agent contract.
package gateway

import (
	"bufio"
	"context"
	"errors"
	"fmt"
	"io"
	"os"
	"os/exec"
	"strconv"
	"strings"
	"time"
	"unicode"

	assets "github.com/qshine/mino"
	"github.com/qshine/mino/internal/agent"
)

var errTerminalOutput = errors.New("Failed to write terminal output")

type CLI struct {
	input               io.Reader
	reader              *bufio.Reader
	output, errorOutput io.Writer
	lines               <-chan inputLine
	interactive         bool
}

func NewCLI(input io.Reader, output, errorOutput io.Writer) *CLI {
	c := &CLI{input: input, reader: bufio.NewReader(input), output: output, errorOutput: errorOutput}
	if file, ok := input.(*os.File); ok {
		_, err := stty(file, "-g")
		c.interactive = err == nil
	}
	return c
}

// Command handles non-chat commands before the application opens configuration or history.
func (c *CLI) Command(ctx context.Context, version string, args []string) (bool, error) {
	if len(args) == 0 {
		return false, nil
	}
	if args[0] == "update" && len(args) <= 2 {
		updateCtx, cancel := context.WithTimeout(ctx, 5*time.Minute)
		defer cancel()
		command := exec.CommandContext(updateCtx, "/bin/bash", append([]string{"-s", "--"}, args[1:]...)...)
		command.Stdin = strings.NewReader(assets.InstallerScript)
		command.Stdout, command.Stderr = c.output, c.errorOutput
		if err := command.Run(); err != nil {
			return true, fmt.Errorf("Update failed: %w", err)
		}
		return true, nil
	}
	if len(args) == 1 {
		switch args[0] {
		case "version", "--version", "-v":
			_, err := fmt.Fprintln(c.output, "mino "+version)
			return true, err
		case "help", "--help", "-h":
			_, err := fmt.Fprintln(c.output, "Usage: mino [version | update [VERSION] | help]\n\nRun without arguments to start a terminal chat.\nSettings: ~/.mino/config.json\nHistory: ~/.mino/sessions/")
			return true, err
		}
	}
	return true, errors.New("Unknown command or unexpected arguments. Run mino help for usage.")
}

// Run shares one input stream between chat and confirmations. Agent sees neither
// the terminal nor the stream, so another gateway can implement Interaction itself.
func (c *CLI) Run(ctx context.Context, handler agent.Handler) error {
	ctx, cancel := context.WithCancel(ctx)
	defer cancel()
	c.lines = scanLines(ctx, c.reader)
	return c.runLines(ctx, handler)
}

func (c *CLI) runLines(ctx context.Context, handler agent.Handler) error {
	studyLog("terminal: chat loop started. The gateway reads lines, displays events, and asks for approval. It does not open the session or run Bash.")
	if err := handler.Start(ctx, c); err != nil {
		if errors.Is(err, io.EOF) || errors.Is(err, context.Canceled) {
			studyLog("terminal: Start was cancelled")
			return nil
		}
		studyLog("terminal: Start failed: %v", err)
		return err
	}
	fmt.Fprintln(c.output, "Mino - Chapter 03: Tools and the Agent Loop")
	fmt.Fprintln(c.output, "History is restored on startup. Bash commands require approval. Use /exit, Ctrl+D, or Ctrl+C to quit.")
	for {
		fmt.Fprint(c.output, "\nYou> ")
		select {
		case <-ctx.Done():
			studyLog("terminal: cancelled while waiting for input")
			fmt.Fprintln(c.output)
			return nil
		case line, ok := <-c.lines:
			if !ok {
				studyLog("terminal: input closed")
				fmt.Fprintln(c.output)
				return nil
			}
			if line.err != nil {
				return fmt.Errorf("Failed to read input (each line must be smaller than 1 MiB): %w", line.err)
			}
			message := strings.TrimSpace(line.text)
			if message == "/exit" {
				studyLog("terminal: /exit")
				fmt.Fprintln(c.output, "Goodbye.")
				return nil
			}
			if message == "" {
				studyLog("terminal: blank line ignored; no request")
				continue
			}
			if ctx.Err() != nil {
				studyLog("terminal: cancelled before Handle")
				return nil
			}
			studyLog("terminal: question %q. Call Handle and wait for the whole turn, including approvals.", studyPreview(message))
			err := handler.Handle(ctx, message, c)
			fmt.Fprintln(c.output)
			var storage *agent.StorageError
			if errors.As(err, &storage) || errors.Is(err, errTerminalOutput) {
				studyLog("terminal: stop the chat: %v", err)
				return err
			}
			if errors.Is(err, io.EOF) || ctx.Err() != nil {
				studyLog("terminal: cancelled during the turn")
				return nil
			}
			if err != nil {
				studyLog("terminal: this turn failed and the prompt returns: %v", err)
				fmt.Fprintln(c.errorOutput, "Error: "+Text(err.Error()))
				continue
			}
			studyLog("terminal: turn finished. Prompt for the next question.")
		}
	}
}

func (c *CLI) Emit(event agent.Event) error {
	var err error
	switch event.Kind {
	case "response_started":
		studyLog("Emit: response_started. Print Assistant>. This event is not a history record.")
		_, err = fmt.Fprint(c.output, "\nAssistant> ")
	case "text":
		_, err = fmt.Fprint(c.output, Text(event.Text))
	case "notice":
		studyLog("Emit: notice %q", studyPreview(event.Text))
		_, err = fmt.Fprint(c.errorOutput, Text(event.Text))
	case "tool_result":
		result := event.Result
		exit := "none"
		if result.ExitCode != nil {
			exit = fmt.Sprintf("%d", *result.ExitCode)
		}
		studyLog("Emit: tool_result status=%s exit=%s truncated=%t output_bytes=%d. The screen shows it; the saved result is what the next request can include.", result.Status, exit, result.Truncated, len(result.Output))
		code, truncated := "", ""
		if result.ExitCode != nil {
			code = fmt.Sprintf("; exit code %d", *result.ExitCode)
		}
		if result.Truncated {
			truncated = "; output truncated"
		}
		_, err = fmt.Fprintf(c.output, "\n[Tool result: %s%s%s]\n%s\n", Text(result.Status), code, truncated, Text(result.Output))
	default:
		studyLog("Emit: unknown event kind %q", event.Kind)
		return errors.New("Unknown Agent event")
	}
	if err != nil {
		studyLog("Emit: writing the event failed. Stop the chat.")
		return errTerminalOutput
	}
	return nil
}

func (c *CLI) Confirm(ctx context.Context, request agent.Confirmation) (bool, error) {
	fields := make([]string, len(request.Fields))
	for i, field := range request.Fields {
		fields[i] = field.Label + "=" + studyPreview(field.Value)
	}
	studyLog("Confirm: tool=%s fields=%s. The gateway only displays these fields. It does not execute Bash.", request.ToolName, strings.Join(fields, " | "))
	if _, err := fmt.Fprintf(c.output, "\n[Tool: %s]\n", Text(request.ToolName)); err != nil {
		return false, errTerminalOutput
	}
	for _, field := range request.Fields {
		if _, err := fmt.Fprintf(c.output, "%s: %s\n", Text(field.Label), strconv.QuoteToASCII(field.Value)); err != nil {
			return false, errTerminalOutput
		}
	}
	if _, err := fmt.Fprintln(c.output, Text(request.Warning)); err != nil {
		return false, errTerminalOutput
	}
	if !c.interactive {
		studyLog("Confirm: denied. Approval requires an interactive terminal, so piped input cannot approve.")
		if _, err := fmt.Fprintln(c.output, "Denied: command approval requires an interactive terminal."); err != nil {
			return false, errTerminalOutput
		}
		return false, nil
	}
	studyLog("Confirm: waiting for y or yes. Any other answer denies this call only.")
	return c.confirm(ctx, "Approve this operation? [y/N] ")
}

func (c *CLI) confirm(ctx context.Context, prompt string) (bool, error) {
	if !c.interactive {
		return false, nil
	}
	if _, err := fmt.Fprint(c.output, prompt); err != nil {
		return false, errTerminalOutput
	}
	select {
	case <-ctx.Done():
		return false, ctx.Err()
	case line, ok := <-c.lines:
		if !ok {
			return false, io.EOF
		}
		if line.err != nil {
			return false, fmt.Errorf("Failed to read approval: %w", line.err)
		}
		answer := strings.ToLower(strings.TrimSpace(line.text))
		if answer == "/exit" {
			studyLog("Confirm: /exit during approval. This line does not become the next question.")
			return false, io.EOF
		}
		approved := answer == "y" || answer == "yes"
		studyLog("Confirm: answer=%q approved=%t", studyPreview(answer), approved)
		return approved, nil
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
func Text(text string) string {
	return strings.Map(func(r rune) rune {
		if unicode.Is(unicode.Cf, r) || (unicode.IsControl(r) && r != '\n' && r != '\t') {
			return -1
		}
		return r
	}, text)
}
