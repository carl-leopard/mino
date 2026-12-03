package mino

import (
	"context"
	"errors"
	"fmt"
	"io"
	"os"
	"os/signal"

	"github.com/qshine/mino/internal/agent"
	"github.com/qshine/mino/internal/gateway"
	"github.com/qshine/mino/internal/tools"
)

// Main is the composition root: configuration, Session, tools, Agent, then CLI.
func Main(version string) int {
	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt)
	err := runCLI(ctx, version, os.Args[1:], os.Stdin, os.Stdout, os.Stderr)
	stop()
	if err != nil {
		fmt.Fprintln(os.Stderr, "Error: "+gateway.Text(err.Error()))
		return 1
	}
	return 0
}

func runCLI(ctx context.Context, version string, args []string, input io.Reader, output, errorOutput io.Writer) error {
	cli := gateway.NewCLI(input, output, errorOutput)
	if handled, err := cli.Command(ctx, version, args); handled {
		studyLog("startup: command %q handled error=%v", args, err)
		return err
	}
	studyLog("startup: study logs trace Chapter 03 on stderr. They are not written to the session.")
	return runChat(ctx, cli, output)
}

func run(ctx context.Context, input io.Reader, output, errorOutput io.Writer) error {
	return runChat(ctx, gateway.NewCLI(input, output, errorOutput), output)
}

func runChat(ctx context.Context, cli *gateway.CLI, output io.Writer) (err error) {
	setup := false
	cfg, err := loadConfig(func(label, fallback string, secret bool) (string, error) {
		if !setup {
			fmt.Fprintln(output, "Complete the missing settings. Press Enter to accept a value in brackets, or Ctrl+C to cancel. Settings will be saved to "+configLocation+".")
			setup = true
		}
		var validate func(string) error
		if label == "API URL" {
			validate = validateBaseURL
		}
		return cli.PromptConfig(ctx, label, fallback, secret, validate)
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
	studyLog("startup: config ready base_url=%s model=%s api_key_set=%t prompted=%t", studyEndpoint(cfg.BaseURL), cfg.Model, cfg.APIKey != "", setup)
	if setup {
		fmt.Fprintln(output, "Settings saved. Next time, chat will start immediately.")
	}
	studyLog("startup: loading ~/.mino/SOUL.md into instructions. Project AGENTS.md and SOUL.md are not read.")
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
	cwd, err := os.Getwd()
	if err != nil {
		studyLog("startup: cannot determine the Bash working directory")
		return errors.New("Cannot determine the Bash working directory")
	}
	home, err := os.UserHomeDir()
	if err != nil {
		return errors.New("Cannot determine the user home directory")
	}
	studyLog("startup: Bash captures this directory once. Approval and execution share it. cwd=%s", cwd)
	bash, err := tools.NewBash(cwd, home)
	if err != nil {
		studyLog("startup: Bash was not created: %v", err)
		return err
	}
	available := []tools.Tool{bash}
	studyLog("startup: opening the single session under the home directory. Replay does not run tools or call the model.")
	session, err := agent.OpenSession(directory, available)
	if err != nil {
		studyLog("startup: session open failed: %v", err)
		return err
	}
	defer func() { err = errors.Join(err, session.Close()) }()
	runner, err := agent.New(agent.Options{BaseURL: cfg.BaseURL, APIKey: cfg.APIKey, Model: cfg.Model, Instructions: instructions}, session, available)
	if err != nil {
		studyLog("startup: agent was not created: %v", err)
		return err
	}
	studyLog("startup: terminal loop uses Handle. The gateway displays events and asks for approval. It does not open the JSONL or execute Bash.")
	err = cli.Run(ctx, runner)
	studyLog("startup: terminal loop returned: %v", err)
	return err
}
