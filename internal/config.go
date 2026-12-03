package mino

import (
	"encoding/json"
	"errors"
	"fmt"
	"net"
	"net/url"
	"os"
	"path/filepath"
	"strings"
)

const configLocation = "~/.mino/config.json"

type config struct {
	BaseURL string `json:"base_url"`
	APIKey  string `json:"api_key"`
	Model   string `json:"model"`
}

func loadConfig(prompt func(label, fallback string, secret bool) (string, error)) (config, error) {
	path, err := configPath()
	if err != nil {
		return config{}, err
	}
	if err := checkConfigFile(path); err != nil {
		return config{}, err
	}
	var cfg config
	data, err := os.ReadFile(path)
	if err == nil {
		studyLog("config: read %d bytes from %s", len(data), configLocation)
		if err := json.Unmarshal(data, &cfg); err != nil {
			studyLog("config: JSON in %s is invalid", configLocation)
			return config{}, fmt.Errorf("Invalid JSON in %s. Fix the file and restart.", configLocation)
		}
		if err := os.Chmod(path, 0600); err != nil {
			return config{}, fmt.Errorf("Failed to secure config file permissions: %w", err)
		}
	} else if !errors.Is(err, os.ErrNotExist) {
		studyLog("config: failed to read %s: %v", configLocation, err)
		return config{}, fmt.Errorf("Failed to read config: %w", err)
	} else {
		studyLog("config: %s is missing. Missing fields will be prompted.", configLocation)
	}
	cfg.normalize()
	studyLog("config: fields present base_url=%t model=%t api_key=%t", cfg.BaseURL != "", cfg.Model != "", cfg.APIKey != "")
	if cfg.BaseURL != "" {
		if err := validateBaseURL(cfg.BaseURL); err != nil {
			return config{}, err
		}
	}
	changed := false
	for _, field := range []struct {
		value           *string
		label, fallback string
		secret          bool
	}{
		{&cfg.BaseURL, "API URL", "https://api.openai.com/v1", false},
		{&cfg.Model, "Model", "", false},
		{&cfg.APIKey, "API Key", "", true},
	} {
		if *field.value != "" {
			studyLog("config: keep saved %s", field.label)
			continue
		}
		studyLog("config: %s is empty and must be entered", field.label)
		if prompt == nil {
			return config{}, fmt.Errorf("Missing %s. Start Mino in a terminal to complete setup.", field.label)
		}
		value, err := prompt(field.label, field.fallback, field.secret)
		if err != nil {
			return config{}, err
		}
		value = strings.TrimSpace(value)
		if value == "" {
			value = field.fallback
		}
		*field.value = value
		changed = true
	}
	if err := cfg.validate(); err != nil {
		studyLog("config: settings were rejected. The API key is not logged.")
		return config{}, err
	}
	if changed {
		studyLog("config: writing the completed settings to %s", configLocation)
		if err := saveConfig(cfg); err != nil {
			studyLog("config: save failed: %v", err)
			return config{}, err
		}
	} else {
		studyLog("config: nothing new to save")
	}
	studyLog("config: ready base_url=%s model=%s api_key_set=%t", studyEndpoint(cfg.BaseURL), cfg.Model, cfg.APIKey != "")
	return cfg, nil
}

func (c *config) normalize() {
	c.BaseURL = strings.TrimSpace(c.BaseURL)
	c.APIKey = strings.TrimSpace(c.APIKey)
	c.Model = strings.TrimSpace(c.Model)
}

func (c *config) validate() error {
	c.normalize()
	if c.APIKey == "" {
		return fmt.Errorf("api_key must not be empty in %s", configLocation)
	}
	if c.Model == "" {
		return fmt.Errorf("model must not be empty in %s", configLocation)
	}
	if err := validateBaseURL(c.BaseURL); err != nil {
		return err
	}
	c.BaseURL = strings.TrimRight(c.BaseURL, "/")
	return nil
}

func validateBaseURL(baseURL string) error {
	u, err := url.Parse(baseURL)
	if err != nil || u.Hostname() == "" || (u.Scheme != "https" && u.Scheme != "http") ||
		u.User != nil || u.RawQuery != "" || u.ForceQuery || u.Fragment != "" {
		return fmt.Errorf("base_url in %s must be an absolute HTTP(S) URL without credentials, query parameters, or fragments", configLocation)
	}
	// 仅允许本地调试使用明文 HTTP，远程地址必须通过 HTTPS 保护密钥。
	if u.Scheme == "http" && u.Hostname() != "localhost" && !net.ParseIP(u.Hostname()).IsLoopback() {
		return fmt.Errorf("base_url in %s must use HTTPS for remote servers; HTTP is only allowed for local servers", configLocation)
	}
	return nil
}

func configPath() (string, error) {
	directory, err := userDirectory()
	if err != nil {
		return "", err
	}
	return filepath.Join(directory, "config.json"), nil
}

// User files always live under the home directory, independent of the checkout.
func userDirectory() (string, error) {
	home, err := os.UserHomeDir()
	if err != nil {
		return "", fmt.Errorf("Failed to locate your home directory: %w", err)
	}
	if !filepath.IsAbs(home) {
		return "", fmt.Errorf("Your home directory must be an absolute path")
	}
	directory := filepath.Join(home, ".mino")
	if err := os.Mkdir(directory, 0700); err != nil && !errors.Is(err, os.ErrExist) {
		return "", fmt.Errorf("Failed to create ~/.mino: %w", err)
	}
	info, err := os.Lstat(directory)
	if err != nil {
		return "", fmt.Errorf("Failed to check ~/.mino: %w", err)
	}
	if !info.IsDir() {
		return "", fmt.Errorf("~/.mino must be a directory, not a file or symbolic link")
	}
	if err := os.Chmod(directory, 0700); err != nil {
		return "", fmt.Errorf("Failed to secure ~/.mino permissions: %w", err)
	}
	return directory, nil
}

func checkConfigFile(path string) error {
	info, err := os.Lstat(path)
	if errors.Is(err, os.ErrNotExist) {
		return nil
	}
	if err != nil {
		return fmt.Errorf("Failed to check config file: %w", err)
	}
	if !info.Mode().IsRegular() {
		return fmt.Errorf("%s must be a regular file, not a directory or symbolic link", configLocation)
	}
	return nil
}

func saveConfig(cfg config) error {
	path, err := configPath()
	if err != nil {
		return err
	}
	if err := checkConfigFile(path); err != nil {
		return err
	}
	// 临时文件默认是 0600；写完再重命名，避免中断后留下半份配置。
	file, err := os.CreateTemp(filepath.Dir(path), ".config-*.tmp")
	if err != nil {
		return fmt.Errorf("Failed to create config file: %w", err)
	}
	defer os.Remove(file.Name())
	defer file.Close()
	encoder := json.NewEncoder(file)
	encoder.SetIndent("", "  ")
	if err := encoder.Encode(cfg); err != nil {
		return fmt.Errorf("Failed to write config: %w", err)
	}
	if err := file.Close(); err != nil {
		return fmt.Errorf("Failed to close config file: %w", err)
	}
	if err := os.Rename(file.Name(), path); err != nil {
		return fmt.Errorf("Failed to save config: %w", err)
	}
	return nil
}
