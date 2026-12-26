// Package elevenlabs provides a zero-dependency Go client for the ElevenLabs
// text-to-speech and voices APIs, shared across Sophie and Counterpress.
//
// Security invariants (matching github.com/iansmith/deepinfra):
//   - HTTP redirects are never followed (so xi-api-key cannot leak across hosts).
//   - Sending an API key over plain http:// is refused unless the target host
//     is loopback (127.0.0.1, ::1, or localhost).
//   - Returned errors never include the API key, spoken text, or raw response
//     bodies.
package elevenlabs

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"math/rand/v2"
	"net"
	"net/http"
	"net/url"
	"strconv"
	"strings"
	"time"
	"unicode/utf8"
)

const (
	// APIKeyEnv is the canonical environment variable holding the ElevenLabs API key.
	APIKeyEnv = "ELEVEN_LABS_API_KEY"
	// VoiceIDEnv is the optional environment variable overriding the default voice ID.
	VoiceIDEnv = "ELEVEN_LABS_VOICE_ID"

	// DefaultBaseURL is ElevenLabs' production API origin.
	DefaultBaseURL = "https://api.elevenlabs.io"
	// DefaultModel is ElevenLabs' low-latency Flash v2.5 model.
	DefaultModel = "eleven_flash_v2_5"
	// DefaultVoiceID is George (British male narrator).
	DefaultVoiceID = "JBFqnCBsd6RMkjVDRZzb"

	// Output format constants accepted by ElevenLabs' output_format query param.
	FormatMP3_44100_64  = "mp3_44100_64"
	FormatMP3_44100_128 = "mp3_44100_128"
	FormatPCM24000      = "pcm_24000"
	FormatULaw8000      = "ulaw_8000"

	// Pricing constants (Scale/Pro ~$0.18 per 1,000 credits):
	// Flash v2.5 / Turbo v2.5 = 0.5 credits/char (~$0.00009/char).
	// Standard v2 / v3 models = 1.0 credit/char (~$0.00018/char).
	CostPerCharFlashV25 = 0.00009
	CostPerCharStandard = 0.00018

	defaultTimeout    = 30 * time.Second
	defaultMaxRetries = 2
	maxResponseBytes  = 4 << 20  // 4 MiB for JSON responses (e.g. ListVoices)
	maxAudioBytes     = 32 << 20 // 32 MiB safety cap for synthesized audio
	backoffInitial    = 300 * time.Millisecond
	backoffMax        = 4 * time.Second
	retryAfterMax     = 30 * time.Second
)

var (
	// ErrDisabled is returned when no API key is configured (unless
	// AllowUnauthenticated is true).
	ErrDisabled = errors.New("elevenlabs: api key not configured")
	// ErrConfig is returned when Client configuration or request parameters are
	// invalid before any network request is made.
	ErrConfig = errors.New("elevenlabs: invalid configuration")
	// ErrKeyOverHTTP is returned when an API key would be sent over plain
	// http:// to a non-loopback host.
	ErrKeyOverHTTP = errors.New("elevenlabs: refusing to send API key over plain HTTP to non-loopback host")
	// ErrFailed is wrapped on HTTP/transport/decoding failures.
	ErrFailed = errors.New("elevenlabs: request failed")
	// ErrTransport is wrapped (alongside ErrFailed) when no HTTP response was
	// received from ElevenLabs.
	ErrTransport = errors.New("transport error")
	// ErrReadResponse is wrapped (alongside ErrFailed) when a response body
	// could not be read cleanly.
	ErrReadResponse = errors.New("reading response")
	// ErrDecodeResponse is wrapped (alongside ErrFailed) when a JSON response
	// could not be decoded.
	ErrDecodeResponse = errors.New("decoding response")
	// ErrEmptyAudio is returned when synthesis succeeded with 0 bytes of audio.
	ErrEmptyAudio = errors.New("elevenlabs: response contained no audio")
	// ErrTooLarge is returned when a response exceeds the safety size cap.
	ErrTooLarge = errors.New("elevenlabs: response exceeds size cap")
)

// StatusError records a non-2xx HTTP status from ElevenLabs without carrying
// secrets or raw bodies.
type StatusError struct {
	StatusCode int
}

func (e *StatusError) Error() string {
	return fmt.Sprintf("HTTP %d", e.StatusCode)
}

// Config configures an ElevenLabs Client.
type Config struct {
	// APIKey is the ElevenLabs API key (typically from ELEVEN_LABS_API_KEY).
	APIKey string
	// AllowUnauthenticated permits constructing a Client with an empty APIKey
	// (e.g. against a local loopback server that requires no auth).
	AllowUnauthenticated bool

	// BaseURL overrides DefaultBaseURL.
	BaseURL string
	// DefaultVoiceID overrides DefaultVoiceID when SynthesizeRequest.VoiceID is empty.
	DefaultVoiceID string
	// DefaultModel overrides DefaultModel when SynthesizeRequest.ModelID is empty.
	DefaultModel string
	// DefaultOutputFormat overrides FormatMP3_44100_128 when
	// SynthesizeRequest.OutputFormat is empty.
	DefaultOutputFormat string

	// HTTPClient optionally replaces the default HTTP client. Its struct is
	// copied and CheckRedirect is forced to refuse redirects.
	HTTPClient *http.Client
	// Timeout bounds a single HTTP attempt when HTTPClient is nil. Defaults to 30s.
	Timeout time.Duration
	// MaxRetries controls extra attempts after transient failures (408, 429,
	// 5xx, transport errors). Nil defaults to 2; pointer to 0 disables retries.
	MaxRetries *int
	// Sleep optionally overrides backoff sleeping (for tests).
	Sleep func(context.Context, time.Duration) error
}

// VoiceSettings configures ElevenLabs voice delivery parameters.
type VoiceSettings struct {
	Stability       float64 `json:"stability"`
	SimilarityBoost float64 `json:"similarity_boost"`
	Style           float64 `json:"style,omitempty"`
	UseSpeakerBoost bool    `json:"use_speaker_boost,omitempty"`
	Speed           float64 `json:"speed,omitempty"`
}

// BBCVoiceSettings returns the tuned emphasis profile for crisp BBC-style
// broadcast narration on George / Flash v2.5.
func BBCVoiceSettings() VoiceSettings {
	return VoiceSettings{
		Stability:       0.25,
		SimilarityBoost: 0.80,
		Style:           0.65,
		UseSpeakerBoost: true,
	}
}

// SynthesizeRequest specifies a single text-to-speech synthesis request.
type SynthesizeRequest struct {
	Text                     string
	VoiceID                  string
	ModelID                  string
	OutputFormat             string
	VoiceSettings            *VoiceSettings
	OptimizeStreamingLatency *int
}

// SynthesizeResult holds synthesized audio bytes (for Synthesize) and timing
// and cost metering metadata.
type SynthesizeResult struct {
	Audio      []byte
	MimeType   string
	CharCount  int
	TTFBMs     int64
	LatencyMs  int64
	EstCostUSD float64
	VoiceID    string
	ModelID    string
}

// Voice describes an available ElevenLabs voice returned by ListVoices.
type Voice struct {
	VoiceID     string            `json:"voice_id"`
	Name        string            `json:"name"`
	Category    string            `json:"category,omitempty"`
	Description string            `json:"description,omitempty"`
	Labels      map[string]string `json:"labels,omitempty"`
	PreviewURL  string            `json:"preview_url,omitempty"`
}

// Client calls ElevenLabs' text-to-speech and voices endpoints. It is safe for
// concurrent use by multiple goroutines.
type Client struct {
	apiKey              string
	baseURL             string
	defaultVoiceID      string
	defaultModel        string
	defaultOutputFormat string
	http                *http.Client
	maxRetries          int
	sleep               func(context.Context, time.Duration) error
}

// New constructs a validated ElevenLabs Client.
func New(cfg Config) (*Client, error) {
	key := strings.TrimSpace(cfg.APIKey)
	if key == "" && !cfg.AllowUnauthenticated {
		return nil, ErrDisabled
	}

	baseURL := strings.TrimRight(strings.TrimSpace(cfg.BaseURL), "/")
	if baseURL == "" {
		baseURL = DefaultBaseURL
	}
	if err := validateEndpointURL(baseURL, key); err != nil {
		return nil, err
	}

	voiceID := strings.TrimSpace(cfg.DefaultVoiceID)
	if voiceID == "" {
		voiceID = DefaultVoiceID
	}
	model := strings.TrimSpace(cfg.DefaultModel)
	if model == "" {
		model = DefaultModel
	}
	outputFormat := strings.TrimSpace(cfg.DefaultOutputFormat)
	if outputFormat == "" {
		outputFormat = FormatMP3_44100_128
	}

	hc := cfg.HTTPClient
	if hc == nil {
		timeout := cfg.Timeout
		if timeout <= 0 {
			timeout = defaultTimeout
		}
		hc = &http.Client{
			Timeout:       timeout,
			CheckRedirect: refuseRedirects,
		}
	} else {
		cp := *hc
		cp.CheckRedirect = refuseRedirects
		hc = &cp
	}

	retries := defaultMaxRetries
	if cfg.MaxRetries != nil {
		retries = max(*cfg.MaxRetries, 0)
	}
	sleepFn := cfg.Sleep
	if sleepFn == nil {
		sleepFn = sleepContext
	}

	return &Client{
		apiKey:              key,
		baseURL:             baseURL,
		defaultVoiceID:      voiceID,
		defaultModel:        model,
		defaultOutputFormat: outputFormat,
		http:                hc,
		maxRetries:          retries,
		sleep:               sleepFn,
	}, nil
}

// DefaultVoiceID returns the configured default voice ID.
func (c *Client) DefaultVoiceID() string {
	if c == nil {
		return ""
	}
	return c.defaultVoiceID
}

// DefaultModel returns the configured default model ID.
func (c *Client) DefaultModel() string {
	if c == nil {
		return ""
	}
	return c.defaultModel
}

// Synthesize calls POST /v1/text-to-speech/{voiceID}?output_format={format}
// and returns the buffered audio bytes along with latency and cost metadata.
func (c *Client) Synthesize(ctx context.Context, req SynthesizeRequest) (SynthesizeResult, error) {
	if c == nil {
		return SynthesizeResult{}, ErrDisabled
	}
	var buf bytes.Buffer
	res, err := c.doSynthesize(ctx, req, false, &buf)
	if err != nil {
		return SynthesizeResult{}, err
	}
	res.Audio = buf.Bytes()
	return res, nil
}

// SynthesizeStream calls POST /v1/text-to-speech/{voiceID}/stream?output_format={format}
// and streams audio chunks directly into w, recording TTFBMs on the first read chunk.
func (c *Client) SynthesizeStream(ctx context.Context, req SynthesizeRequest, w io.Writer) (SynthesizeResult, error) {
	if c == nil {
		return SynthesizeResult{}, ErrDisabled
	}
	if w == nil {
		return SynthesizeResult{}, fmt.Errorf("%w: output writer is required", ErrConfig)
	}
	return c.doSynthesize(ctx, req, true, w)
}

func (c *Client) doSynthesize(ctx context.Context, req SynthesizeRequest, stream bool, dst io.Writer) (SynthesizeResult, error) {
	if ctx == nil {
		ctx = context.Background()
	}

	text := strings.TrimSpace(req.Text)
	if text == "" {
		return SynthesizeResult{}, fmt.Errorf("%w: text is required", ErrConfig)
	}
	voiceID := strings.TrimSpace(req.VoiceID)
	if voiceID == "" {
		voiceID = c.defaultVoiceID
	}
	modelID := strings.TrimSpace(req.ModelID)
	if modelID == "" {
		modelID = c.defaultModel
	}
	outputFormat := strings.TrimSpace(req.OutputFormat)
	if outputFormat == "" {
		outputFormat = c.defaultOutputFormat
	}

	payload := struct {
		Text          string         `json:"text"`
		ModelID       string         `json:"model_id"`
		VoiceSettings *VoiceSettings `json:"voice_settings,omitempty"`
	}{
		Text:          text,
		ModelID:       modelID,
		VoiceSettings: req.VoiceSettings,
	}
	bodyBytes, err := json.Marshal(payload)
	if err != nil {
		return SynthesizeResult{}, fmt.Errorf("%w: encoding request", ErrConfig)
	}

	q := url.Values{}
	q.Set("output_format", outputFormat)
	if req.OptimizeStreamingLatency != nil {
		q.Set("optimize_streaming_latency", strconv.Itoa(*req.OptimizeStreamingLatency))
	}
	suffix := ""
	if stream {
		suffix = "/stream"
	}
	endpoint := c.baseURL + "/v1/text-to-speech/" + url.PathEscape(voiceID) + suffix + "?" + q.Encode()

	start := time.Now()
	resp, err := c.doWithRetry(ctx, func() (*http.Request, error) {
		httpReq, err := http.NewRequestWithContext(ctx, http.MethodPost, endpoint, bytes.NewReader(bodyBytes))
		if err != nil {
			return nil, err
		}
		httpReq.Header.Set("Content-Type", "application/json")
		httpReq.Header.Set("Accept", MimeTypeForFormat(outputFormat))
		return httpReq, nil
	})
	if err != nil {
		return SynthesizeResult{}, err
	}
	defer resp.Body.Close()

	var (
		ttfbMs    int64
		gotFirst  bool
		totalRead int64
		buf       = make([]byte, 32*1024)
	)
	for {
		n, readErr := resp.Body.Read(buf)
		if n > 0 {
			if !gotFirst {
				gotFirst = true
				ttfbMs = time.Since(start).Milliseconds()
			}
			totalRead += int64(n)
			if totalRead > maxAudioBytes {
				return SynthesizeResult{}, ErrTooLarge
			}
			if _, writeErr := dst.Write(buf[:n]); writeErr != nil {
				return SynthesizeResult{}, writeErr
			}
		}
		if readErr != nil {
			if errors.Is(readErr, io.EOF) {
				break
			}
			if ctx.Err() != nil {
				return SynthesizeResult{}, ctx.Err()
			}
			return SynthesizeResult{}, fmt.Errorf("%w: %w", ErrFailed, ErrReadResponse)
		}
	}

	if totalRead == 0 {
		return SynthesizeResult{}, ErrEmptyAudio
	}

	mimeType := strings.TrimSpace(resp.Header.Get("Content-Type"))
	if mimeType == "" {
		mimeType = MimeTypeForFormat(outputFormat)
	}
	charCount := utf8.RuneCountInString(text)

	return SynthesizeResult{
		MimeType:   mimeType,
		CharCount:  charCount,
		TTFBMs:     ttfbMs,
		LatencyMs:  time.Since(start).Milliseconds(),
		EstCostUSD: EstimateCostUSD(modelID, charCount),
		VoiceID:    voiceID,
		ModelID:    modelID,
	}, nil
}

// ListVoices calls GET /v1/voices and returns all voices accessible to the API key.
func (c *Client) ListVoices(ctx context.Context) ([]Voice, error) {
	if c == nil {
		return nil, ErrDisabled
	}
	if ctx == nil {
		ctx = context.Background()
	}

	endpoint := c.baseURL + "/v1/voices"
	resp, err := c.doWithRetry(ctx, func() (*http.Request, error) {
		httpReq, err := http.NewRequestWithContext(ctx, http.MethodGet, endpoint, nil)
		if err != nil {
			return nil, err
		}
		httpReq.Header.Set("Accept", "application/json")
		return httpReq, nil
	})
	if err != nil {
		return nil, err
	}
	defer resp.Body.Close()

	raw, err := io.ReadAll(io.LimitReader(resp.Body, maxResponseBytes+1))
	if err != nil {
		if ctx.Err() != nil {
			return nil, ctx.Err()
		}
		return nil, fmt.Errorf("%w: %w", ErrFailed, ErrReadResponse)
	}
	if int64(len(raw)) > maxResponseBytes {
		return nil, ErrTooLarge
	}

	var parsed struct {
		Voices []Voice `json:"voices"`
	}
	if err := json.Unmarshal(raw, &parsed); err != nil {
		return nil, fmt.Errorf("%w: %w", ErrFailed, ErrDecodeResponse)
	}
	return parsed.Voices, nil
}

// EstimateCostUSD estimates the USD cost for synthesizing charCount characters
// with the given ElevenLabs modelID.
//
// Flash/Turbo v2.5 models bill at 0.5 credits/char (~$0.00009/char at Scale/Pro
// $0.18/1K credits); standard v2/v3 models bill at 1 credit/char (~$0.00018/char).
func EstimateCostUSD(modelID string, charCount int) float64 {
	if charCount <= 0 {
		return 0
	}
	m := strings.ToLower(strings.TrimSpace(modelID))
	rate := CostPerCharStandard
	if strings.Contains(m, "flash") || strings.Contains(m, "turbo") {
		rate = CostPerCharFlashV25
	}
	return float64(charCount) * rate
}

// MimeTypeForFormat returns the HTTP MIME type corresponding to an ElevenLabs
// output_format identifier.
func MimeTypeForFormat(format string) string {
	f := strings.ToLower(strings.TrimSpace(format))
	switch {
	case strings.HasPrefix(f, "mp3_"):
		return "audio/mpeg"
	case f == FormatPCM24000:
		return "audio/pcm;rate=24000"
	case strings.HasPrefix(f, "pcm_"):
		return "audio/pcm"
	case strings.HasPrefix(f, "ulaw_"):
		return "audio/basic"
	default:
		return "application/octet-stream"
	}
}

func (c *Client) doWithRetry(ctx context.Context, buildReq func() (*http.Request, error)) (*http.Response, error) {
	var lastErr error
	attempts := c.maxRetries + 1
	for attempt := 0; attempt < attempts; attempt++ {
		if ctx.Err() != nil {
			return nil, ctx.Err()
		}
		req, err := buildReq()
		if err != nil {
			return nil, fmt.Errorf("%w: building request", ErrFailed)
		}
		if c.apiKey != "" {
			req.Header.Set("xi-api-key", c.apiKey)
		}

		resp, err := c.http.Do(req)
		retry := false
		var retryAfter time.Duration
		if err != nil {
			if ctx.Err() != nil {
				return nil, ctx.Err()
			}
			lastErr = fmt.Errorf("%w: %w", ErrFailed, ErrTransport)
			retry = true
		} else if resp.StatusCode >= 200 && resp.StatusCode < 300 {
			return resp, nil
		} else {
			lastErr = fmt.Errorf("%w: %w", ErrFailed, &StatusError{StatusCode: resp.StatusCode})
			retry = isRetryableStatus(resp.StatusCode)
			retryAfter = parseRetryAfter(resp.Header)
			_ = resp.Body.Close()
		}

		if !retry || attempt+1 >= attempts {
			return nil, lastErr
		}
		wait := retryAfter
		if wait == 0 {
			wait = min(backoffInitial<<attempt, backoffMax)
			wait -= time.Duration(rand.Float64() * 0.25 * float64(wait))
		}
		if err := c.sleep(ctx, wait); err != nil {
			return nil, err
		}
	}
	return nil, lastErr
}

func isRetryableStatus(code int) bool {
	switch code {
	case http.StatusRequestTimeout, http.StatusTooManyRequests:
		return true
	default:
		return code >= 500
	}
}

func parseRetryAfter(h http.Header) time.Duration {
	if s, err := strconv.ParseFloat(h.Get("Retry-After"), 64); err == nil {
		d := time.Duration(s * float64(time.Second))
		if d > 0 && d <= retryAfterMax {
			return d
		}
	}
	return 0
}

func sleepContext(ctx context.Context, d time.Duration) error {
	if d <= 0 {
		return ctx.Err()
	}
	t := time.NewTimer(d)
	defer t.Stop()
	select {
	case <-ctx.Done():
		return ctx.Err()
	case <-t.C:
		return nil
	}
}

func refuseRedirects(*http.Request, []*http.Request) error {
	return http.ErrUseLastResponse
}

func validateEndpointURL(rawURL, apiKey string) error {
	u, err := url.Parse(rawURL)
	if err != nil || (u.Scheme != "https" && u.Scheme != "http") || u.Host == "" {
		return fmt.Errorf("%w: URL must be http(s) with a host", ErrConfig)
	}
	if u.Scheme == "http" && apiKey != "" && !isLoopbackURL(u) {
		return ErrKeyOverHTTP
	}
	return nil
}

func isLoopbackURL(u *url.URL) bool {
	if u == nil || u.User != nil {
		return false
	}
	host := u.Hostname()
	if strings.EqualFold(host, "localhost") {
		return true
	}
	ip := net.ParseIP(host)
	return ip != nil && ip.IsLoopback()
}

// IntPtr is a convenience helper for setting Config.MaxRetries or
// SynthesizeRequest.OptimizeStreamingLatency.
func IntPtr(v int) *int { return &v }
