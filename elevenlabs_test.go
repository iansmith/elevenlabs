package elevenlabs_test

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"io"
	"math"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"github.com/iansmith/elevenlabs"
)

func TestNewValidationAndSecurity(t *testing.T) {
	if _, err := elevenlabs.New(elevenlabs.Config{}); !errors.Is(err, elevenlabs.ErrDisabled) {
		t.Fatalf("empty key err = %v, want ErrDisabled", err)
	}
	if _, err := elevenlabs.New(elevenlabs.Config{
		APIKey:  "sk_eleven_secret",
		BaseURL: "http://api.elevenlabs.io",
	}); !errors.Is(err, elevenlabs.ErrKeyOverHTTP) {
		t.Fatalf("non-loopback http err = %v, want ErrKeyOverHTTP", err)
	}
	if _, err := elevenlabs.New(elevenlabs.Config{
		APIKey:  "sk_eleven_secret",
		BaseURL: "ftp://api.elevenlabs.io",
	}); !errors.Is(err, elevenlabs.ErrConfig) {
		t.Fatalf("bad scheme err = %v, want ErrConfig", err)
	}
	if _, err := elevenlabs.New(elevenlabs.Config{
		APIKey:  "sk_eleven_secret",
		BaseURL: "http://127.0.0.1:18081",
	}); err != nil {
		t.Fatalf("loopback http should succeed, got %v", err)
	}
}

func TestSynthesizeAndVoiceSettingsPayload(t *testing.T) {
	var (
		seenPath    string
		seenQuery   string
		seenAPIKey  string
		seenPayload map[string]any
	)

	audioBytes := []byte("ID3_FAKE_MP3_AUDIO_PAYLOAD_1234567890")
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		seenPath = r.URL.Path
		seenQuery = r.URL.RawQuery
		seenAPIKey = r.Header.Get("xi-api-key")
		body, _ := io.ReadAll(r.Body)
		_ = json.Unmarshal(body, &seenPayload)

		time.Sleep(15 * time.Millisecond)
		w.Header().Set("Content-Type", "audio/mpeg")
		w.WriteHeader(http.StatusOK)
		_, _ = w.Write(audioBytes)
	}))
	defer srv.Close()

	c, err := elevenlabs.New(elevenlabs.Config{
		APIKey:     "sk_test_eleven_key",
		BaseURL:    srv.URL,
		MaxRetries: elevenlabs.IntPtr(0),
	})
	if err != nil {
		t.Fatalf("New: %v", err)
	}

	vs := elevenlabs.BBCVoiceSettings()
	vs.Speed = 1.05
	text := "Lovely ball across the six-yard box, and it is tucked away!"
	res, err := c.Synthesize(context.Background(), elevenlabs.SynthesizeRequest{
		Text:                     text,
		OutputFormat:             elevenlabs.FormatMP3_44100_64,
		VoiceSettings:            &vs,
		OptimizeStreamingLatency: elevenlabs.IntPtr(2),
	})
	if err != nil {
		t.Fatalf("Synthesize: %v", err)
	}

	if seenPath != "/v1/text-to-speech/"+elevenlabs.DefaultVoiceID {
		t.Fatalf("path = %q", seenPath)
	}
	if !strings.Contains(seenQuery, "output_format=mp3_44100_64") || !strings.Contains(seenQuery, "optimize_streaming_latency=2") {
		t.Fatalf("unexpected query %q", seenQuery)
	}
	if seenAPIKey != "sk_test_eleven_key" {
		t.Fatalf("xi-api-key = %q", seenAPIKey)
	}

	if seenPayload["text"] != text {
		t.Fatalf("payload text = %v", seenPayload["text"])
	}
	if seenPayload["model_id"] != elevenlabs.DefaultModel {
		t.Fatalf("payload model_id = %v", seenPayload["model_id"])
	}
	gotVS, ok := seenPayload["voice_settings"].(map[string]any)
	if !ok {
		t.Fatalf("voice_settings missing or wrong type: %#v", seenPayload["voice_settings"])
	}
	if gotVS["stability"] != 0.25 || gotVS["similarity_boost"] != 0.80 || gotVS["style"] != 0.65 || gotVS["use_speaker_boost"] != true || gotVS["speed"] != 1.05 {
		t.Fatalf("unexpected voice_settings payload: %#v", gotVS)
	}

	if !bytes.Equal(res.Audio, audioBytes) {
		t.Fatalf("audio mismatch")
	}
	if res.MimeType != "audio/mpeg" {
		t.Fatalf("MimeType = %q, want audio/mpeg", res.MimeType)
	}
	if res.CharCount != len(text) {
		t.Fatalf("CharCount = %d, want %d", res.CharCount, len(text))
	}
	if res.VoiceID != elevenlabs.DefaultVoiceID || res.ModelID != elevenlabs.DefaultModel {
		t.Fatalf("voice=%q model=%q", res.VoiceID, res.ModelID)
	}
	if res.TTFBMs < 10 || res.LatencyMs < res.TTFBMs {
		t.Fatalf("TTFBMs=%d LatencyMs=%d", res.TTFBMs, res.LatencyMs)
	}
	wantCost := float64(len(text)) * elevenlabs.CostPerCharFlashV25
	if math.Abs(res.EstCostUSD-wantCost) > 1e-12 {
		t.Fatalf("EstCostUSD = %.10f, want %.10f", res.EstCostUSD, wantCost)
	}
}

func TestSynthesizeStream(t *testing.T) {
	var seenPath string
	var seenQuery string
	chunk1 := []byte("STREAM_CHUNK_ONE_")
	chunk2 := []byte("STREAM_CHUNK_TWO")

	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		seenPath = r.URL.Path
		seenQuery = r.URL.RawQuery
		w.Header().Set("Content-Type", "audio/basic")
		flusher, _ := w.(http.Flusher)

		time.Sleep(15 * time.Millisecond)
		_, _ = w.Write(chunk1)
		if flusher != nil {
			flusher.Flush()
		}
		time.Sleep(20 * time.Millisecond)
		_, _ = w.Write(chunk2)
		if flusher != nil {
			flusher.Flush()
		}
	}))
	defer srv.Close()

	c, err := elevenlabs.New(elevenlabs.Config{
		APIKey:     "sk_stream_key",
		BaseURL:    srv.URL,
		MaxRetries: elevenlabs.IntPtr(0),
	})
	if err != nil {
		t.Fatalf("New: %v", err)
	}

	var out bytes.Buffer
	res, err := c.SynthesizeStream(context.Background(), elevenlabs.SynthesizeRequest{
		Text:         "Corner swung in from the right.",
		VoiceID:      "customVoice123",
		ModelID:      "eleven_multilingual_v2",
		OutputFormat: elevenlabs.FormatULaw8000,
	}, &out)
	if err != nil {
		t.Fatalf("SynthesizeStream: %v", err)
	}

	if seenPath != "/v1/text-to-speech/customVoice123/stream" {
		t.Fatalf("path = %q", seenPath)
	}
	if seenQuery != "output_format=ulaw_8000" {
		t.Fatalf("query = %q", seenQuery)
	}
	if out.String() != "STREAM_CHUNK_ONE_STREAM_CHUNK_TWO" {
		t.Fatalf("streamed bytes = %q", out.String())
	}
	if res.Audio != nil {
		t.Fatalf("expected res.Audio nil for SynthesizeStream")
	}
	if res.MimeType != "audio/basic" {
		t.Fatalf("MimeType = %q", res.MimeType)
	}
	if res.TTFBMs < 10 {
		t.Fatalf("TTFBMs = %d, expected >= 10ms", res.TTFBMs)
	}
	if res.LatencyMs < res.TTFBMs+10 {
		t.Fatalf("expected LatencyMs (%d) > TTFBMs (%d) across multi-chunk stream", res.LatencyMs, res.TTFBMs)
	}
	// Standard v2 model pricing ($0.00018/char).
	wantCost := float64(res.CharCount) * elevenlabs.CostPerCharStandard
	if math.Abs(res.EstCostUSD-wantCost) > 1e-12 {
		t.Fatalf("EstCostUSD = %.10f, want %.10f", res.EstCostUSD, wantCost)
	}
}

func TestListVoices(t *testing.T) {
	var seenMethod, seenPath, seenKey string
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		seenMethod = r.Method
		seenPath = r.URL.Path
		seenKey = r.Header.Get("xi-api-key")
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{
			"voices": [
				{
					"voice_id": "JBFqnCBsd6RMkjVDRZzb",
					"name": "George",
					"category": "premade",
					"labels": {"accent": "british", "gender": "male"}
				}
			]
		}`))
	}))
	defer srv.Close()

	c, err := elevenlabs.New(elevenlabs.Config{
		APIKey:  "sk_voices_key",
		BaseURL: srv.URL,
	})
	if err != nil {
		t.Fatalf("New: %v", err)
	}

	voices, err := c.ListVoices(context.Background())
	if err != nil {
		t.Fatalf("ListVoices: %v", err)
	}
	if seenMethod != http.MethodGet || seenPath != "/v1/voices" || seenKey != "sk_voices_key" {
		t.Fatalf("unexpected request: %s %s key=%q", seenMethod, seenPath, seenKey)
	}
	if len(voices) != 1 || voices[0].VoiceID != elevenlabs.DefaultVoiceID || voices[0].Name != "George" {
		t.Fatalf("unexpected voices: %+v", voices)
	}
	if voices[0].Labels["accent"] != "british" {
		t.Fatalf("unexpected labels: %+v", voices[0].Labels)
	}
}

func TestTransient503RetryAndNoRetryOn400AndSecurityInvariants(t *testing.T) {
	var attempts atomic.Int32
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if attempts.Add(1) == 1 {
			w.WriteHeader(http.StatusServiceUnavailable)
			_, _ = w.Write([]byte(`{"detail":"service busy"}`))
			return
		}
		w.Header().Set("Content-Type", "audio/mpeg")
		_, _ = w.Write([]byte("OK_AUDIO"))
	}))
	defer srv.Close()

	c, err := elevenlabs.New(elevenlabs.Config{
		APIKey:     "sk_retry_key",
		BaseURL:    srv.URL,
		MaxRetries: elevenlabs.IntPtr(2),
		Sleep:      func(context.Context, time.Duration) error { return nil },
	})
	if err != nil {
		t.Fatalf("New: %v", err)
	}

	res, err := c.Synthesize(context.Background(), elevenlabs.SynthesizeRequest{Text: "Retry test"})
	if err != nil {
		t.Fatalf("Synthesize after 503 retry: %v", err)
	}
	if string(res.Audio) != "OK_AUDIO" || attempts.Load() != 2 {
		t.Fatalf("audio=%q attempts=%d", string(res.Audio), attempts.Load())
	}

	// 400 must not retry and must never leak xi-api-key, text, or raw body.
	const secretKey = "sk_SUPER_SECRET_XI_API_KEY"
	const secretText = "Top secret match script"
	var badAttempts atomic.Int32
	srv400 := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		badAttempts.Add(1)
		w.WriteHeader(http.StatusBadRequest)
		_, _ = w.Write([]byte(`{"detail":"RAW_ERROR_BODY_SECRET"}`))
	}))
	defer srv400.Close()

	c400, err := elevenlabs.New(elevenlabs.Config{
		APIKey:     secretKey,
		BaseURL:    srv400.URL,
		MaxRetries: elevenlabs.IntPtr(2),
		Sleep:      func(context.Context, time.Duration) error { return nil },
	})
	if err != nil {
		t.Fatalf("New: %v", err)
	}
	_, err = c400.Synthesize(context.Background(), elevenlabs.SynthesizeRequest{Text: secretText})
	var se *elevenlabs.StatusError
	if !errors.As(err, &se) || se.StatusCode != http.StatusBadRequest {
		t.Fatalf("err = %v, want StatusError{400}", err)
	}
	if badAttempts.Load() != 1 {
		t.Fatalf("400 must not retry; attempts=%d", badAttempts.Load())
	}
	for _, sensitive := range []string{secretKey, secretText, "RAW_ERROR_BODY_SECRET"} {
		if strings.Contains(err.Error(), sensitive) {
			t.Fatalf("error leaked %q: %v", sensitive, err)
		}
	}

	// Redirects must never be followed.
	var redirectHit atomic.Bool
	target := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		redirectHit.Store(true)
		w.WriteHeader(http.StatusOK)
	}))
	defer target.Close()

	srvRedirect := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		http.Redirect(w, r, target.URL, http.StatusFound)
	}))
	defer srvRedirect.Close()

	cRedir, err := elevenlabs.New(elevenlabs.Config{
		APIKey:     secretKey,
		BaseURL:    srvRedirect.URL,
		MaxRetries: elevenlabs.IntPtr(0),
	})
	if err != nil {
		t.Fatalf("New: %v", err)
	}
	_, err = cRedir.ListVoices(context.Background())
	if !errors.As(err, &se) || se.StatusCode != http.StatusFound {
		t.Fatalf("redirect err = %v, want StatusError{302}", err)
	}
	if redirectHit.Load() {
		t.Fatalf("client followed HTTP redirect (could leak xi-api-key)")
	}
}

func TestCancelledContextReturnsExactError(t *testing.T) {
	started := make(chan struct{})
	release := make(chan struct{})
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		close(started)
		select {
		case <-r.Context().Done():
		case <-release:
		}
	}))
	defer func() {
		close(release)
		srv.Close()
	}()

	c, err := elevenlabs.New(elevenlabs.Config{
		APIKey:     "sk_cancel_key",
		BaseURL:    srv.URL,
		MaxRetries: elevenlabs.IntPtr(2),
	})
	if err != nil {
		t.Fatalf("New: %v", err)
	}

	ctx, cancel := context.WithCancel(context.Background())
	go func() {
		<-started
		cancel()
	}()

	_, err = c.Synthesize(ctx, elevenlabs.SynthesizeRequest{Text: "Cancel me"})
	if err != context.Canceled {
		t.Fatalf("err = %v, want context.Canceled", err)
	}
}
