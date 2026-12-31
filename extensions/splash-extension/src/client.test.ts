import { describe, expect, it, vi } from 'vitest'
import {
  DEFAULT_SPLASH_BASE_URL,
  buildAuthHeaders,
  createCombinedAbort,
  detectModelFormat,
  extractErrorMessage,
  findServedModel,
  formatServeCommand,
  formatUnavailableError,
  hasUrlScheme,
  isHttpsUrl,
  isManagedSubpath,
  isSafeFilename,
  isSafeRelativeFilePath,
  isValidModelId,
  mergeCatalogModels,
  normalizeBaseUrl,
  normalizeSplashRequest,
  originFromBaseUrl,
  parseHealthResponse,
  parseModelsResponse,
  parseSseLine,
  portFromBaseUrl,
  safeFileNameFromUrl,
} from './client'

describe('splash client helpers', () => {
  it('normalizes base URLs and extracts origin/port', () => {
    expect(normalizeBaseUrl('')).toBe(DEFAULT_SPLASH_BASE_URL)
    expect(normalizeBaseUrl('http://127.0.0.1:9000')).toBe('http://127.0.0.1:9000/v1')
    expect(normalizeBaseUrl('http://127.0.0.1:9000/v1/')).toBe('http://127.0.0.1:9000/v1')
    expect(normalizeBaseUrl('https://mac.local/proxy/v1')).toBe('https://mac.local/proxy/v1')
    expect(originFromBaseUrl('http://127.0.0.1:9000/v1')).toBe('http://127.0.0.1:9000')
    expect(portFromBaseUrl('http://127.0.0.1:9000/v1')).toBe(9000)
    expect(portFromBaseUrl('https://mac.local/v1')).toBe(443)
  })

  it('builds auth headers only when a non-empty key is present', () => {
    expect(buildAuthHeaders('')).toEqual({})
    expect(buildAuthHeaders('   ')).toEqual({})
    expect(buildAuthHeaders('sk-test')).toEqual({ Authorization: 'Bearer sk-test' })
  })

  it('validates model IDs and protects managed subpaths', () => {
    expect(isValidModelId('unsloth/Qwen4-35B-A3B')).toBe(true)
    expect(isValidModelId('../escape')).toBe(false)
    expect(isValidModelId('foo//bar')).toBe(false)
    expect(isValidModelId('foo bar')).toBe(false)

    expect(isManagedSubpath('splash/models/qwen/model.gguf', 'qwen')).toBe(true)
    expect(isManagedSubpath('splash/models/qwen/../other/model.gguf', 'qwen')).toBe(false)
    expect(isManagedSubpath('/Users/me/Models/qwen', 'qwen')).toBe(false)
    expect(isManagedSubpath('mlx/models/qwen/model.safetensors', 'qwen')).toBe(false)
  })

  it('detects model formats and builds documented splash serve commands', () => {
    expect(detectModelFormat('/tmp/a.GGUF')).toBe('gguf')
    expect(detectModelFormat('/tmp/model.safetensors')).toBe('mlx')
    expect(detectModelFormat('/tmp/folder')).toBe('unknown')

    expect(
      formatServeCommand('qwen-35b', '/Users/me/My Models/qwen', {
        mmprojPath: '/Users/me/mmproj.gguf',
        specDraftPath: '/Users/me/draft.gguf',
        port: 9001,
        hasApiKey: true,
      })
    ).toBe(
      `splash serve --model local/qwen-35b --model-dir '/Users/me/My Models/qwen' --draft-model /Users/me/draft.gguf --mmproj /Users/me/mmproj.gguf --port 9001 --api-key "$SPLASH_API_KEY"`
    )

    expect(formatUnavailableError('http://127.0.0.1:8000')).toContain(
      'brew install incoai/tap/splash'
    )
    expect(formatServeCommand('local/qwen-35b', '/tmp/qwen')).toBe(
      'splash serve --model local/qwen-35b --model-dir /tmp/qwen'
    )
    expect(
      findServedModel('qwen-35b', [
        { id: 'local/qwen-35b', name: 'local/qwen-35b', capabilities: ['tools'] },
      ])?.id
    ).toBe('local/qwen-35b')
  })

  it('validates https URLs and rejects path traversal filenames', () => {
    expect(isHttpsUrl('https://huggingface.co/a/b.gguf')).toBe(true)
    expect(isHttpsUrl('http://huggingface.co/a/b.gguf')).toBe(false)
    expect(isHttpsUrl('file:///etc/passwd')).toBe(false)
    expect(hasUrlScheme('ftp://example.com/a')).toBe(true)
    expect(hasUrlScheme('/Users/me/model.gguf')).toBe(false)

    expect(isSafeFilename('model.gguf')).toBe(true)
    expect(isSafeFilename('..')).toBe(false)
    expect(isSafeFilename('a/b')).toBe(false)
    expect(isSafeFilename('a\\b')).toBe(false)

    expect(isSafeRelativeFilePath('subdir/tokenizer.json')).toBe(true)
    expect(isSafeRelativeFilePath('../escape.json')).toBe(false)
    expect(isSafeRelativeFilePath('/abs/path.json')).toBe(false)
    expect(isSafeRelativeFilePath('sub\\evil.json')).toBe(false)

    expect(
      safeFileNameFromUrl('https://example.com/models/qwen.gguf?download=1', 'model.gguf')
    ).toBe('qwen.gguf')
    expect(() =>
      safeFileNameFromUrl('https://example.com/models/%2e%2e', 'model.gguf')
    ).toThrow(/Unsafe download filename/)
    expect(() =>
      safeFileNameFromUrl('https://example.com/models/a%2fb.gguf', 'model.gguf')
    ).toThrow(/Unsafe download filename/)
  })

  it('parses health and /v1/models payloads including Splash metadata', () => {
    expect(parseHealthResponse(200, { status: 'ok' })).toEqual({
      healthy: true,
      code: 'ok',
    })
    expect(parseHealthResponse(503, { status: 'engine_exit_overdue' })).toMatchObject({
      healthy: false,
      code: 'engine_exit_overdue',
    })
    expect(parseHealthResponse(503, { status: 'engine_recovering' })).toMatchObject({
      healthy: false,
      code: 'engine_recovering',
    })

    const models = parseModelsResponse({
      data: [
        {
          id: 'incoai/Qwen3.8-27B-Splash',
          owned_by: 'splash',
          context_length: 131072,
          input_modalities: ['text', 'image'],
        },
        { id: '' },
      ],
    })
    expect(models).toEqual([
      {
        id: 'incoai/Qwen3.8-27B-Splash',
        name: 'incoai/Qwen3.8-27B-Splash',
        ownedBy: 'splash',
        contextLength: 131072,
        capabilities: ['tools', 'vision'],
      },
    ])
  })

  it('merges managed and remote models while preserving local metadata', () => {
    const merged = mergeCatalogModels(
      [
        { id: 'm1', capabilities: ['tools'], sizeBytes: 100 },
        { id: 'qwen-35b', capabilities: ['tools'], sizeBytes: 200 },
      ],
      [
        { id: 'm1', capabilities: ['tools', 'vision'], sizeBytes: 0 },
        { id: 'local/qwen-35b', capabilities: ['tools', 'vision'], sizeBytes: 0 },
        { id: 'm2', capabilities: ['tools'], sizeBytes: 0 },
      ]
    )
    expect(merged).toEqual([
      { id: 'm1', capabilities: ['tools', 'vision'], sizeBytes: 100 },
      { id: 'qwen-35b', capabilities: ['tools', 'vision'], sizeBytes: 200 },
      { id: 'm2', capabilities: ['tools'], sizeBytes: 0 },
    ])
  })

  it('normalizes sampler names/ranges and strips llama.cpp-only fields', () => {
    const normalized = normalizeSplashRequest({
      model: 'qwen',
      messages: [{ role: 'user', content: 'hi' }],
      stream: true,
      temperature: 3.5,
      top_p: 0,
      top_k: -5,
      min_p: -0.2,
      presence_penalty: 4,
      frequency_penalty: -4,
      repeat_penalty: 1.15,
      repeat_last_n: 64,
      mirostat: 2,
      dry_multiplier: 0.8,
      grammar: 'root ::= "a"',
      tools: [{ type: 'function', function: { name: 'lookup' } }],
      tool_choice: 'auto',
      response_format: { type: 'json_object' },
      reasoning_effort: 'medium',
    })

    expect(normalized).toEqual({
      model: 'qwen',
      messages: [{ role: 'user', content: 'hi' }],
      stream: true,
      temperature: 2,
      top_k: -1,
      min_p: 0,
      presence_penalty: 2,
      frequency_penalty: -2,
      repetition_penalty: 1.15,
      tools: [{ type: 'function', function: { name: 'lookup' } }],
      tool_choice: 'auto',
      response_format: { type: 'json_object' },
      reasoning_effort: 'medium',
    })
    expect('repeat_penalty' in normalized).toBe(false)
    expect('mirostat' in normalized).toBe(false)

    const coerced = normalizeSplashRequest({
      temperature: '',
      top_p: '0.9',
      top_k: '40',
      min_p: '1.5',
      presence_penalty: '  ',
      repeat_penalty: '1.25',
      json_schema: '{"type":"object","properties":{"ok":{"type":"boolean"}}}',
    })
    expect(coerced).toEqual({
      top_p: 0.9,
      top_k: 40,
      min_p: 1,
      repetition_penalty: 1.25,
      response_format: {
        type: 'json_schema',
        json_schema: {
          name: 'response',
          schema: { type: 'object', properties: { ok: { type: 'boolean' } } },
        },
      },
    })
    expect(typeof coerced.repetition_penalty).toBe('number')
    expect('json_schema' in coerced).toBe(false)
    expect('temperature' in coerced).toBe(false)
    expect('presence_penalty' in coerced).toBe(false)
  })

  it('parses SSE lines and HTTP error payloads', () => {
    expect(parseSseLine('')).toEqual({ kind: 'ignore' })
    expect(parseSseLine(': keep-alive')).toEqual({ kind: 'ignore' })
    expect(parseSseLine('event: message')).toEqual({ kind: 'ignore' })
    expect(parseSseLine('data:[DONE]')).toEqual({ kind: 'done' })
    expect(parseSseLine('data: {"id":"1"}')).toEqual({ kind: 'chunk', data: { id: '1' } })
    expect(parseSseLine('error: {"error":{"message":"boom"}}')).toEqual({
      kind: 'error',
      message: 'boom',
    })

    expect(extractErrorMessage(400, '{"error":{"message":"bad temperature"}}')).toBe(
      'Splash API error (400): bad temperature'
    )
    expect(extractErrorMessage(500, 'raw fail')).toBe('Splash API error (500): raw fail')
  })

  it('combines external abort and idle timeout safely', () => {
    vi.useFakeTimers()
    try {
      const ext = new AbortController()
      const combined = createCombinedAbort(100, ext)
      vi.advanceTimersByTime(60)
      combined.reset()
      vi.advanceTimersByTime(60)
      expect(combined.signal.aborted).toBe(false)
      ext.abort(new Error('user stop'))
      expect(combined.signal.aborted).toBe(true)
      combined.dispose()

      const timed = createCombinedAbort(50)
      vi.advanceTimersByTime(55)
      expect(timed.signal.aborted).toBe(true)
      timed.dispose()
    } finally {
      vi.useRealTimers()
    }
  })
})
