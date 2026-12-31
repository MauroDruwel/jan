import { describe, expect, it } from 'vitest'
import {
  DEFAULT_SPLASH_BASE_URL,
  normalizeBaseUrl,
  parseModelsResponse,
  parseSseLine,
  portFromBaseUrl,
  splashUnavailableMessage,
  isValidModelId,
  mergeModels,
  splashServeCommand,
} from './util'

describe('normalizeBaseUrl', () => {
  it('defaults to the local Splash server', () => {
    expect(normalizeBaseUrl()).toBe(DEFAULT_SPLASH_BASE_URL)
    expect(normalizeBaseUrl('')).toBe('http://127.0.0.1:8000/v1')
    expect(normalizeBaseUrl(null)).toBe('http://127.0.0.1:8000/v1')
  })

  it('adds /v1 when missing and strips trailing slashes', () => {
    expect(normalizeBaseUrl('http://127.0.0.1:8000')).toBe(
      'http://127.0.0.1:8000/v1'
    )
    expect(normalizeBaseUrl('http://localhost:9000/v1/')).toBe(
      'http://localhost:9000/v1'
    )
    expect(normalizeBaseUrl(' http://localhost:9000/v1 ')).toBe(
      'http://localhost:9000/v1'
    )
  })
})

describe('portFromBaseUrl', () => {
  it('extracts explicit and default ports', () => {
    expect(portFromBaseUrl('http://127.0.0.1:8000/v1')).toBe(8000)
    expect(portFromBaseUrl('http://localhost/v1')).toBe(80)
    expect(portFromBaseUrl('not a url')).toBe(8000)
  })
})

describe('parseModelsResponse', () => {
  it('parses the OpenAI model list shape', () => {
    expect(
      parseModelsResponse({
        data: [
          { id: 'unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_M' },
          { id: 'local/model', name: 'Local Model' },
          { id: '' },
          { name: 'no id' },
          'junk',
        ],
      })
    ).toEqual([
      {
        id: 'unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_M',
        name: 'unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_M',
      },
      { id: 'local/model', name: 'Local Model' },
    ])
  })

  it('returns an empty list for malformed bodies', () => {
    expect(parseModelsResponse(null)).toEqual([])
    expect(parseModelsResponse({})).toEqual([])
    expect(parseModelsResponse({ data: 'nope' })).toEqual([])
  })
})

describe('parseSseLine', () => {
  it('parses data chunks and ignores terminators', () => {
    expect(parseSseLine('data: {"id":"1"}')).toEqual({ id: '1' })
    expect(parseSseLine('data: [DONE]')).toBeNull()
    expect(parseSseLine('')).toBeNull()
    expect(parseSseLine(': keep-alive')).toBeNull()
  })
})

describe('splashUnavailableMessage', () => {
  it('tells the user how to start Splash', () => {
    const message = splashUnavailableMessage('http://127.0.0.1:8000')
    expect(message).toContain('http://127.0.0.1:8000/v1')
    expect(message).toContain('splash serve')
  })
})

describe('isValidModelId', () => {
  it('accepts hub-style ids and rejects traversal', () => {
    expect(isValidModelId('Qwen4-35B-A3B')).toBe(true)
    expect(isValidModelId('unsloth/Qwen4-35B-A3B-GGUF')).toBe(true)
    expect(isValidModelId('../escape')).toBe(false)
    expect(isValidModelId('a//b')).toBe(false)
    expect(isValidModelId('a b')).toBe(false)
  })
})

describe('mergeModels', () => {
  it('managed models win, server-only models still listed', () => {
    const managed = [{ id: 'a', sizeBytes: 10 }]
    const server = [{ id: 'a', sizeBytes: 0 }, { id: 'b', sizeBytes: 0 }]
    expect(mergeModels(managed, server)).toEqual([
      { id: 'a', sizeBytes: 10 },
      { id: 'b', sizeBytes: 0 },
    ])
  })
})

describe('splashServeCommand', () => {
  it('points Splash at the Jan-downloaded GGUF folder', () => {
    expect(
      splashServeCommand('Qwen4', '/data/splash/models/Qwen4/model.gguf')
    ).toBe('splash serve --model local/Qwen4 --model-dir /data/splash/models/Qwen4')
  })
})
