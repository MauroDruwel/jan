#!/usr/bin/env node
/**
 * Zero-dependency OpenAI-compatible benchmark for Splash, llama.cpp, and MLX.
 * Measures TTFT, decode tok/s, and optional tool-call latency.
 */

function parseArgs(argv) {
  const args = {
    url: 'http://127.0.0.1:8000/v1',
    model: '',
    label: 'engine',
    runs: 3,
    maxTokens: 256,
    apiKey: process.env.SPLASH_API_KEY || '',
    prompt:
      'Write a concise TypeScript LRU cache with get, set, and size methods.',
    tools: false,
  }
  for (let i = 2; i < argv.length; i += 1) {
    const key = argv[i]
    const val = argv[i + 1]
    if (key === '--url' && val) args.url = val.replace(/\/+$/, '')
    else if (key === '--model' && val) args.model = val
    else if (key === '--label' && val) args.label = val
    else if (key === '--runs' && val) args.runs = Math.max(1, Number(val) || 3)
    else if (key === '--max-tokens' && val) args.maxTokens = Math.max(16, Number(val) || 256)
    else if (key === '--api-key' && val) args.apiKey = val
    else if (key === '--prompt' && val) args.prompt = val
    else if (key === '--tools') {
      args.tools = true
      i -= 1
    }
  }
  return args
}

function median(values) {
  const sorted = [...values].sort((a, b) => a - b)
  const mid = Math.floor(sorted.length / 2)
  return sorted.length % 2 ? sorted[mid] : (sorted[mid - 1] + sorted[mid]) / 2
}

async function resolveModel(args, headers) {
  if (args.model) return args.model
  const res = await fetch(`${args.url}/models`, { headers })
  if (!res.ok) throw new Error(`GET ${args.url}/models failed (${res.status})`)
  const data = await res.json()
  const first = data?.data?.[0]?.id
  if (!first) throw new Error('No models reported by /v1/models; pass --model')
  return first
}

async function runOnce(args, model, headers) {
  const body = {
    model,
    stream: true,
    stream_options: { include_usage: true },
    temperature: 0,
    max_tokens: args.maxTokens,
    messages: [{ role: 'user', content: args.prompt }],
    ...(args.tools
      ? {
          tools: [
            {
              type: 'function',
              function: {
                name: 'get_weather',
                description: 'Return current weather for a city.',
                parameters: {
                  type: 'object',
                  properties: { city: { type: 'string' } },
                  required: ['city'],
                },
              },
            },
          ],
          tool_choice: 'auto',
        }
      : {}),
  }

  const t0 = performance.now()
  let ttftMs = 0
  let tokenEvents = 0
  let completionTokens = 0

  const res = await fetch(`${args.url}/chat/completions`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json', ...headers },
    body: JSON.stringify(body),
  })
  if (!res.ok || !res.body) {
    throw new Error(`POST /chat/completions failed (${res.status})`)
  }

  const reader = res.body.getReader()
  const decoder = new TextDecoder()
  let buf = ''

  while (true) {
    const { done, value } = await reader.read()
    if (done) break
    buf += decoder.decode(value, { stream: true })
    const lines = buf.split(/\r?\n/)
    buf = lines.pop() ?? ''

    for (const raw of lines) {
      const line = raw.trim()
      if (!line.startsWith('data:')) continue
      const payload = line.slice(5).trim()
      if (!payload || payload === '[DONE]') continue
      const chunk = JSON.parse(payload)
      const delta = chunk.choices?.[0]?.delta
      if (delta?.content || delta?.reasoning_content || delta?.tool_calls?.length) {
        if (!ttftMs) ttftMs = performance.now() - t0
        tokenEvents += 1
      }
      if (chunk.usage?.completion_tokens) {
        completionTokens = chunk.usage.completion_tokens
      }
    }
  }

  const totalMs = performance.now() - t0
  const tokens = completionTokens || tokenEvents
  const decodeMs = Math.max(1, totalMs - ttftMs)
  const decodeTps = tokens > 1 ? ((tokens - 1) / decodeMs) * 1000 : 0
  return { ttftMs, totalMs, tokens, decodeTps }
}

async function main() {
  const args = parseArgs(process.argv)
  const headers = args.apiKey ? { Authorization: `Bearer ${args.apiKey}` } : {}
  const model = await resolveModel(args, headers)

  const results = []
  for (let i = 0; i < args.runs; i += 1) {
    results.push(await runOnce(args, model, headers))
  }

  const medTtft = median(results.map((r) => r.ttftMs))
  const medTps = median(results.map((r) => r.decodeTps))
  const medTokens = median(results.map((r) => r.tokens))

  console.log('| Label | Model | Runs | Tokens (med) | TTFT ms (med) | Decode tok/s (med) |')
  console.log('| --- | --- | ---: | ---: | ---: | ---: |')
  console.log(
    `| ${args.label} | ${model} | ${args.runs} | ${medTokens.toFixed(0)} | ${medTtft.toFixed(1)} | ${medTps.toFixed(1)} |`
  )
}

main().catch((err) => {
  console.error(err instanceof Error ? err.message : String(err))
  process.exit(1)
})
