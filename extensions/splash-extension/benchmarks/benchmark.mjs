#!/usr/bin/env node
/**
 * Benchmark an OpenAI-compatible local server (Splash or Jan's llama.cpp
 * session) over HTTP: time to first token, decode tok/s, total time.
 *
 * Usage (Mac, Splash running):
 *   node benchmark.mjs --url http://127.0.0.1:8000/v1 --label splash
 *   node benchmark.mjs --url http://127.0.0.1:<jan-llamacpp-port>/v1 --label jan-llamacpp
 *
 * Same model file/quant, same prompts, greedy sampling, 3 runs per prompt,
 * median reported. Record chip, RAM, macOS, engine version and model with
 * the output; numbers without that context are not comparable.
 */

const args = Object.fromEntries(
  process.argv.slice(2).reduce((acc, arg, i, arr) => {
    if (arg.startsWith('--')) acc.push([arg.slice(2), arr[i + 1]])
    return acc
  }, [])
)
const baseUrl = (args.url ?? 'http://127.0.0.1:8000/v1').replace(/\/+$/, '')
const label = args.label ?? baseUrl
const runs = Number(args.runs ?? 3)
const maxTokens = Number(args['max-tokens'] ?? 256)

const prompts = [
  {
    name: 'short-coding',
    text: 'Write a TypeScript function that debounces an async function and explain it briefly.',
  },
  {
    name: 'long-context',
    text:
      'Summarise the following log and list the three most likely root causes.\n' +
      'INFO worker started\n'.repeat(400) +
      'ERROR connection reset by peer\nWARN retrying\nERROR timeout after 30s\n',
  },
]

async function firstModel() {
  const res = await fetch(`${baseUrl}/models`)
  if (!res.ok) throw new Error(`GET /models failed: ${res.status}`)
  const body = await res.json()
  const id = body?.data?.[0]?.id
  if (!id) throw new Error('Server reports no models')
  return args.model ?? id
}

async function runOnce(model, prompt) {
  const started = performance.now()
  let firstTokenAt = null
  let completionTokens = 0
  let chars = 0
  const res = await fetch(`${baseUrl}/chat/completions`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      model,
      stream: true,
      temperature: 0,
      max_tokens: maxTokens,
      stream_options: { include_usage: true },
      messages: [{ role: 'user', content: prompt }],
    }),
  })
  if (!res.ok || !res.body) {
    throw new Error(`POST /chat/completions failed: ${res.status}`)
  }
  const decoder = new TextDecoder()
  let buffer = ''
  for await (const chunk of res.body) {
    buffer += decoder.decode(chunk, { stream: true })
    const lines = buffer.split('\n')
    buffer = lines.pop() ?? ''
    for (const line of lines) {
      const trimmed = line.trim()
      if (!trimmed.startsWith('data:') || trimmed.includes('[DONE]')) continue
      const data = JSON.parse(trimmed.slice(5).trim())
      const delta = data.choices?.[0]?.delta?.content ?? ''
      if (delta && firstTokenAt === null) firstTokenAt = performance.now()
      chars += delta.length
      if (data.usage?.completion_tokens) {
        completionTokens = data.usage.completion_tokens
      }
    }
  }
  const finished = performance.now()
  const decodeSeconds = (finished - (firstTokenAt ?? finished)) / 1000
  return {
    ttftMs: Math.round((firstTokenAt ?? finished) - started),
    totalMs: Math.round(finished - started),
    completionTokens: completionTokens || null,
    chars,
    // Only exact when the server reports usage; chars/4 is an estimate and
    // is labelled as such in the output.
    decodeTokPerSec: completionTokens
      ? Number((completionTokens / decodeSeconds).toFixed(1))
      : null,
    estimatedTokPerSec: Number((chars / 4 / decodeSeconds).toFixed(1)),
  }
}

const median = (values) =>
  [...values].sort((a, b) => a - b)[Math.floor(values.length / 2)]

const model = await firstModel()
console.log(`# ${label} | ${baseUrl} | model=${model} | runs=${runs}`)
for (const prompt of prompts) {
  const results = []
  for (let i = 0; i < runs; i++) results.push(await runOnce(model, prompt.text))
  console.log(
    JSON.stringify({
      label,
      prompt: prompt.name,
      ttftMsMedian: median(results.map((r) => r.ttftMs)),
      totalMsMedian: median(results.map((r) => r.totalMs)),
      decodeTokPerSecMedian: results[0].decodeTokPerSec
        ? median(results.map((r) => r.decodeTokPerSec))
        : null,
      estimatedTokPerSecMedian: median(
        results.map((r) => r.estimatedTokPerSec)
      ),
      runs: results,
    })
  )
}
