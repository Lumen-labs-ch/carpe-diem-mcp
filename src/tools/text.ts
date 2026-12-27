/** Paid text tools: chat (and reading a long answer), embeddings, web search / scrape. */
import { randomUUID } from 'node:crypto'
import type { CallToolResult } from '@modelcontextprotocol/sdk/types.js'
import { z } from 'zod'
import { cancelledOnPurpose, defaultWaitSeconds, type Answer } from '../answers.js'
import { SilenceLimit, type CallMeta, type CarpeClient } from '../carpe-client.js'
import type { Config, Surface } from '../config.js'
import { CarpeError, describeError, LocalRefusal } from '../errors.js'
import { aggregateChatStream, readableReasoning, StreamedAnswer } from '../sse.js'
import { estimateInputTokens, type SpendGuard, type SpendHold } from '../spend-guard.js'
import { costInfo, encodeJob, fail, ok, paid, progress, routeInfo, safe, surfaceOf, type ToolContext, type ToolDef, type ToolExtra } from './context.js'
import { fetchModels } from './catalog.js'

const ROUTE = z
  .enum(['carpe', 'router'])
  .optional()
  .describe('"carpe" → /v1: Carpe alone, always in its TEE, Carpe price. "router" → /router: best price across markets (may be served outside a TEE; see privacy). Default from CARPE_DEFAULT_ROUTE.')

const PRIVACY = z
  .union([z.boolean(), z.literal('private')])
  .optional()
  .describe('route "router" only. true = TEE markets only (Carpe, Chutes, Venice); "private" = for models Venice runs privately, only markets that keep nothing. Ignored on route "carpe", which is always TEE.')

const WAIT_CHAT = z
  .number()
  .int()
  .min(0)
  .max(600)
  .optional()
  .describe('Seconds to wait for the whole answer before returning a job_id (default: less than your client waits for a tool call; 0 = start it and return at once).')

/** Far above the longest answer (128 000 tokens, their encrypted reasoning included: ~2.5 million characters). */
const MAX_ANSWER_CHARACTERS = 4 * 1024 * 1024
/** What a stopped model gets to end: the connection is only being closed. */
const STOP_MS = 5000

/** A sign of life to the client while it waits, when it asked for them. */
const PROGRESS_EVERY_MS = 10_000

const soFar = (a: Answer): string => {
  const p = a.progress()
  if (p.content) return `${p.content} characters written so far`
  return p.reasoning ? `still thinking, ${p.reasoning} characters of reasoning so far` : 'no text yet: the model may be thinking'
}

const seconds = (a: Answer): number => Math.round(((a.endedAt ?? Date.now()) - a.startedAt) / 1000)

/**
 * Wait for an answer until `until`, then return it, or the job_id to read it with. A person who cancels the
 * wait stops the model. `asked`: by the call that asked for it, which returns the result as it is.
 */
async function follow(ctx: ToolContext, a: Answer, until: number, extra: ToolExtra, asked: boolean): Promise<CallToolResult> {
  let n = 0
  const beat = setInterval(() => void progress(extra, ++n, undefined, `${a.model}: ${soFar(a)}`), PROGRESS_EVERY_MS)
  try {
    await ctx.answers.wait(a, until - Date.now(), extra.signal)
  } finally {
    clearInterval(beat)
  }
  if (a.result) {
    a.returned = true
    return asked ? a.result : { ...a.result, structuredContent: { job_id: a.id, status: a.result.isError ? 'failed' : 'completed', ...a.result.structuredContent } }
  }
  a.left = true
  if (extra.signal?.aborted && cancelledOnPurpose(extra.signal.reason)) a.stop()
  const p = a.progress()
  return ok(
    `Not finished after ${seconds(a)} s (${soFar(a)}). It goes on without this call and nothing is lost: carpe_chat_status with job_id "${a.id}" waits for the rest and returns the whole answer. Do not send the request again, it would be billed twice.`,
    { job_id: a.id, status: 'running', model: a.model, elapsed_seconds: seconds(a), characters_so_far: p.content, ...(p.reasoning ? { reasoning_characters_so_far: p.reasoning } : {}) },
  )
}

/** `fetch` reports a lost connection as a bare TypeError ("terminated", "fetch failed"). */
function lostConnection(err: unknown): unknown {
  if (!(err instanceof TypeError)) return err
  return new CarpeError({
    status: 0,
    code: 'CONNECTION_LOST',
    message: `The connection to Carpe Diem failed (${err.message}). If the request had been received it may have been billed — check carpe_usage_history before sending it again.`,
  })
}

interface ChatRequest {
  surface: Surface
  model: string
  /** Serialized once: the parsed messages weigh several times that, and are not kept while the model writes. */
  body: string
  privacy: unknown
  /** The router may keep the answer to replay it: no privacy or retention constraint was asked. */
  replayable: boolean
  estimate: number | undefined
  /** The guard that reserved: remote mode replaces a user's every day, and the answer may end after that. */
  guard: SpendGuard
  hold: SpendHold
  notes: string[]
}

/**
 * What `answers.start` runs and asks. Made out of the tool's handler, whose variables (the prompt, the
 * session) would otherwise stay in memory with them.
 */
const reading = (client: CarpeClient, cfg: Config, q: ChatRequest, live: StreamedAnswer) => (stopped: AbortSignal, holds: (n: number) => void) =>
  readAnswer(client, cfg, q, live, stopped, holds)
const progressOf = (live: StreamedAnswer) => () => ({ content: live.content.length, reasoning: readableReasoning(live.reasoning.toString()).length })

/** Read the whole answer into `live`, whatever becomes of the call that asked for it. A failure is a result too. */
async function readAnswer(
  client: CarpeClient,
  cfg: Config,
  q: ChatRequest,
  live: StreamedAnswer,
  stopped: AbortSignal,
  holds: (characters: number) => void,
): Promise<CallToolResult> {
  const { surface, model, guard, hold, estimate } = q
  const path = surface === 'router' ? '/router/chat/completions' : '/v1/chat/completions'
  const quiet = new SilenceLimit(cfg.chatSilenceMs)
  let completion: Record<string, any>
  let meta: CallMeta = { status: 0 }
  /** What the stream itself says of the cost and the route, when the headers did not. */
  const fromStream = () => {
    if (meta.costUsd === undefined && live.costUsd !== undefined) {
      meta.costUsd = live.costUsd
      meta.costSource = 'stream-usage'
    }
    if (!meta.routeMarket && live.route.market) meta.routeMarket = live.route.market
    if (!meta.routeReason && live.route.reason) meta.routeReason = live.route.reason
    if (!meta.routeAttempts && live.route.attempts) meta.routeAttempts = live.route.attempts
  }
  try {
    if (client.usesBearer) {
      const r = await client.openStream({
        path,
        body: q.body,
        // The router replays the first answer for a repeated key instead of re-running (and re-billing) it.
        idempotencyKey: q.replayable ? randomUUID() : undefined,
        signal: AbortSignal.any([stopped, quiet.signal, AbortSignal.timeout(cfg.chatMaxMs)]),
        onActivity: () => quiet.touch(),
      })
      meta = r.meta
      if (r.json) completion = r.json as Record<string, any>
      else {
        const heard = (held: number) => {
          quiet.touch()
          holds(held)
        }
        completion = (await aggregateChatStream(r.stream!, MAX_ANSWER_CHARACTERS, live, heard)).completion
        fromStream()
      }
      if (meta.costUsd === undefined) {
        const micro = Number(completion?.usage?.carpe_cost_usdc_micro)
        if (Number.isFinite(micro)) {
          meta.costUsd = micro / 1e6
          meta.costSource = 'stream-usage'
        }
      }
    } else {
      // x402 (or no payment → refused by the client): the x402 chat routes answer non-streamed.
      const res = await client.request({
        method: 'POST',
        auth: 'paid',
        path,
        x402Path: surface === 'router' ? '/router/x402/chat/completions' : '/v1/x402/chat/completions',
        body: q.body,
        signal: stopped,
        // Nothing arrives before the end: the same patience as between two pieces of a stream.
        timeoutMs: cfg.chatSilenceMs,
      })
      meta = res.meta
      completion = res.json<Record<string, any>>()
    }
  } catch (caught) {
    const err = lostConnection(caught)
    fromStream()
    if (live.costUsd === undefined) guard.fail(hold, err)
    else guard.settle(hold, meta)
    const content = live.content.toString()
    const reasoning = readableReasoning(live.reasoning.toString())
    if (!content && !reasoning) return fail(err)
    // Paid for: what had arrived is handed over, as the error it is.
    const error = describeError(err)
    const got = content ? `Its first ${content.length} characters, all that arrived:\n\n${content}` : 'Only reasoning had arrived, nothing of the answer itself.'
    return {
      isError: true,
      content: [{ type: 'text', text: `The answer was cut before its end. ${error.message} (${error.code})\n${got}` }],
      structuredContent: {
        error,
        incomplete: true,
        model,
        content,
        ...(reasoning ? { reasoning_content: reasoning } : {}),
        cost: costInfo(meta, estimate, guard),
        route: routeInfo(surface, meta, q.privacy),
      },
    }
  } finally {
    quiet.stop()
  }
  guard.settle(hold, meta)

  const choice = completion?.choices?.[0] ?? {}
  const msg = choice.message ?? {}
  const reasoning = readableReasoning(msg.reasoning_content)
  const route = routeInfo(surface, meta, q.privacy)
  const cost = costInfo(meta, estimate, guard)
  const structured: Record<string, unknown> = {
    model: completion.model ?? model,
    content: msg.content ?? null,
    ...(reasoning ? { reasoning_content: reasoning } : {}),
    ...(msg.tool_calls ? { tool_calls: msg.tool_calls } : {}),
    finish_reason: choice.finish_reason ?? null,
    usage: completion.usage ?? null,
    cost,
    route,
    ...(completion.id ? { id: completion.id } : {}),
    ...(meta.compat ? { compat: meta.compat } : {}),
    ...(q.notes.length ? { notes: q.notes } : {}),
  }
  const footer = `\n\n— ${cost.usd !== null ? `$${Number(cost.usd).toFixed(6)}` : 'cost not reported'} · ${route.surface === 'carpe' ? '/v1 (Carpe TEE)' : `/router → ${route.route_used}${route.tee === false ? ' (not TEE)' : ''}`} · ${structured.model}`
  const text =
    (typeof msg.content === 'string' && msg.content ? msg.content : '') +
    (msg.tool_calls ? `${msg.content ? '\n\n' : ''}Tool calls:\n${JSON.stringify(msg.tool_calls, null, 2)}` : '') +
    footer
  return ok(text, structured)
}

export function textTools(ctx: ToolContext): ToolDef[] {
  const owner = ctx.media.owner ?? ''
  const waitUntil = (from: number, asked: number | undefined) => from + (asked ?? ctx.cfg.chatWaitSeconds ?? defaultWaitSeconds(ctx.clientName?.())) * 1000
  return [
    {
      name: 'carpe_chat',
      title: 'Chat completion',
      description:
        'Run a chat completion on Carpe Diem (OpenAI-compatible; Venice models: GPT, Claude, Gemini, DeepSeek, GLM, Qwen, Llama, uncensored models…). ' +
        'Two surfaces: route "carpe" (/v1, Carpe\'s TEE, private) or route "router" (/router, cheapest market). Returns the answer plus usage, the exact cost billed and which market served it. ' +
        'Supports function tools, response_format (JSON schema), reasoning_effort and Venice web search. Paid — use carpe_quote first for expensive requests. ' +
        'A long answer comes back as status "running" with a job_id: read it with carpe_chat_status. If this call times out in your client, the answer is not lost either: carpe_chat_status without job_id lists it.',
      paid: true,
      inputSchema: {
        prompt: z.string().optional().describe('User message (shortcut for messages).'),
        system: z.string().optional().describe('System prompt, used with prompt.'),
        messages: z.array(z.record(z.any())).optional().describe('Full OpenAI-style messages array (takes precedence over prompt/system).'),
        model: z.string().optional().describe(`Model id (default ${ctx.cfg.defaultChatModel}). See carpe_list_models type "text".`),
        route: ROUTE,
        max_tokens: z.number().int().min(1).optional().describe('Output token cap (also bounds the cost).'),
        temperature: z.number().min(0).max(2).optional(),
        top_p: z.number().min(0).max(1).optional(),
        stop: z.union([z.string(), z.array(z.string())]).optional(),
        seed: z.number().int().optional(),
        response_format: z.record(z.any()).optional().describe('e.g. {"type":"json_schema","json_schema":{…}}'),
        tools: z.array(z.record(z.any())).optional().describe('OpenAI function tools; tool calls are returned, not executed.'),
        tool_choice: z.any().optional(),
        reasoning_effort: z.string().optional().describe('none | low | medium | high … (model-dependent).'),
        web_search: z.enum(['off', 'auto', 'on']).optional().describe('Venice web search (extra flat fee per search that runs).'),
        privacy: PRIVACY,
        provider: z
          .object({
            sort: z.enum(['price', 'latency', 'throughput']).optional(),
            max_price: z.object({ prompt: z.number(), completion: z.number(), request: z.number().optional() }).optional().describe('USD per 1M tokens.'),
            zdr: z.boolean().optional().describe('Only markets that retain nothing.'),
            data_collection: z.enum(['allow', 'deny']).optional(),
          })
          .optional()
          .describe('route "router" only: OpenRouter-style routing preferences.'),
        wait_seconds: WAIT_CHAT,
        extra: z.record(z.any()).optional().describe('Additional body fields passed through verbatim (e.g. venice_parameters, frequency_penalty).'),
      },
      handler: safe(async (a, extra) => {
        const until = waitUntil(Date.now(), a.wait_seconds)
        const surface = surfaceOf(ctx, a.route)
        const model: string = a.model ?? ctx.cfg.defaultChatModel
        const messages =
          a.messages ??
          (a.prompt !== undefined ? [...(a.system ? [{ role: 'system', content: a.system }] : []), { role: 'user', content: a.prompt }] : undefined)
        if (!messages?.length) throw new LocalRefusal('BAD_REQUEST', 'Give prompt or messages.')
        const notes: string[] = []
        const body: Record<string, unknown> = { ...(a.extra ?? {}), model, messages }
        for (const k of ['max_tokens', 'temperature', 'top_p', 'stop', 'seed', 'response_format', 'tools', 'tool_choice', 'reasoning_effort'] as const) {
          if (a[k] !== undefined) body[k] = a[k]
        }
        if (a.web_search && a.web_search !== 'off') {
          body.venice_parameters = { ...((body.venice_parameters as object) ?? {}), enable_web_search: a.web_search }
        }
        if (surface === 'router') {
          if (a.privacy !== undefined) body.privacy = a.privacy
          if (a.provider) body.provider = a.provider
        } else {
          if (a.privacy !== undefined) notes.push('privacy ignored: route "carpe" (/v1) is always served in Carpe\'s TEE.')
          if (a.provider) notes.push('provider ignored: it only applies to route "router".')
        }

        const estimate = await ctx.estimator.tokenCost(model, estimateInputTokens(messages), a.max_tokens ?? 1024, surface, a.privacy)
        if (extra.signal?.aborted) throw new LocalRefusal('CANCELLED', 'Cancelled before anything was sent.')
        const guard = ctx.guard
        const hold = guard.reserve('carpe_chat', estimate)
        const live = new StreamedAnswer()
        const request: ChatRequest = {
          surface,
          model,
          body: JSON.stringify({ ...body, ...(ctx.client.usesBearer ? { stream: true, stream_options: { include_usage: true } } : { stream: false }) }),
          privacy: a.privacy,
          replayable: surface === 'router' && a.privacy === undefined && !a.provider?.zdr && a.provider?.data_collection !== 'deny',
          estimate,
          guard,
          hold,
          notes,
        }
        let answer: Answer
        try {
          answer = ctx.answers.start({
            id: encodeJob(ctx.client.mode === 'x402' ? 'x402' : surface === 'router' ? 'router' : 'v1', 'chat', randomUUID(), model),
            owner,
            model,
            requestBytes: Buffer.byteLength(request.body),
            progress: progressOf(live),
            work: reading(ctx.client.detached(), ctx.cfg, request, live),
          })
        } catch (err) {
          guard.fail(hold, err)
          throw err
        }
        return follow(ctx, answer, until, extra, true)
      }),
    },
    {
      name: 'carpe_chat_status',
      title: 'Read a long answer',
      description:
        'Wait for an answer carpe_chat left in progress (job_id), then return it whole, exactly as carpe_chat would. ' +
        'Without job_id: list your answers in progress and those finished in the last hour, to find the one of a carpe_chat call that timed out in your client. ' +
        'stop: true ends one nobody needs any more, and its spending. Free: it never sends the request again.',
      paid: false,
      inputSchema: {
        job_id: z.string().min(1).optional().describe('From carpe_chat. Omit to list them.'),
        wait_seconds: WAIT_CHAT,
        stop: z.boolean().optional().describe('With job_id: stop the model now and return what it has written (billed).'),
      },
      handler: safe(async (a, extra) => {
        const until = waitUntil(Date.now(), a.wait_seconds)
        if (a.job_id !== undefined) {
          const found = ctx.answers.get(owner, a.job_id)
          if (!found) {
            throw new LocalRefusal(
              'JOB_NOT_FOUND',
              `No answer has the job_id "${String(a.job_id).slice(0, 200)}".`,
              'Answers are kept in memory for one hour after their end, less when many are kept, and a restart of this server drops them. Without job_id, this tool lists those it still has; carpe_usage_history shows what was billed.',
            )
          }
          if (a.stop) {
            found.stop()
            await ctx.answers.wait(found, STOP_MS)
            if (!found.result) return ok('The model was told to stop and its connection is still closing. Call again in a few seconds to read what it had written.', { job_id: found.id, status: 'stopping' })
          }
          return follow(ctx, found, until, extra, false)
        }
        if (a.stop) throw new LocalRefusal('BAD_REQUEST', 'stop needs the job_id of the answer to stop.')
        const answers = ctx.answers.list(owner).map((x) => {
          // An x402 answer arrives in one piece: only its result knows its length.
          const content = x.result?.structuredContent?.content
          return {
            job_id: x.id,
            model: x.model,
            status: !x.result ? 'running' : x.result.isError ? 'failed' : 'completed',
            started_at: new Date(x.startedAt).toISOString(),
            elapsed_seconds: seconds(x),
            characters: typeof content === 'string' ? content.length : x.progress().content,
          }
        })
        if (!answers.length) return ok('No answer in progress or kept. One returned by its own call within 45 s is not kept; the others are, for up to one hour after their end.', { answers })
        return ok(`${answers.map((x) => `- ${x.job_id}: ${x.model}, ${x.status}, started ${x.started_at}, ${x.elapsed_seconds} s, ${x.characters} characters`).join('\n')}\nRead one with its job_id.`, { answers })
      }),
    },
    {
      name: 'carpe_embeddings',
      title: 'Embeddings',
      description:
        'Compute embedding vectors (OpenAI-compatible) for 1–128 texts. route "carpe" (/v1) or "router" (/router, cheapest market; privacy applies). Paid per input token.',
      paid: true,
      inputSchema: {
        input: z.union([z.string().min(1), z.array(z.string().min(1)).min(1).max(128)]).describe('Text or array of up to 128 texts.'),
        model: z.string().optional().describe('Embedding model id (default: text-embedding-bge-m3). See carpe_list_models type "embedding".'),
        route: ROUTE,
        dimensions: z.number().int().min(1).optional(),
        encoding_format: z.enum(['float', 'base64']).optional(),
        privacy: PRIVACY,
      },
      handler: safe(async (a, extra) => {
        const surface = surfaceOf(ctx, a.route)
        let model: string | undefined = a.model
        if (!model) {
          const all = await fetchModels(ctx).catch(() => [])
          model = all.find((m) => m.id === 'text-embedding-bge-m3')?.id ?? all.find((m) => m.carpe_diem_type === 'embedding')?.id ?? 'text-embedding-bge-m3'
        }
        const body: Record<string, unknown> = { model, input: a.input }
        if (a.dimensions) body.dimensions = a.dimensions
        if (a.encoding_format) body.encoding_format = a.encoding_format
        if (surface === 'router' && a.privacy !== undefined) body.privacy = a.privacy
        const estimate = await ctx.estimator.tokenCost(model, estimateInputTokens(a.input), 1, surface, a.privacy)
        const res = await paid(ctx, 'carpe_embeddings', estimate, {
          method: 'POST',
          path: surface === 'router' ? '/router/embeddings' : '/v1/embeddings',
          x402Path: '/v1/x402/embeddings',
          json: body,
          auth: 'paid',
          signal: extra.signal,
        })
        const out = res.json<{ data?: { index: number; embedding: number[] | string }[]; model?: string; usage?: unknown }>()
        const vectors = out.data ?? []
        const dims = Array.isArray(vectors[0]?.embedding) ? (vectors[0].embedding as number[]).length : null
        const structured = {
          model: out.model ?? model,
          count: vectors.length,
          dimensions: dims,
          embeddings: vectors.map((v) => v.embedding),
          usage: out.usage ?? null,
          cost: costInfo(res.meta, estimate, ctx.guard),
          route: routeInfo(ctx.client.mode === 'x402' ? 'carpe' : surface, res.meta, a.privacy),
        }
        return ok(JSON.stringify(structured), structured)
      }),
    },
    {
      name: 'carpe_web_search',
      title: 'Web search',
      description: 'Live web search through Carpe (Venice augment/search). Always on /v1 — no market arbitrates web search. Flat fee per call (see carpe_pricing, model augment-search).',
      paid: true,
      inputSchema: {
        query: z.string().min(1),
        extra: z.record(z.any()).optional().describe('Additional Venice augment/search parameters, passed through.'),
      },
      handler: safe(async (a, extra) => {
        const estimate = await ctx.estimator.fixedCost('augment-search')
        const res = await paid(ctx, 'carpe_web_search', estimate, {
          method: 'POST', path: '/v1/augment/search', x402Path: '/v1/x402/augment/search', json: { ...(a.extra ?? {}), query: a.query }, auth: 'paid', signal: extra.signal,
        })
        const out = res.json<Record<string, unknown>>()
        return ok(JSON.stringify(out, null, 2), { result: out, cost: costInfo(res.meta, estimate, ctx.guard), route: routeInfo('carpe', res.meta) })
      }),
    },
    {
      name: 'carpe_web_scrape',
      title: 'Web page scrape',
      description: 'Fetch one web page as text/markdown through Carpe (Venice augment/scrape). Always on /v1. Flat fee per call.',
      paid: true,
      inputSchema: {
        url: z.string().url(),
        extra: z.record(z.any()).optional(),
      },
      handler: safe(async (a, extra) => {
        const estimate = await ctx.estimator.fixedCost('augment-scrape')
        const res = await paid(ctx, 'carpe_web_scrape', estimate, {
          method: 'POST', path: '/v1/augment/scrape', x402Path: '/v1/x402/augment/scrape', json: { ...(a.extra ?? {}), url: a.url }, auth: 'paid', signal: extra.signal,
        })
        const out = res.isJson ? res.json<Record<string, unknown>>() : { content: res.text() }
        const content = typeof out.content === 'string' ? out.content : typeof out.markdown === 'string' ? out.markdown : JSON.stringify(out, null, 2)
        return ok(content, { result: out, cost: costInfo(res.meta, estimate, ctx.guard), route: routeInfo('carpe', res.meta) })
      }),
    },
  ]
}
