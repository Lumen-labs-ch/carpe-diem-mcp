/**
 * Aggregate an OpenAI chat-completions SSE stream into one completion object.
 *
 * Carpe specifics handled:
 *   - the final usage chunk (`choices: []`) carries `carpe_cost_usdc_micro` and
 *     `carpe_credits` — the authoritative cost of a streamed request;
 *   - the router's silence guard sends `: carpe-route market=… reason=…` comments
 *     instead of headers when no market answered within 20 s;
 *   - a failure after the headers arrives as `data: {"error":{…}}`, followed by the
 *     usage chunk when the part already written was billed.
 */
import { CarpeError } from './errors.js'

export interface AggregatedCompletion {
  completion: Record<string, unknown>
  costUsd?: number
  route?: { market?: string; reason?: string; attempts?: string }
}

interface ToolCallAcc {
  id?: string
  type?: string
  function: { name: string; arguments: string }
}

/**
 * A text received a token at a time. Joined every few hundred pieces: `+=` keeps a node per
 * token until the string is read (~40 bytes for ~4 characters), and an answer can be held
 * for minutes.
 */
class Pieces {
  private text = ''
  private readonly last: string[] = []
  length = 0

  add(piece: string): void {
    this.length += piece.length
    if (this.last.push(piece) >= 512) this.join()
  }

  private join(): void {
    this.text += this.last.join('')
    this.last.length = 0
  }

  toString(): string {
    if (this.last.length) this.join()
    return this.text
  }
}

/**
 * What has been read of a streamed answer so far. The caller keeps it, so an answer
 * cut before its end is not thrown away: `content` holds what had arrived.
 */
export class StreamedAnswer {
  readonly content = new Pieces()
  readonly reasoning = new Pieces()
  costUsd: number | undefined
  readonly route: NonNullable<AggregatedCompletion['route']> = {}
  /** The stream said `[DONE]`. */
  done = false
  /** The failure the stream reported after it started. */
  error: CarpeError | undefined
  private readonly decoder = new TextDecoder()
  private buf = ''
  private id: string | undefined
  private model: string | undefined
  private created: number | undefined
  private role = 'assistant'
  private finishReason: string | null = null
  private usage: Record<string, unknown> | undefined
  private readonly toolCalls: ToolCallAcc[] = []
  private toolCharacters = 0

  /** Characters held in memory: the answer so far, and a line not yet complete. */
  get held(): number {
    return this.content.length + this.reasoning.length + this.toolCharacters + this.buf.length
  }

  /** The upstream declared the end: `[DONE]`, a finish reason, or the usage chunk. */
  get complete(): boolean {
    return this.done || this.finishReason !== null || this.usage !== undefined
  }

  push(bytes: Uint8Array): void {
    this.buf += this.decoder.decode(bytes, { stream: true })
    let nl: number
    while (!this.done && (nl = this.buf.indexOf('\n')) >= 0) {
      const line = this.buf.slice(0, nl).replace(/\r$/, '')
      this.buf = this.buf.slice(nl + 1)
      if (line) this.line(line)
    }
  }

  /** The stream is over: read a last line that had no newline. */
  end(): void {
    const last = this.buf.trim()
    this.buf = ''
    if (last) this.line(last)
  }

  private line(line: string): void {
    if (line.startsWith('data:')) this.data(line.slice(5).trim())
    else if (line.startsWith(': carpe-route')) {
      for (const m of line.matchAll(/(market|reason|attempts)=("[^"]*"|\S+)/g)) {
        this.route[m[1] as 'market' | 'reason' | 'attempts'] = m[2].replace(/^"|"$/g, '')
      }
    }
  }

  private data(payload: string): void {
    if (payload === '[DONE]') {
      this.done = true
      return
    }
    let chunk: Record<string, unknown>
    try {
      chunk = JSON.parse(payload)
    } catch {
      return
    }
    if (chunk.error && typeof chunk.error === 'object') {
      const e = chunk.error as Record<string, unknown>
      // Kept, not thrown: the usage chunk that may follow says what was billed.
      this.error ??= new CarpeError({
        status: 200,
        code: String(e.code ?? e.type ?? 'STREAM_ERROR'),
        message: String(e.message ?? 'The stream failed after it started'),
      })
      return
    }
    this.id ??= chunk.id as string | undefined
    this.model ??= chunk.model as string | undefined
    this.created ??= chunk.created as number | undefined
    if (chunk.usage && typeof chunk.usage === 'object') {
      this.usage = chunk.usage as Record<string, unknown>
      const micro = Number(this.usage.carpe_cost_usdc_micro)
      if (Number.isFinite(micro)) this.costUsd = micro / 1e6
    }
    const choices = Array.isArray(chunk.choices) ? (chunk.choices as Record<string, unknown>[]) : []
    for (const c of choices) {
      if ((c.index ?? 0) !== 0) continue
      const d = (c.delta ?? {}) as Record<string, unknown>
      if (typeof d.role === 'string') this.role = d.role
      if (typeof d.content === 'string') this.content.add(d.content)
      if (typeof d.reasoning_content === 'string') this.reasoning.add(d.reasoning_content)
      if (typeof d.reasoning === 'string') this.reasoning.add(d.reasoning)
      if (Array.isArray(d.tool_calls)) {
        for (const tc of d.tool_calls as Record<string, unknown>[]) {
          const i = typeof tc.index === 'number' ? tc.index : this.toolCalls.length
          this.toolCalls[i] ??= { function: { name: '', arguments: '' } }
          const acc = this.toolCalls[i]
          if (typeof tc.id === 'string') acc.id = tc.id
          if (typeof tc.type === 'string') acc.type = tc.type
          const f = (tc.function ?? {}) as Record<string, unknown>
          for (const k of ['name', 'arguments'] as const) {
            const piece = f[k]
            if (typeof piece !== 'string') continue
            acc.function[k] += piece
            this.toolCharacters += piece.length
          }
        }
      }
      if (typeof c.finish_reason === 'string') this.finishReason = c.finish_reason
    }
  }

  result(): AggregatedCompletion {
    const message: Record<string, unknown> = { role: this.role, content: this.content.toString() || (this.toolCalls.length ? null : '') }
    if (this.reasoning.length) message.reasoning_content = this.reasoning.toString()
    if (this.toolCalls.length) message.tool_calls = this.toolCalls.filter(Boolean).map((t) => ({ id: t.id, type: t.type ?? 'function', function: t.function }))
    return {
      completion: {
        id: this.id,
        object: 'chat.completion',
        created: this.created,
        model: this.model,
        choices: [{ index: 0, message, finish_reason: this.finishReason }],
        ...(this.usage ? { usage: this.usage } : {}),
      },
      costUsd: this.costUsd,
      route: Object.keys(this.route).length ? this.route : undefined,
    }
  }
}

const SEALED = '__ENCRYPTED_REASONING__'

/**
 * What a person can read of `reasoning_content`. For OpenAI's models Venice puts summaries there, then the
 * reasoning itself, encrypted for the model's own later use: `__ENCRYPTED_REASONING__id=rs_…` and a line of
 * base64, or `__ENCRYPTED_REASONING__v1:{"items":[…]}` on one line when there are several blocks. At 2 700
 * characters a block and 9 a token, it would fill the assistant's context with noise.
 */
export function readableReasoning(text: unknown): string {
  if (typeof text !== 'string') return ''
  const lineEnd = (from: number) => {
    const nl = text.indexOf('\n', from)
    return nl < 0 ? text.length : nl
  }
  // Read forward once: this runs on text a model writes, whatever it writes (a pattern that starts with
  // `\s*` took seconds on a long run of blank lines).
  let out = ''
  let from = 0
  for (let at = text.indexOf(SEALED); at >= 0; at = text.indexOf(SEALED, from)) {
    out += text.slice(from, at).trimEnd()
    from = lineEnd(at)
    const end = lineEnd(from + 1)
    const line = text.slice(from + 1, end)
    // Short, it is only a block if the stream was cut in the middle of it.
    if ((line.length >= 40 || end === text.length) && /^[\w+/=-]*$/.test(line)) from = end
  }
  return (out + text.slice(from)).trim()
}

/**
 * Read `body` to its end into `answer`. Throws when the answer is not whole; `answer` still holds what arrived.
 * `maxHeld` bounds the characters kept, not the bytes received: each token comes in ~200 bytes of envelope, so a
 * limit on those cut an answer of 90 000 tokens at 16 MiB. `onChunk` is told that number after each chunk, and
 * may throw to end the answer there.
 */
export async function aggregateChatStream(
  body: ReadableStream<Uint8Array>,
  maxHeld: number,
  answer = new StreamedAnswer(),
  onChunk?: (held: number) => void,
): Promise<AggregatedCompletion> {
  const reader = body.getReader()
  while (!answer.done) {
    const { done: end, value } = await reader.read()
    if (end) break
    answer.push(value)
    try {
      if (answer.held > maxHeld) throw new CarpeError({ status: 200, code: 'RESPONSE_TOO_LARGE', message: `The answer exceeds ${maxHeld} characters.` })
      onChunk?.(answer.held)
    } catch (err) {
      await reader.cancel().catch(() => undefined)
      throw err
    }
  }
  answer.end()
  // After `[DONE]` nothing more is read: let go of the connection, whatever the other side does.
  void reader.cancel().catch(() => undefined)
  if (answer.error) throw answer.error
  if (!answer.complete) {
    throw new CarpeError({ status: 200, code: 'STREAM_INTERRUPTED', message: 'The answer stream ended before completion. The request may still have been billed — check carpe_usage_history.' })
  }
  return answer.result()
}
