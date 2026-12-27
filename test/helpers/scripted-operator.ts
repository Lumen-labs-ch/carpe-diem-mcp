/**
 * An operator whose streamed chat answers are written by the test, one piece at a time:
 * the timing of an answer (slow, silent, cut) is what these tests are about, and
 * mock-carpe.ts answers everything at once.
 */
import { createServer, type IncomingHttpHeaders, type ServerResponse } from 'node:http'
import type { AddressInfo } from 'node:net'

export class ScriptedChat {
  /** The connector's connection to the operator is closed, by either side. */
  readonly closed: Promise<void>
  private open = false

  constructor(
    readonly path: string,
    readonly headers: IncomingHttpHeaders,
    readonly body: any,
    private readonly res: ServerResponse,
  ) {
    this.closed = new Promise((resolve) => res.once('close', () => resolve()))
  }

  /** The operator has started to answer, and says nothing yet. */
  headers200(): void {
    if (!this.open) this.res.writeHead(200, { 'content-type': 'text/event-stream' }).flushHeaders()
    this.open = true
  }

  private event(chunk: unknown): void {
    this.headers200()
    this.res.write(`data: ${typeof chunk === 'string' ? chunk : JSON.stringify(chunk)}\n\n`)
  }

  text(content: string): void {
    this.event({ id: 'c1', model: this.body.model, choices: [{ index: 0, delta: { role: 'assistant', content } }] })
  }

  reasoning(reasoning_content: string): void {
    this.event({ id: 'c1', model: this.body.model, choices: [{ index: 0, delta: { reasoning_content } }] })
  }

  /** A failure after the headers. */
  error(code: string, message: string): void {
    this.event({ error: { message, type: 'upstream_error', code } })
  }

  usage(micro: number): void {
    this.event({ object: 'chat.completion.chunk', choices: [], usage: { prompt_tokens: 5, completion_tokens: 2, carpe_cost_usdc_micro: micro } })
  }

  /** The end of a whole answer. */
  finish(content: string, micro: number): void {
    this.event({ id: 'c1', model: this.body.model, choices: [{ index: 0, delta: { content }, finish_reason: 'stop' }] })
    this.usage(micro)
    this.end()
  }

  end(): void {
    this.done()
    this.res.end()
  }

  /** `[DONE]`, and the connection left open. */
  done(): void {
    this.event('[DONE]')
  }

  /** A comment: bytes, but nothing of an answer. */
  comment(text = 'waiting'): void {
    this.headers200()
    this.res.write(`: ${text}\n\n`)
  }

  /** The network drops. */
  drop(): void {
    this.res.destroy()
  }
}

/** `p`, or a failure: some of these would otherwise succeed on their own after minutes of silence. */
export async function within<T>(p: Promise<T>, ms = 5000): Promise<T> {
  let timer!: NodeJS.Timeout
  const late = new Promise<never>((_, no) => (timer = setTimeout(() => no(new Error(`not within ${ms} ms`)), ms)))
  return Promise.race([p, late]).finally(() => clearTimeout(timer))
}

export interface ScriptedOperator {
  base: string
  /** Every chat request received. */
  chats: ScriptedChat[]
  /** The next chat request not yet taken by the test. */
  next: () => Promise<ScriptedChat>
  close: () => Promise<void>
}

export async function startScriptedOperator(): Promise<ScriptedOperator> {
  const chats: ScriptedChat[] = []
  const waiting: ((c: ScriptedChat) => void)[] = []
  let taken = 0
  const server = createServer(async (req, res) => {
    const chunks: Buffer[] = []
    for await (const c of req) chunks.push(c as Buffer)
    const body = chunks.length ? JSON.parse(Buffer.concat(chunks).toString('utf8')) : undefined
    const path = new URL(req.url ?? '/', 'http://x').pathname
    if (path.endsWith('/chat/completions')) {
      const chat = new ScriptedChat(path, req.headers, body, res)
      chats.push(chat)
      const w = waiting.shift()
      if (w) {
        taken++
        w(chat)
      }
      return
    }
    res.writeHead(200, { 'content-type': 'application/json' })
    res.end(JSON.stringify(path.endsWith('/router/quote') ? { carpeCostUsd: 0.02, best: { market: 'carpe', costUsd: 0.02 }, candidates: [{ market: 'carpe', available: true, costUsd: 0.02 }] } : {}))
  })
  await new Promise<void>((r) => server.listen(0, '127.0.0.1', () => r()))
  return {
    base: `http://127.0.0.1:${(server.address() as AddressInfo).port}/api/operator`,
    chats,
    next: () => (taken < chats.length ? Promise.resolve(chats[taken++]) : new Promise((resolve) => waiting.push(resolve))),
    close: async () => {
      server.closeAllConnections()
      await new Promise<void>((r) => server.close(() => r()))
    },
  }
}
