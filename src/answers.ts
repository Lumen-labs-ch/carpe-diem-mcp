/**
 * Chat answers in progress, and the long ones just finished.
 *
 * An answer can take longer than a client waits for a tool call: Claude gives a call
 * 240 s, others are reported to give up after about 60 s. So an answer is read here,
 * apart from the call that asked for it. `carpe_chat` waits for it for a while, then
 * hands back a job_id; `carpe_chat_status` waits for the rest and returns it whole. A
 * client that gave up before it got the job_id finds the answer in the list.
 *
 * - In memory only, like the media store (remote/media-store.ts): a restart loses them.
 * - An answer returned to the call that asked for it, within KEEP_AFTER_MS, is forgotten
 *   at once. Any other stays ANSWER_TTL_MS after its end: nothing proves that the client
 *   of a long call was still there to receive it.
 * - Bounded, per owner and in total: answers in progress, the bytes of their requests
 *   (which stay in memory until the end), and the bytes of the finished ones (the oldest
 *   leave first, those already returned before the others). What the answers in progress
 *   hold is bounded in total: the one that would pass it ends there.
 * - A finished answer is its result and nothing else: an entry must not hold on to the
 *   request or to the session it came from, which its size would not count.
 * - An answer belongs to its owner (the hashed `sub` in remote mode): nobody else can
 *   list it or read it.
 */
import type { CallToolResult } from '@modelcontextprotocol/sdk/types.js'
import { CarpeError, LocalRefusal } from './errors.js'
import { fail } from './tools/context.js'

export const ANSWER_TTL_MS = 60 * 60 * 1000
/** Under the shortest limit reported for a client (about 60 s). */
export const KEEP_AFTER_MS = 45_000
/** What an entry costs besides its result: it bounds their number too. */
export const ENTRY_BYTES = 2048
/** A request under this (a prompt of ~30 000 tokens) is never refused for the room the large ones take. */
export const SMALL_REQUEST_BYTES = 128 * 1024

const MiB = 1024 * 1024

export interface AnswerLimits {
  /** Answers in progress at once, per owner and in total. */
  runningPerOwner: number
  running: number
  /** Bytes of their requests, per owner and in total. */
  requestBytesPerOwner: number
  requestBytes: number
  /** Characters received of all the answers in progress. */
  held: number
  /** Bytes of finished answers kept, per owner and in total. */
  bytesPerOwner: number
  bytes: number
}

/** The local server serves one person, on their own machine: only what it keeps is bounded. */
export const LOCAL_LIMITS: AnswerLimits = {
  runningPerOwner: Infinity,
  running: Infinity,
  requestBytesPerOwner: Infinity,
  requestBytes: Infinity,
  held: Infinity,
  bytesPerOwner: 32 * MiB,
  bytes: 32 * MiB,
}

/** Characters received so far: of the answer, and of the reasoning before it. */
export interface Progress {
  content: number
  reasoning: number
}

export interface Answer {
  /** The job_id. */
  readonly id: string
  readonly owner: string
  readonly model: string
  readonly startedAt: number
  /** Settles when the answer has ended, well or not (never rejects). */
  readonly ended: Promise<void>
  /** The calls waiting for the end. One that leaves takes its entry away: it would keep its request alive. */
  readonly waiting: Set<() => void>
  progress: () => Progress
  /** Stop the model: what it has written so far is what the result will hold. */
  stop: () => void
  endedAt: number | undefined
  /** What the tool returns, once ended. */
  result: CallToolResult | undefined
  /** Its call returned without it (job_id handed back, or client gone). */
  left: boolean
  /** Returned at least once: the first to leave when room is needed. */
  returned: boolean
  /** While in progress: the bytes of its request, and the characters received. */
  requestBytes: number
  held: number
  /** Once ended: what it costs to keep. */
  bytes: number
}

export interface NewAnswer {
  id: string
  owner: string
  model: string
  requestBytes: number
  progress: () => Progress
  /** Reads the whole answer, until `signal` aborts. It says what it holds as it grows, which throws when there is no room. */
  work: (signal: AbortSignal, holds: (characters: number) => void) => Promise<CallToolResult>
}

// Made here, not in a method: a closure keeps every variable captured in the scope it was made in.
const nothing = () => undefined
const constant =
  <T>(value: T) =>
  () =>
    value
const stopper = (ctl: AbortController) => () =>
  ctl.abort(new CarpeError({ status: 0, code: 'CANCELLED', message: 'The model was stopped, as asked. What it had already written is billed.' }))

export class ChatAnswers {
  private readonly answers = new Map<string, Answer>()
  /** Characters of the answers in progress. */
  private held = 0

  constructor(
    readonly limits: AnswerLimits = LOCAL_LIMITS,
    /** Told when an answer whose call had already returned ends (remote mode logs it). */
    private readonly onLateEnd: (a: Answer) => void = nothing,
    private readonly now: () => number = Date.now,
  ) {}

  /** Start reading an answer, or refuse (nothing sent) when too many are in progress. */
  start(o: NewAnswer): Answer {
    this.sweep()
    const running = [...this.answers.values()].filter((a) => !a.result)
    const mine = running.filter((a) => a.owner === o.owner)
    const requests = (of: Answer[]) => of.reduce((n, a) => n + a.requestBytes, o.requestBytes)
    const mb = (n: number) => `${Math.ceil(n / MiB)} MiB`
    if (o.requestBytes > this.limits.requestBytesPerOwner) {
      throw new LocalRefusal(
        'REQUEST_TOO_LARGE',
        `This request weighs ${mb(o.requestBytes)}, more than the ${mb(this.limits.requestBytesPerOwner)} accepted for a chat. Nothing was sent or paid.`,
        'Give images as https:// URLs rather than data: URIs, or split the request.',
      )
    }
    if (mine.length >= this.limits.runningPerOwner || requests(mine) > this.limits.requestBytesPerOwner) {
      throw new LocalRefusal(
        'TOO_MANY_ANSWERS',
        `${mine.length} answers are already being written for this account (at most ${this.limits.runningPerOwner} at once, and ${mb(this.limits.requestBytesPerOwner)} of requests). Nothing was sent or paid.`,
        'Wait for one with carpe_chat_status (without job_id, it lists them), or stop one with stop: true, then retry.',
      )
    }
    if (running.length >= this.limits.running || (o.requestBytes > SMALL_REQUEST_BYTES && requests(running) > this.limits.requestBytes)) {
      throw new LocalRefusal('SERVER_BUSY', 'The hosted server is already writing as many answers as it can. Nothing was sent or paid.', 'Retry in a minute.')
    }
    const ctl = new AbortController()
    // Starts in a microtask, once `answer` exists. An error nobody expected is a failed answer like any
    // other: neither one that never ends, nor an unhandled rejection, which would stop the hosted server.
    const ended = Promise.resolve()
      .then(() => o.work(ctl.signal, (characters) => this.hold(answer, characters)))
      .catch(fail)
      .then((result) => this.finish(answer, result))
      .catch(nothing)
    const answer: Answer = {
      id: o.id,
      owner: o.owner,
      model: o.model,
      startedAt: this.now(),
      ended,
      waiting: new Set(),
      progress: o.progress,
      stop: stopper(ctl),
      endedAt: undefined,
      result: undefined,
      left: false,
      returned: false,
      requestBytes: o.requestBytes,
      held: 0,
      bytes: 0,
    }
    this.answers.set(o.id, answer)
    return answer
  }

  private hold(a: Answer, characters: number): void {
    this.held += characters - a.held
    a.held = characters
    if (this.held > this.limits.held) {
      throw new CarpeError({
        status: 0,
        code: 'SERVER_BUSY',
        message: 'The hosted server has no memory left for the answers in progress: this one was cut. What it had written is billed.',
        hint: 'Ask for the rest in a few minutes, in shorter answers.',
      })
    }
  }

  private finish(a: Answer, result: CallToolResult): void {
    a.result = result
    a.endedAt = this.now()
    for (const go of a.waiting) go()
    a.progress = constant(a.progress())
    a.stop = nothing
    a.requestBytes = 0
    this.held -= a.held
    a.held = 0
    // Its call is still there, and it was quick: the call returns it, nothing to keep.
    if (!a.left && a.endedAt - a.startedAt < KEEP_AFTER_MS) {
      this.answers.delete(a.id)
      return
    }
    // Two copies of the text (content and structuredContent), two bytes a character at worst.
    a.bytes = ENTRY_BYTES + 2 * JSON.stringify(result).length
    // Its call returns it now: kept in case its client had gone, never at the expense of one nobody has read.
    if (!a.left) a.returned = true
    this.makeRoomFor(a)
    if (a.left) this.onLateEnd(a)
  }

  /** Wait until the answer has ended, `ms` have passed, or `signal` aborts. */
  wait(a: Answer, ms: number, signal?: AbortSignal): Promise<void> {
    if (a.result || ms <= 0 || signal?.aborted) return Promise.resolve()
    return new Promise((resolve) => {
      const go = () => {
        clearTimeout(timer)
        signal?.removeEventListener('abort', go)
        a.waiting.delete(go)
        resolve()
      }
      const timer = setTimeout(go, ms)
      signal?.addEventListener('abort', go, { once: true })
      a.waiting.add(go)
    })
  }

  get(owner: string, id: string): Answer | undefined {
    this.sweep()
    const a = this.answers.get(id)
    return a?.owner === owner ? a : undefined
  }

  /** The owner's answers, oldest first. */
  list(owner: string): Answer[] {
    this.sweep()
    return [...this.answers.values()].filter((a) => a.owner === owner)
  }

  /** `a` just ended: finished answers leave until it fits, in its owner's share first, then in the total. */
  private makeRoomFor(a: Answer): void {
    const cut = (max: number, among: (x: Answer) => boolean) => {
      const kept = [...this.answers.values()].filter((x) => x.result && among(x))
      let total = kept.reduce((n, x) => n + x.bytes, 0)
      kept.sort((x, y) => Number(y.returned) - Number(x.returned) || x.endedAt! - y.endedAt!)
      for (const x of kept) {
        if (total <= max) return
        if (x === a && a.left) continue // Nobody has it yet: it is handed over whatever its size.
        this.answers.delete(x.id)
        total -= x.bytes
      }
    }
    cut(this.limits.bytesPerOwner, (x) => x.owner === a.owner)
    cut(this.limits.bytes, constant(true))
  }

  sweep(now = this.now()): void {
    for (const [id, a] of this.answers) if (a.endedAt !== undefined && a.endedAt + ANSWER_TTL_MS <= now) this.answers.delete(id)
  }

  get size(): number {
    return this.answers.size
  }

  /** Nobody can read them any more: stop those in progress, forget the others. */
  close(): void {
    for (const a of this.answers.values()) if (!a.result) a.stop()
    this.answers.clear()
  }
}

/** "240 seconds per tool call" (claude.com/docs/connectors/building), less a margin for the way back. */
const CLAUDE_WAIT_S = 220
/** The others: ChatGPT, Codex and others are reported to give up after about 60 s. */
const OTHER_WAIT_S = 50

/** How long carpe_chat waits before it hands back a job_id: less than its client waits for a tool call. */
export function defaultWaitSeconds(client: string | undefined): number {
  return /claude|anthropic/i.test(client ?? '') ? CLAUDE_WAIT_S : OTHER_WAIT_S
}

/**
 * Did the person cancel, or did their client run out of patience? Both arrive as
 * `notifications/cancelled`. A person who cancels wants the spending to stop; a client that
 * timed out ("MCP error -32001: Request timed out", "context deadline exceeded") would like the answer all the same. No
 * reason given (it is optional), or a closed connection: it goes on, and `stop: true` stops it.
 */
export function cancelledOnPurpose(reason: unknown): boolean {
  return typeof reason === 'string' && reason.trim() !== '' && !/time[ds]?[\s-]*out|deadline|-32001/i.test(reason)
}
