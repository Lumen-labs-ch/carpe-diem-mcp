/**
 * Chat answers longer than a tool call: never cut while the model writes, handed over
 * later, and what had arrived is given back when they really are cut.
 */
import { after, afterEach, before, beforeEach, describe, mock, test } from 'node:test'
import assert from 'node:assert/strict'
import { spawn } from 'node:child_process'
import { dirname, join } from 'node:path'
import { fileURLToPath } from 'node:url'
import { setFlagsFromString } from 'node:v8'
import { runInNewContext } from 'node:vm'
import { Client } from '@modelcontextprotocol/sdk/client/index.js'
import { InMemoryTransport } from '@modelcontextprotocol/sdk/inMemory.js'
import type { CallToolResult } from '@modelcontextprotocol/sdk/types.js'
import { ANSWER_TTL_MS, cancelledOnPurpose, ChatAnswers, defaultWaitSeconds, ENTRY_BYTES, KEEP_AFTER_MS, SMALL_REQUEST_BYTES, type AnswerLimits } from '../src/answers.js'
import { CarpeClient, SilenceLimit } from '../src/carpe-client.js'
import { loadConfig } from '../src/config.js'
import { buildServer } from '../src/server.js'
import { Estimator, SpendGuard } from '../src/spend-guard.js'
import { textTools } from '../src/tools/text.js'
import { harness, type Harness } from './helpers/harness.js'
import { KEY } from './helpers/mock-carpe.js'
import { startScriptedOperator, within, type ScriptedOperator } from './helpers/scripted-operator.js'

const pause = (ms: number) => new Promise((r) => setTimeout(r, ms))
const MODEL = 'openai-gpt-63-astra'

setFlagsFromString('--expose-gc')
const gc = runInNewContext('gc') as () => void
/** Nothing keeps it in memory any more. */
const collected = async (ref: WeakRef<object>) => {
  for (let i = 0; i < 20 && ref.deref(); i++) {
    await pause(20)
    gc()
  }
  return ref.deref() === undefined
}

describe('an answer longer than a tool call', () => {
  let op: ScriptedOperator
  let h: Harness
  before(async () => {
    op = await startScriptedOperator()
  })
  after(async () => {
    await op.close()
  })
  beforeEach(async () => {
    h = await harness(op.base, { CARPE_API_KEY: KEY, CARPE_HTTP_TIMEOUT_MS: '1000', CARPE_CHAT_SILENCE_MS: '1000' })
  })
  afterEach(async () => {
    h.built.answers.close()
    await h.close()
  })
  const ask = (args: Record<string, unknown> = {}) => h.call('carpe_chat', { prompt: 'Review this code', model: MODEL, ...args })
  const read = (args: Record<string, unknown> = {}) => h.call('carpe_chat_status', args)

  test('a model that keeps writing is never cut, however long it takes', async () => {
    const r = ask()
    const chat = await op.next()
    // 2 s of writing, twice the limits set above: a clock on the whole answer cut it at 1 s.
    for (let i = 0; i < 7; i++) {
      chat.text(`${i} `)
      await pause(300)
    }
    chat.finish('end', 1500)
    const out = await r
    assert.equal(out.isError, false, out.text)
    assert.equal(out.structured.content, '0 1 2 3 4 5 6 end')
    assert.equal(out.structured.cost.usd, 0.0015)
    assert.equal(out.structured.job_id, undefined, 'returned by its own call: no job to follow')
    assert.equal(h.built.answers.size, 0, 'nothing is kept of an answer returned at once')
  })

  test('not finished in time: a job_id at once, then the whole answer, billed once', async () => {
    const seen = op.chats.length
    const first = await ask({ wait_seconds: 0 })
    const chat = await op.next()
    assert.equal(first.isError, false)
    assert.equal(first.structured.status, 'running')
    assert.match(first.structured.job_id, /^v1:chat:[0-9a-f-]{36}:openai-gpt-63-astra$/)
    assert.match(first.text, /carpe_chat_status/)
    assert.match(first.text, /Do not send the request again/)
    assert.equal(h.built.guard.spentUsd, 0, 'not settled before its end')

    chat.text('Line 12 ')
    const still = await read({ job_id: first.structured.job_id, wait_seconds: 0 })
    assert.equal(still.structured.status, 'running')

    const last = read({ job_id: first.structured.job_id })
    chat.finish('is wrong.', 107_000)
    const out = await last
    assert.equal(out.isError, false, out.text)
    assert.equal(out.structured.content, 'Line 12 is wrong.')
    assert.equal(out.structured.status, 'completed')
    assert.equal(out.structured.job_id, first.structured.job_id)
    assert.equal(out.structured.cost.usd, 0.107)
    assert.match(out.text, /^Line 12 is wrong\./)
    assert.equal(h.built.guard.spentUsd, 0.107)

    // Read again (the first result may have been lost on the way): the same answer, nothing sent, nothing billed.
    const again = await read({ job_id: first.structured.job_id })
    assert.equal(again.text, out.text)
    assert.equal(op.chats.length - seen, 1, 'the operator was asked once')
    assert.equal(h.built.guard.spentUsd, 0.107)
  })

  test('the wait of the call counts from its start, and says how far the model is', async () => {
    const started = Date.now()
    const r = ask({ wait_seconds: 1 })
    const chat = await op.next()
    chat.reasoning('Let me see')
    const thinking = await r
    assert.ok(Date.now() - started >= 950 && Date.now() - started < 3000)
    assert.equal(thinking.structured.status, 'running')
    assert.match(thinking.text, /still thinking, 10 characters of reasoning so far/)
    chat.text('Done: ')
    await pause(50)
    assert.match((await read({ job_id: thinking.structured.job_id, wait_seconds: 0 })).text, /6 characters written so far/)
    chat.finish('ok', 10)
    assert.equal((await read({ job_id: thinking.structured.job_id })).structured.content, 'Done: ok')
  })

  test('the start of the response is a sign of life too', async () => {
    const r = ask()
    const chat = await op.next()
    await pause(600)
    chat.headers200()
    await pause(600)
    chat.finish('ok', 10)
    assert.equal((await r).structured.content, 'ok')
  })

  test('silence is what ends an answer, and what had arrived is given back', async () => {
    const r = ask()
    const chat = await op.next()
    chat.text('The first half')
    const out = await r
    assert.equal(out.isError, true)
    assert.equal(out.structured.error.code, 'ANSWER_STALLED')
    assert.match(out.structured.error.hint, /reasoning_effort/)
    assert.equal(out.structured.incomplete, true)
    assert.equal(out.structured.content, 'The first half')
    assert.match(out.text, /cut before its end[\s\S]*Its first 14 characters[\s\S]*The first half$/)
    assert.equal(h.built.guard.spentUsd, 0.02, 'possibly billed: the estimate is counted')
    await chat.closed
  })

  test('nothing at all: the same limit, and no pretence of an answer', async () => {
    const started = Date.now()
    const r = ask()
    await op.next()
    const out = await r
    assert.ok(Date.now() - started >= 950)
    assert.equal(out.structured.error.code, 'ANSWER_STALLED')
    assert.equal(out.structured.content, undefined)
    assert.equal(out.structured.incomplete, undefined)
  })

  test('an operator that sends bytes for ever without an answer is not followed for ever', async () => {
    const own = await harness(op.base, { CARPE_API_KEY: KEY, CARPE_CHAT_SILENCE_MS: '1000', CARPE_CHAT_MAX_MS: '1500' })
    const r = own.call('carpe_chat', { prompt: 'x', model: MODEL })
    const chat = await op.next()
    const beat = setInterval(() => chat.comment(), 200)
    try {
      assert.equal((await within(r)).structured.error.code, 'TIMEOUT')
    } finally {
      clearInterval(beat)
      own.built.answers.close()
      await own.close()
    }
  })

  test('the market that served a routed answer, when only the stream names it, whole answer or not', async () => {
    for (const whole of [true, false]) {
      const r = ask({ route: 'router' })
      const chat = await op.next()
      chat.comment('carpe-route market=surplus reason="slow start" attempts=surplus:ok')
      chat.text('Hi')
      if (whole) chat.finish('!', 10)
      else {
        await pause(50)
        chat.drop()
      }
      const { route } = (await r).structured
      assert.equal(route.route_used, 'surplus')
      assert.equal(route.reason, 'slow start')
      assert.equal(route.tee, false)
    }
  })

  test('after [DONE] the connection is let go, even if the other side keeps it open', async () => {
    const r = ask()
    const chat = await op.next()
    chat.text('whole')
    chat.done()
    assert.equal((await r).structured.content, 'whole')
    await within(chat.closed)
  })

  test('the encrypted reasoning of OpenAI\'s models is left out, whole answer or not', async () => {
    const blob = `\n\n__ENCRYPTED_REASONING__id=rs_0a68\n${'gAAAAABrMSuL-_x'.repeat(200)}==`
    const r = ask({ wait_seconds: 0 })
    const chat = await op.next()
    chat.reasoning('**Counting**\n\nTwo steps.')
    chat.reasoning(blob)
    const { job_id } = (await r).structured
    await pause(50)
    assert.match((await read({ job_id, wait_seconds: 0 })).text, /still thinking, 24 characters of reasoning/)
    chat.finish('4', 10)
    const out = await read({ job_id })
    assert.equal(out.structured.reasoning_content, '**Counting**\n\nTwo steps.')

    const cut = ask()
    const other = await op.next()
    other.reasoning(blob)
    await pause(50)
    other.drop()
    const failed = await cut
    assert.equal(failed.structured.incomplete, undefined, 'nothing anybody can read')
    assert.equal(failed.structured.error.code, 'CONNECTION_LOST')
  })

  test('no memory left on the server: the answer is cut there, and what had arrived is given back', async () => {
    ;(h.built.answers.limits as { held: number }).held = 20
    try {
      const r = ask()
      const chat = await op.next()
      chat.text('Twelve chars')
      await pause(50)
      chat.text(' and then more')
      const out = await within(r)
      assert.equal(out.structured.error.code, 'SERVER_BUSY')
      assert.equal(out.structured.content, 'Twelve chars and then more')
      assert.equal(h.built.guard.spentUsd, 0.02, 'possibly billed')
      await within(chat.closed)
    } finally {
      ;(h.built.answers.limits as { held: number }).held = Infinity
    }
  })

  test('a dropped connection gives back what had arrived, with an error that says so', async () => {
    const r = ask()
    const chat = await op.next()
    chat.text('Half of it')
    await pause(100)
    chat.drop()
    const out = await r
    assert.equal(out.isError, true)
    assert.equal(out.structured.error.code, 'CONNECTION_LOST')
    assert.equal(out.structured.content, 'Half of it')
  })

  test('only reasoning had arrived: said so, and handed over in structuredContent', async () => {
    const r = ask()
    const chat = await op.next()
    chat.reasoning('First, the loop')
    await pause(100)
    chat.drop()
    const out = await r
    assert.match(out.text, /Only reasoning had arrived/)
    assert.equal(out.structured.reasoning_content, 'First, the loop')
    assert.equal(out.structured.content, '')
  })

  test('the operator cuts the answer: its own error, and the cost it reports for the part written', async () => {
    const r = ask()
    const chat = await op.next()
    chat.text('Up to here')
    chat.error('PROVIDER_STREAM_IDLE', 'Upstream sent no data for 90s')
    chat.usage(4200)
    chat.end()
    const out = await r
    assert.equal(out.structured.error.code, 'PROVIDER_STREAM_IDLE')
    assert.equal(out.structured.content, 'Up to here')
    assert.equal(out.structured.cost.usd, 0.0042)
    assert.equal(h.built.guard.spentUsd, 0.0042, 'the reported cost, not the estimate')
  })

  test('the client times out: the model goes on, and the list finds the answer', async () => {
    const r = h.client.callTool({ name: 'carpe_chat', arguments: { prompt: 'x', model: MODEL } }, undefined, { timeout: 600 })
    const chat = await op.next()
    chat.text('Still ')
    await assert.rejects(r, /timed out/)
    await pause(50)
    const running = await read()
    assert.equal(running.structured.answers.length, 1)
    assert.equal(running.structured.answers[0].status, 'running')
    chat.finish('here', 10)
    const { job_id } = running.structured.answers[0]
    assert.equal((await read({ job_id })).structured.content, 'Still here')
    const listed = (await read()).structured.answers[0]
    assert.equal(listed.status, 'completed')
    assert.equal(listed.characters, 10)
    assert.equal(listed.model, MODEL)
  })

  test('the person cancels: the model is stopped, what it wrote stays readable', async () => {
    const ctl = new AbortController()
    const r = h.client.callTool({ name: 'carpe_chat', arguments: { prompt: 'x', model: MODEL } }, undefined, { signal: ctl.signal })
    const chat = await op.next()
    chat.text('Some text')
    await pause(100)
    ctl.abort('The user pressed stop')
    await assert.rejects(r)
    await within(chat.closed)
    const [a] = (await read()).structured.answers
    assert.equal(a.status, 'failed')
    const out = await read({ job_id: a.job_id })
    assert.equal(out.structured.status, 'failed')
    assert.equal(out.structured.error.code, 'CANCELLED')
    assert.equal(out.structured.content, 'Some text')
  })

  test('while its answer is waited for with carpe_chat_status: a time-out changes nothing, the person\'s stop stops it', async () => {
    const { structured } = await ask({ wait_seconds: 0 })
    const chat = await op.next()
    chat.text('Some')
    const params = { name: 'carpe_chat_status', arguments: { job_id: structured.job_id } }
    await assert.rejects(h.client.callTool(params, undefined, { timeout: 100 }), /timed out/)
    await pause(50)
    chat.text(' text')
    await pause(50)
    assert.equal((await read({ job_id: structured.job_id, wait_seconds: 0 })).structured.characters_so_far, 9)

    const ctl = new AbortController()
    const waiting = h.client.callTool(params, undefined, { signal: ctl.signal })
    await pause(50)
    ctl.abort('The user pressed stop')
    await assert.rejects(waiting)
    await within(chat.closed)
    assert.equal((await read({ job_id: structured.job_id })).structured.content, 'Some text')
  })

  test('stop: true ends an answer nobody needs any more, and returns what it had written', async () => {
    const { structured } = await ask({ wait_seconds: 0 })
    const chat = await op.next()
    chat.text('Enough')
    await pause(50)
    const out = await within(read({ job_id: structured.job_id, stop: true, wait_seconds: 0 }))
    assert.equal(out.structured.error.code, 'CANCELLED', 'the end is waited for, or it would say "it goes on"')
    assert.equal(out.structured.content, 'Enough')
    await within(chat.closed)
    // On a finished answer it changes nothing.
    const whole = await ask({ wait_seconds: 0 })
    ;(await op.next()).finish('all of it', 10)
    await pause(50)
    assert.equal((await read({ job_id: whole.structured.job_id, stop: true })).structured.content, 'all of it')
    assert.equal((await read({ stop: true })).structured.error.code, 'BAD_REQUEST', 'which one?')
  })

  test('cancelled while its price was being asked: nothing is sent', async () => {
    const seen = op.chats.length
    const ctl = new AbortController()
    const { client, guard, answers } = h.built
    const estimator = new Estimator(client)
    estimator.tokenCost = async () => {
      ctl.abort('The user pressed stop')
      return 0.02
    }
    const [tool] = textTools({ client, cfg: client.cfg, guard, answers, estimator, media: { allowLocalFiles: false, outputDir: undefined, maxInputBytes: 1 } })
    const out = await tool.handler({ prompt: 'x', model: MODEL }, { signal: ctl.signal })
    assert.equal((out.structuredContent as any).error.code, 'CANCELLED')
    await pause(50)
    assert.equal(op.chats.length, seen)
    assert.equal(h.built.guard.spentUsd, 0)
  })

  test('unknown job_id, empty list', async () => {
    const out = await read({ job_id: 'v1:chat:nope:m' })
    assert.equal(out.isError, true)
    assert.equal(out.structured.error.code, 'JOB_NOT_FOUND')
    assert.match(out.structured.error.hint, /one hour/)
    const none = await read()
    assert.equal(none.isError, false)
    assert.deepEqual(none.structured.answers, [])
  })

  test('an operator that cannot be reached: an error, and no pretence of an answer', async () => {
    const dead = await harness('http://127.0.0.1:9/api/operator', { CARPE_API_KEY: KEY })
    const out = await dead.call('carpe_chat', { prompt: 'x', model: MODEL })
    assert.equal(out.isError, true)
    assert.equal(out.structured.error.code, 'CONNECTION_LOST')
    assert.equal(out.structured.incomplete, undefined)
    await dead.close()
  })

  test('signs of life while it waits, when the client asks for them', async () => {
    mock.timers.enable({ apis: ['setInterval'] })
    try {
      const seen: any[] = []
      const r = h.client.callTool({ name: 'carpe_chat', arguments: { prompt: 'x', model: MODEL } }, undefined, { onprogress: (p) => void seen.push(p) })
      const chat = await op.next()
      mock.timers.tick(10_000)
      chat.text('Hello')
      await pause(50)
      mock.timers.tick(10_000)
      await pause(50)
      chat.finish('!', 10)
      await r
      assert.deepEqual(seen.map((p) => p.progress), [1, 2])
      assert.match(seen[0].message, /no text yet: the model may be thinking/)
      assert.match(seen[1].message, /5 characters written so far/)

      // Asked of the tool itself: the client hides what comes after the result.
      let sent = 0
      const tool = h.built.tools.find((t) => t.name === 'carpe_chat')!
      const direct = tool.handler({ prompt: 'x', model: MODEL }, { _meta: { progressToken: 1 }, sendNotification: async () => void sent++ })
      const again = await op.next()
      mock.timers.tick(10_000)
      again.finish('!', 10)
      await direct
      mock.timers.tick(60_000)
      assert.equal(sent, 1, 'silent once the answer is returned')
    } finally {
      mock.timers.reset()
    }
  })

  test('the default wait follows the client: under the 240 s of Claude, and the ~60 s of others', async () => {
    for (const [name, wait] of [['claude-ai', 220], ['claude-code', 220], ['Anthropic/ClaudeAI', 220], ['openai-mcp', 50], ['codex-mcp-client', 50], ['cursor-vscode', 50], [undefined, 50]] as const) {
      assert.equal(defaultWaitSeconds(name), wait, String(name))
    }
    const cfg = (env: Record<string, string>) => loadConfig({ CARPE_API_KEY: KEY, ...env })
    assert.equal(cfg({ CARPE_CHAT_WAIT_SECONDS: '1e9' }).chatWaitSeconds, 600)
    assert.equal(cfg({ CARPE_CHAT_MAX_MS: '1e12' }).chatMaxMs, 24 * 3600_000, 'a Node timer past 24 days fires at once')
    assert.equal(cfg({ CARPE_CHAT_SILENCE_MS: '900000' }).chatSilenceMs, 295_000)
    for (const [env, args, wait] of [[{}, {}, 220], [{ CARPE_CHAT_WAIT_SECONDS: '90' }, {}, 90], [{ CARPE_CHAT_WAIT_SECONDS: '90' }, { wait_seconds: 30 }, 30]] as const) {
      const built = buildServer({ config: loadConfig({ CARPE_TEST_BASE_URL: op.base, CARPE_API_KEY: KEY, ...env }) })
      const waits: number[] = []
      const wait0 = built.answers.wait.bind(built.answers)
      built.answers.wait = (a, ms, s) => (waits.push(ms), wait0(a, ms, s))
      const [a, b] = InMemoryTransport.createLinkedPair()
      await built.server.connect(a)
      const client = new Client({ name: 'claude-ai', version: '0' })
      await client.connect(b)
      const r = client.callTool({ name: 'carpe_chat', arguments: { prompt: 'x', model: MODEL, ...args } })
      ;(await op.next()).finish('ok', 1)
      await r
      assert.ok(waits[0] <= wait * 1000 && waits[0] > wait * 1000 - 2000, `${waits[0]} for ${wait} s`)
      await client.close()
    }
  })
})

describe('around an answer', () => {
  let op: ScriptedOperator
  before(async () => {
    op = await startScriptedOperator()
  })
  after(async () => {
    await op.close()
  })

  test('the guard is replaced meanwhile (a new day, remote mode): the cost goes to the one that reserved it', async () => {
    const cfg = loadConfig({ CARPE_TEST_BASE_URL: op.base, CARPE_API_KEY: KEY })
    const client = new CarpeClient(cfg)
    const monday = new SpendGuard(cfg)
    const tuesday = new SpendGuard(cfg)
    let guard = monday
    const answers = new ChatAnswers()
    const tools = textTools({
      client,
      cfg,
      estimator: new Estimator(client),
      get guard() {
        return guard
      },
      media: { allowLocalFiles: false, outputDir: undefined, maxInputBytes: 1 },
      answers,
    })
    const run = (name: string, args: Record<string, unknown>) => tools.find((t) => t.name === name)!.handler(args, {})
    const { job_id } = (await run('carpe_chat', { prompt: 'x', wait_seconds: 0 })).structuredContent as { job_id: string }
    const chat = await op.next()
    guard = tuesday
    const other = tuesday.reserve('carpe_tts', 0.4)
    chat.finish('ok', 30_000)
    await run('carpe_chat_status', { job_id })
    assert.equal(monday.spentUsd, 0.03)
    assert.equal(tuesday.spentUsd, 0)
    assert.equal(tuesday.remainingUsd, 5 - 0.4, 'what others hold on the new one is untouched')
    tuesday.settle(other, undefined)
  })

  test('the local client is closed: the models are stopped and the process ends', async () => {
    const cli = join(dirname(fileURLToPath(import.meta.url)), '..', 'dist', 'cli.js')
    const child = spawn(process.execPath, [cli], { env: { PATH: process.env.PATH, CARPE_TEST_BASE_URL: op.base, CARPE_API_KEY: KEY }, stdio: ['pipe', 'ignore', 'ignore'] })
    const exited = new Promise<void>((r) => child.once('exit', () => r()))
    const say = (m: unknown) => child.stdin.write(`${JSON.stringify({ jsonrpc: '2.0', ...(m as object) })}\n`)
    say({ id: 1, method: 'initialize', params: { protocolVersion: '2025-06-18', capabilities: {}, clientInfo: { name: 'raw', version: '0' } } })
    say({ method: 'notifications/initialized' })
    say({ id: 2, method: 'tools/call', params: { name: 'carpe_chat', arguments: { prompt: 'x' } } })
    const chat = await op.next()
    child.stdin.end()
    await within(chat.closed)
    await within(exited)
  })

  test('memory: an answer in progress does not hold on to its session, nor a finished one to its request', async () => {
    const answers = new ChatAnswers()
    // As a session does: its own client, whose token comes from the session, its own tools, one call.
    const session = async () => {
      const own = { token: 'user-token', transport: {} }
      const cfg = { ...loadConfig({ CARPE_TEST_BASE_URL: op.base, CARPE_MCP_REMOTE: '1' }) }
      const client = new CarpeClient(cfg, undefined, undefined, () => own.token)
      const tools = textTools({ client, cfg, guard: new SpendGuard(cfg), estimator: new Estimator(client), media: { allowLocalFiles: false, outputDir: undefined, maxInputBytes: 1, remote: true, owner: 'ann' }, answers })
      const messages = [{ role: 'user', content: 'x' }]
      const out = await tools.find((t) => t.name === 'carpe_chat')!.handler({ messages, model: MODEL, wait_seconds: 0 }, {})
      return { job_id: (out.structuredContent as any).job_id as string, session: new WeakRef(own), messages: new WeakRef(messages) }
    }
    const s = await session()
    const chat = await op.next()
    assert.equal(chat.headers.authorization, 'Bearer user-token')
    chat.text('Hel')
    assert.ok(await collected(s.session), 'the session is let go while the model writes')
    assert.ok(await collected(s.messages), 'and so are the parsed messages')

    const a = answers.get('ann', s.job_id)!
    const before = new WeakRef(a.progress)
    const stop = new WeakRef(a.stop)
    chat.finish('lo', 10)
    await a.ended
    assert.ok(await collected(before), 'what read the progress is let go at the end')
    assert.ok(await collected(stop), 'and what stopped it')
    assert.deepEqual(a.progress(), { content: 5, reasoning: 0 })
    assert.equal((a.result!.structuredContent as any).content, 'Hello')
  })
})

describe('answers kept', () => {
  const done = (text = 'x'): CallToolResult => ({ content: [{ type: 'text', text }] })
  const LIMITS: AnswerLimits = { runningPerOwner: 2, running: 3, requestBytesPerOwner: 100, requestBytes: 150, held: 1000, bytesPerOwner: 1e6, bytes: 1e6 }

  /** A registry on a clock the test moves, and answers it ends when it likes. */
  function registry(limits: Partial<AnswerLimits> = {}) {
    const clock = { now: 1_000_000 }
    const late: string[] = []
    const answers = new ChatAnswers({ ...LIMITS, ...limits }, (a) => late.push(a.id), () => clock.now)
    const start = (id: string, owner = 'ann', requestBytes = 0) => {
      let end!: (r: CallToolResult) => void
      const result = new Promise<CallToolResult>((r) => (end = r))
      let stopped: AbortSignal | undefined
      let holds!: (n: number) => void
      const a = answers.start({ id, owner, model: 'm', requestBytes, progress: () => ({ content: 0, reasoning: 0 }), work: (signal, h) => ((stopped = signal), (holds = h), result) })
      return { a, stopped: () => stopped?.aborted, holds: (n: number) => holds(n), end: async (text?: string) => (end(done(text)), a.ended) }
    }
    const ids = (owner = 'ann') => answers.list(owner).map((x) => x.id)
    return { clock, late, answers, start, ids }
  }

  test('forgotten when its own call returned it quickly; kept an hour otherwise', async () => {
    const r = registry()
    const quick = r.start('quick')
    r.clock.now += KEEP_AFTER_MS - 1
    await quick.end()
    assert.ok(quick.a.result, 'the call that waits still has it')
    assert.deepEqual(r.ids(), [])

    // A long call: its client may have left without a word.
    const long = r.start('long')
    r.clock.now += KEEP_AFTER_MS
    await long.end()
    const left = r.start('left')
    left.a.left = true
    await left.end()
    assert.deepEqual(r.ids(), ['long', 'left'])
    assert.deepEqual(r.late, ['left'], 'only an answer whose call had returned is reported')

    r.clock.now += ANSWER_TTL_MS - 1
    assert.deepEqual(r.ids(), ['long', 'left'])
    r.clock.now += 1
    assert.deepEqual(r.ids(), [])
    assert.equal(r.answers.get('ann', 'left'), undefined)
  })

  test('one still being written is never dropped by age', () => {
    const r = registry()
    r.start('a')
    r.clock.now += 2 * ANSWER_TTL_MS
    assert.deepEqual(r.ids(), ['a'])
  })

  test('an answer belongs to its owner', async () => {
    const r = registry()
    const x = r.start('x', 'ann')
    assert.equal(r.answers.get('bob', 'x'), undefined)
    assert.deepEqual(r.ids('bob'), [])
    assert.equal(r.answers.get('ann', 'x'), x.a)
  })

  test('too many in progress: refused before anything is sent, per owner and in total', async () => {
    const r = registry()
    const a1 = r.start('a1')
    r.start('a2')
    assert.throws(() => r.start('a3'), (e: any) => e.code === 'TOO_MANY_ANSWERS' && e.notExecuted)
    r.start('b1', 'bob')
    assert.throws(() => r.start('b2', 'bob'), (e: any) => e.code === 'SERVER_BUSY' && e.notExecuted)
    a1.a.left = true
    await a1.end()
    r.start('a3') // a finished one no longer counts
    assert.deepEqual(r.ids(), ['a1', 'a2', 'a3'])
  })

  test('the requests being answered are bounded too: they stay in memory until the end', async () => {
    const u = SMALL_REQUEST_BYTES
    const r = registry({ runningPerOwner: 9, running: 9, requestBytesPerOwner: 10 * u, requestBytes: 15 * u })
    assert.throws(() => r.start('a0', 'ann', 10 * u + 1), (e: any) => e.code === 'REQUEST_TOO_LARGE' && e.notExecuted)
    const a1 = r.start('a1', 'ann', 6 * u)
    assert.throws(() => r.start('a2', 'ann', 4 * u + 1), (e: any) => e.code === 'TOO_MANY_ANSWERS' && e.notExecuted)
    r.start('a2', 'ann', 4 * u)
    assert.throws(() => r.start('b1', 'bob', 5 * u + 1), (e: any) => e.code === 'SERVER_BUSY' && e.notExecuted)
    r.start('b1', 'bob', 5 * u)
    r.start('c1', 'carl', u) // full, but large requests do not shut the others out
    assert.throws(() => r.start('c2', 'carl', u + 1), (e: any) => e.code === 'SERVER_BUSY')
    a1.a.left = true
    await a1.end()
    r.start('a3', 'ann', 5 * u) // a finished one gives its room back
  })

  test('what the answers in progress hold is bounded in total: the one that passes it is cut', async () => {
    const r = registry()
    const x = r.start('x')
    const y = r.start('y', 'bob')
    await pause(0)
    x.holds(600)
    x.holds(700) // what it holds, not what it adds
    y.holds(300)
    assert.throws(() => y.holds(301), (e: any) => e.code === 'SERVER_BUSY' && !e.notExecuted, 'begun, so possibly billed')
    await y.end()
    x.holds(1000)
    await x.end()
    const z = r.start('z')
    await pause(0)
    z.holds(1000) // both gave their room back
  })

  test('nothing is left behind: by a wait that ends first, nor by the work once done', async () => {
    const r = registry()
    const x = r.start('x')
    x.a.left = true
    await r.answers.wait(x.a, 10)
    await r.answers.wait(x.a, 5000, AbortSignal.timeout(10))
    assert.equal(x.a.waiting.size, 0)
    const long = r.answers.wait(x.a, 5000)
    assert.equal(x.a.waiting.size, 1)
    await x.end()
    await within(long, 1000)
    assert.equal(x.a.waiting.size, 0)

    const start = () => {
      const work = async () => done()
      return { a: r.answers.start({ id: 'y', owner: 'ann', model: 'm', requestBytes: 0, progress: () => ({ content: 0, reasoning: 0 }), work }), work: new WeakRef(work) }
    }
    const y = start()
    y.a.left = true
    await y.a.ended
    assert.ok(await collected(y.work))
    assert.equal(r.answers.get('ann', 'y'), y.a)
  })

  test('room is made by the oldest, those already returned first, and never at another owner\'s expense', async () => {
    const size = ENTRY_BYTES + 2 * JSON.stringify(done('y'.repeat(100))).length
    const r = registry({ runningPerOwner: 9, running: 9, bytesPerOwner: 3 * size, bytes: 4 * size })
    const keep = async (id: string, owner?: string) => {
      const x = r.start(id, owner)
      x.a.left = true
      r.clock.now += 1
      await x.end('y'.repeat(100))
      return x.a
    }
    await keep('b1', 'bob')
    await keep('a1')
    const a2 = await keep('a2')
    await keep('a3')
    a2.returned = true
    await keep('a4')
    assert.deepEqual(r.ids(), ['a1', 'a3', 'a4'], 'the one already returned leaves first')
    await keep('a5')
    assert.deepEqual(r.ids(), ['a3', 'a4', 'a5'], 'then the oldest')
    assert.deepEqual(r.ids('bob'), ['b1'], 'ann filling her share leaves bob\'s alone')
    // The total: carl's arrival takes the room of the oldest of all.
    await keep('c1', 'carl')
    assert.deepEqual([r.ids('bob'), r.ids(), r.ids('carl')], [[], ['a3', 'a4', 'a5'], ['c1']])
    // One that does not fit in the share by itself is still handed over.
    const huge = r.start('huge')
    huge.a.left = true
    await huge.end('z'.repeat(5000))
    assert.deepEqual(r.ids(), ['huge'])
  })

  test('an answer its own call returns takes no room from one nobody has read', async () => {
    const size = ENTRY_BYTES + 2 * JSON.stringify(done('y')).length
    const r = registry({ bytesPerOwner: 2 * size, bytes: 9 * size })
    for (const id of ['unread1', 'unread2']) {
      const x = r.start(id)
      x.a.left = true
      await x.end('y')
    }
    const waited = r.start('waited')
    r.clock.now += KEEP_AFTER_MS
    await waited.end('y')
    assert.ok(waited.a.result)
    assert.deepEqual(r.ids(), ['unread1', 'unread2'])
  })

  test('small answers are counted too: an entry has a cost of its own', async () => {
    const r = registry({ bytesPerOwner: 10 * ENTRY_BYTES, bytes: 1e9 })
    for (let i = 0; i < 50; i++) {
      const x = r.start(`a${i}`)
      x.a.left = true
      await x.end('')
    }
    assert.ok(r.ids().length < 10)
  })

  test('closing stops what is in progress', async () => {
    const r = registry()
    const x = r.start('x')
    await pause(0)
    assert.equal(x.stopped(), false)
    r.answers.close()
    assert.equal(x.stopped(), true)
    assert.equal(r.answers.size, 0)
    await x.end()
    assert.equal(r.answers.size, 0)
  })

  test('an error nobody expected is a failed answer: it ends, frees its place, and does not reach the process', async () => {
    const r = registry()
    for (const work of [() => Promise.reject(new Error('a bug')), () => { throw new Error('a bug') }]) {
      const a = r.answers.start({ id: 'x', owner: 'ann', model: 'm', requestBytes: 0, progress: () => ({ content: 0, reasoning: 0 }), work })
      await a.ended
      assert.equal(a.result!.isError, true)
      assert.match(JSON.stringify(a.result), /a bug/)
      assert.deepEqual(r.ids(), [])
    }
  })

  test('a person cancels, a client runs out of time', () => {
    for (const r of ['The user pressed stop', 'AbortError: This operation was aborted', 'user']) assert.equal(cancelledOnPurpose(r), true, r)
    for (const r of ['McpError: MCP error -32001: Request timed out', 'McpError: MCP error -32001: Maximum total timeout exceeded', 'context deadline exceeded', 'Timeout', 'time-out', '', '  ', undefined, new Error('closed')]) {
      assert.equal(cancelledOnPurpose(r), false, String(r))
    }
  })

  test('the silence limit starts again at every sign of life, and ends with the exchange', async () => {
    const q = new SilenceLimit(120)
    for (let i = 0; i < 4; i++) {
      await pause(60)
      q.touch()
    }
    assert.equal(q.signal.aborted, false, '240 ms of life')
    await pause(200)
    assert.equal(q.signal.aborted, true)
    const over = new SilenceLimit(50)
    over.stop()
    over.touch()
    await pause(120)
    assert.equal(over.signal.aborted, false)
  })
})
