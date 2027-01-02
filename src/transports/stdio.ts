import { StdioServerTransport } from '@modelcontextprotocol/sdk/server/stdio.js'
import { buildServer } from '../server.js'

export async function runStdio(): Promise<void> {
  const { server, client, answers } = buildServer({ allowLocalFiles: true })
  // The client is gone: nobody will read the answers in progress, so stop paying for them.
  process.stdin.once('close', () => answers.close())
  await server.connect(new StdioServerTransport())
  // stderr only: stdout carries the protocol.
  console.error(`[carpe-mcp] ready on stdio — payment mode: ${client.mode}`)
}
