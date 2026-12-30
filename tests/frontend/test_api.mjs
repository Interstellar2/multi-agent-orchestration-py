// api.js: streamChat（SSE 流 -> 异步生成器），用 undici Response + 注入 fetch 测试
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { streamChat } from '../../web/js/api.js';

function sseResponse(lines) {
  const encoder = new TextEncoder();
  const body = lines.join('\n') + '\n';
  const stream = new ReadableStream({
    start(controller) {
      // 模拟网络分包：一次性给全部（粘包场景由 sse 解析器处理）
      controller.enqueue(encoder.encode(body));
      controller.close();
    },
  });
  return new Response(stream, { status: 200 });
}

test('streamChat 逐条产出事件并按 payload 发请求', async () => {
  const resp = sseResponse([
    'data: {"type":"start","data":{}}',
    '',
    'data: {"type":"chunk","data":{"text":"你好"}}',
    '',
    'data: {"type":"done","data":{}}',
    '',
  ]);
  let seenUrl = null;
  let seenBody = null;
  const fakeFetch = async (url, options) => {
    seenUrl = url;
    seenBody = JSON.parse(options.body);
    return resp;
  };
  const events = [];
  for await (const ev of streamChat('http://x', { query: 'q', mode: 'intent' }, fakeFetch)) {
    events.push(ev);
  }
  assert.equal(seenUrl, 'http://x/api/chat');
  assert.equal(seenBody.query, 'q');
  assert.equal(seenBody.mode, 'intent');
  assert.deepEqual(events.map((e) => e.type), ['start', 'chunk', 'done']);
  assert.equal(events[1].data.text, '你好');
});

test('非 2xx 抛出后端 detail', async () => {
  const resp = new Response(JSON.stringify({ detail: 'Unknown mode: bogus' }), { status: 400 });
  const fakeFetch = async () => resp;
  await assert.rejects(
    async () => {
      for await (const _ of streamChat('http://x', { query: 'q', mode: 'bogus' }, fakeFetch)) { /* drain */ }
    },
    /Unknown mode: bogus/,
  );
});
