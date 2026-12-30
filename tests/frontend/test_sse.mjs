// sse.js: 增量解析（半包/粘包）
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { createSseParser } from '../../web/js/sse.js';

function collect() {
  const events = [];
  return { events, parser: createSseParser((e) => events.push(e)) };
}

test('单包完整事件', () => {
  const { events, parser } = collect();
  parser.feed('data: {"type":"done","data":{}}\n\n');
  assert.equal(events.length, 1);
  assert.equal(events[0].type, 'done');
});

test('半包：事件被切断跨两次 feed', () => {
  const { events, parser } = collect();
  parser.feed('data: {"type":"chunk","dat');
  assert.equal(events.length, 0);
  parser.feed('a":{"text":"你好"}}\n\n');
  assert.equal(events.length, 1);
  assert.equal(events[0].data.text, '你好');
});

test('粘包：多个事件在同一包', () => {
  const { events, parser } = collect();
  parser.feed(
    'data: {"type":"start","data":{}}\n\ndata: {"type":"retrieval","data":{"count":3}}\n\n',
  );
  assert.deepEqual(events.map((e) => e.type), ['start', 'retrieval']);
});

test('忽略非 data 行与坏 JSON，不中断流', () => {
  const { events, parser } = collect();
  parser.feed(': keep-alive\nevent: message\ndata: {bad json}\ndata: {"type":"done","data":{}}\n\n');
  assert.deepEqual(events.map((e) => e.type), ['done']);
});

test('end 清空缓冲，残留半包被丢弃', () => {
  const { events, parser } = collect();
  parser.feed('data: {"type":"done"');
  parser.end();
  parser.feed('data: {"type":"done","data":{}}\n\n');
  assert.equal(events.length, 1);
});
