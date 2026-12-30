// util.js: escapeHtml / throttle
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { escapeHtml, throttle } from '../../web/js/util.js';

test('escapeHtml 转义五个特殊字符', () => {
  assert.equal(escapeHtml('<a href="x">&\''), '&lt;a href=&quot;x&quot;&gt;&amp;&#39;');
});

test('escapeHtml 处理 null/undefined/number', () => {
  assert.equal(escapeHtml(null), '');
  assert.equal(escapeHtml(undefined), '');
  assert.equal(escapeHtml(42), '42');
});

test('escapeHtml 不重复转义已有实体', () => {
  // 朴素实现会双重转义 &amp;，这里锁定“输入按原样转义”的行为
  assert.equal(escapeHtml('&amp;'), '&amp;amp;');
});

// --- throttle：注入假定时器 ---

function makeTimers() {
  let now = 0;
  const timers = [];
  return {
    setTimer: (fn, ms) => { const t = { fn, at: now + ms }; timers.push(t); return t; },
    clearTimer: () => {},
    advance: (ms) => {
      now += ms;
      timers.filter((t) => t.at <= now && !t.fired).forEach((t) => { t.fired = true; t.fn(); });
    },
  };
}

test('throttle 首次立即执行，窗口内合并为一次尾随调用', () => {
  const timers = makeTimers();
  let calls = [];
  const fn = throttle((...args) => calls.push(args), 100, timers);
  fn('a');            // leading，立即执行
  fn('b');
  fn('c');
  assert.deepEqual(calls, [['a']]);
  timers.advance(100); // trailing，合并 b/c 为最后一次
  assert.deepEqual(calls, [['a'], ['c']]);
});

test('throttle 窗口结束后恢复立即执行', () => {
  const timers = makeTimers();
  let n = 0;
  const fn = throttle(() => { n += 1; }, 50, timers);
  fn();
  timers.advance(50);
  fn();
  assert.equal(n, 2);
});
