// events.js: 事件类型契约 + 标签渲染
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { EVENT_TYPES, eventTagHtml, renderEventTags } from '../../web/js/events.js';

test('EVENT_TYPES 覆盖全部后端事件', () => {
  for (const t of ['start', 'intent', 'semantic', 'fastpath', 'retrieval',
    'tool_call', 'tool_result', 'single_loop', 'single_loop_result',
    'chunk', 'done', 'error']) {
    assert.ok(Object.values(EVENT_TYPES).includes(t), `缺少 ${t}`);
  }
});

test('intent 标签带置信度，缺省不显示', () => {
  assert.match(eventTagHtml({ type: 'intent', data: { domain: 'employment', confidence: 0.92 } }), /employment \(92%\)/);
  assert.match(eventTagHtml({ type: 'intent', data: { domain: 'employment' } }), /employment/);
  assert.doesNotMatch(eventTagHtml({ type: 'intent', data: { domain: 'employment' } }), /%/);
});

test('各类型渲染文案', () => {
  assert.match(eventTagHtml({ type: 'semantic', data: { intent: '法律咨询' } }), /语义: 法律咨询/);
  assert.match(eventTagHtml({ type: 'retrieval', data: { count: 5 } }), /检索 5 条/);
  assert.match(eventTagHtml({ type: 'tool_call', data: { tool: 'load_skill' } }), /工具: load_skill/);
  assert.match(eventTagHtml({ type: 'fastpath', data: { domain: 'civil' } }), /FastPath: civil/);
  assert.match(eventTagHtml({ type: 'done', data: {} }), /完成/);
  assert.match(eventTagHtml({ type: 'error', data: { error: 'x'.repeat(100) } }), /错误: x{60}<\/span>/);
});

test('single_loop_result 显示法域与 skills', () => {
  const html = eventTagHtml({ type: 'single_loop_result', data: { domains: ['employment'], skills_loaded: ['employment'] } });
  assert.match(html, /法域: employment \| skills: employment/);
});

test('未知类型回退为类型名', () => {
  assert.match(eventTagHtml({ type: 'weird', data: {} }), />weird</);
});

test('缺失 type 回退 start，缺失 data 不抛错', () => {
  assert.match(eventTagHtml({}), /start/);
  assert.match(eventTagHtml({ type: 'done' }), /完成/);
});

test('renderEventTags 拼接多个标签', () => {
  const html = renderEventTags([{ type: 'done', data: {} }, { type: 'done', data: {} }]);
  assert.equal((html.match(/event-done/g) || []).length, 2);
});
