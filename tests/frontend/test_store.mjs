// store.js: 会话持久化 + 节流写
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { createSessionStore } from '../../web/js/store.js';

function memoryStorage() {
  const map = new Map();
  return {
    getItem: (k) => (map.has(k) ? map.get(k) : null),
    setItem: (k, v) => map.set(k, String(v)),
    removeItem: (k) => map.delete(k),
    _map: map,
  };
}

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

test('初始状态从 storage 恢复', () => {
  const storage = memoryStorage();
  storage.setItem('sessions', JSON.stringify([{ id: 's1', name: '旧会话', turns: [] }]));
  storage.setItem('current_session_id', 's1');
  const store = createSessionStore(storage);
  assert.equal(store.sessions.length, 1);
  assert.equal(store.currentId, 's1');
});

test('setSessions 函数式更新并在节流窗口后落盘', async () => {
  const storage = memoryStorage();
  const store = createSessionStore(storage, { throttleMs: 20 });
  store.setSessions((ss) => [...ss, { id: 's2', name: '新', turns: [] }]);
  // 节流窗口内未写盘（leading 立即写一次，尾随合并）
  store.setSessions((ss) => [...ss, { id: 's3', name: '又一个', turns: [] }]);
  await sleep(50);
  const persisted = JSON.parse(storage.getItem('sessions'));
  assert.equal(persisted.length, 2);
});

test('flush 立即落盘', () => {
  const storage = memoryStorage();
  const store = createSessionStore(storage, { throttleMs: 10_000 });
  store.setSessions([{ id: 's9', name: 'x', turns: [] }]);
  store.flush();
  assert.equal(JSON.parse(storage.getItem('sessions'))[0].id, 's9');
});

test('setCurrentId 即时持久化', () => {
  const storage = memoryStorage();
  const store = createSessionStore(storage);
  store.setCurrentId('sess-abc');
  assert.equal(storage.getItem('current_session_id'), 'sess-abc');
});

test('损坏的 JSON 回退为空数组', () => {
  const storage = memoryStorage();
  storage.setItem('sessions', '{not json');
  const store = createSessionStore(storage);
  assert.deepEqual(store.sessions, []);
});
