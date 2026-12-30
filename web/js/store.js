// 会话状态 + localStorage 持久化（节流写，见 P2）
// storage 可注入（浏览器传 window.localStorage，测试传内存实现），无 DOM 依赖。

import { throttle } from './util.js';

const SESSIONS_KEY = 'sessions';
const CURRENT_KEY = 'current_session_id';

export function generateId() {
  return 'sess-' + Math.random().toString(36).slice(2, 10);
}

export function createSessionStore(storage, { throttleMs = 300 } = {}) {
  const load = () => {
    try {
      return JSON.parse(storage.getItem(SESSIONS_KEY) || '[]');
    } catch (e) {
      return [];
    }
  };

  let sessions = load();
  let currentId = storage.getItem(CURRENT_KEY) || null;

  const persistSessions = throttle(() => {
    try {
      storage.setItem(SESSIONS_KEY, JSON.stringify(sessions));
    } catch (e) {
      console.error('persist sessions failed', e); // 配额满等情况不能影响主流程
    }
  }, throttleMs);

  const persistCurrent = () => storage.setItem(CURRENT_KEY, currentId);

  return {
    get sessions() { return sessions; },
    get currentId() { return currentId; },
    setSessions(next) {
      sessions = typeof next === 'function' ? next(sessions) : next;
      persistSessions();
    },
    setCurrentId(id) {
      currentId = id;
      persistCurrent();
    },
    /** 立即落盘（页面隐藏/卸载前调用） */
    flush() {
      try {
        storage.setItem(SESSIONS_KEY, JSON.stringify(sessions));
      } catch (e) { /* ignore */ }
    },
  };
}
