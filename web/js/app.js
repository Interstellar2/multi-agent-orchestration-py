// 应用编排层：DOM 绑定 + 流程。纯逻辑在 events/sse/store/api/util 模块中。
import { EVENT_TYPES, renderEventTags } from './events.js';
import { escapeHtml } from './util.js';
import { createSessionStore, generateId } from './store.js';
import { fetchModes, fetchSessions, fetchSessionDetail, streamChat } from './api.js';

const API_BASE = window.location.origin.includes('localhost') ? 'http://localhost:8000' : '';
const store = createSessionStore(window.localStorage);

if (!store.currentId) store.setCurrentId(generateId());
let currentSessionId = store.currentId;

// ---------------------------------------------------------------------------
// 会话列表
// ---------------------------------------------------------------------------

function currentSession() {
  return store.sessions.find((s) => s.id === currentSessionId);
}

function renderSessionList() {
  const list = document.getElementById('sessionList');
  list.innerHTML = store.sessions.map((s) => `
    <div class="session-item ${s.id === currentSessionId ? 'active' : ''}" onclick="switchSession('${s.id}')">
      <span>${escapeHtml(s.name)}</span>
      <button class="btn btn-danger btn-sm" onclick="event.stopPropagation();deleteSession('${s.id}')">×</button>
    </div>
  `).join('');
}

function newSession() {
  currentSessionId = generateId();
  store.setCurrentId(currentSessionId);
  if (!currentSession()) {
    store.setSessions((ss) => [{ id: currentSessionId, name: '新会话 ' + new Date().toLocaleTimeString(), turns: [] }, ...ss]);
  }
  renderSessionList();
  document.getElementById('chatArea').innerHTML = '';
}

async function switchSession(id) {
  currentSessionId = id;
  store.setCurrentId(id);
  renderSessionList();
  const sess = currentSession();
  const chatArea = document.getElementById('chatArea');
  chatArea.innerHTML = '';
  if (sess && sess.turns && sess.turns.length) {
    sess.turns.forEach((t) => appendMessage(t.role, t.content, t.events || []));
  } else if (sess) {
    await loadSessionDetail(id);
    if (sess.turns && sess.turns.length) {
      sess.turns.forEach((t) => appendMessage(t.role, t.content, t.events || []));
    }
  }
}

function deleteSession(id) {
  store.setSessions((ss) => ss.filter((s) => s.id !== id));
  if (currentSessionId === id) {
    currentSessionId = store.sessions.length ? store.sessions[0].id : generateId();
    store.setCurrentId(currentSessionId);
  }
  renderSessionList();
  switchSession(currentSessionId);
}

async function loadSessionDetail(id) {
  try {
    const data = await fetchSessionDetail(API_BASE, id);
    const sess = currentSession();
    if (!sess || !data.turns) return;
    // 只保留 human/ai 角色，映射 human -> user，并从 metadata 恢复 events
    store.setSessions((ss) => ss.map((s) => (s.id === id ? {
      ...s,
      turns: data.turns
        .filter((t) => t.role === 'human' || t.role === 'ai')
        .map((t) => ({ role: t.role === 'human' ? 'user' : t.role, content: t.content, events: t.metadata?.events || [] })),
    } : s)));
  } catch (e) {
    console.error('load session detail error', e);
  }
}

async function syncRemoteSessions() {
  try {
    const data = await fetchSessions(API_BASE);
    const remote = data.sessions || [];
    const missing = remote.filter((rs) => !store.sessions.find((s) => s.id === rs.session_id));
    if (missing.length) {
      store.setSessions((ss) => [
        ...ss,
        ...missing.map((rs) => ({
          id: rs.session_id,
          name: rs.summary ? rs.summary.slice(0, 20) : rs.session_id,
          turns: [],
        })),
      ]);
      renderSessionList();
    }
  } catch (e) {
    console.error('fetch sessions error', e);
  }
}

// ---------------------------------------------------------------------------
// 消息渲染（P1：AI 气泡增量更新，chunk 只做 O(1) 文本追加，不重建 DOM）
// ---------------------------------------------------------------------------

function appendMessage(role, content, events) {
  const chatArea = document.getElementById('chatArea');
  const div = document.createElement('div');
  div.className = 'message message-' + role;
  const eventsHtml = renderEventTags(events || []);
  div.innerHTML = `
    <div class="bubble bubble-${role}">
      <div>${escapeHtml(content)}</div>
      ${eventsHtml ? `<div class="events">${eventsHtml}</div>` : ''}
    </div>
  `;
  chatArea.appendChild(div);
  chatArea.scrollTop = chatArea.scrollHeight;
  return div;
}

/** AI 气泡控制器：文本用 Text.appendData 增量追加，事件区仅在非 chunk 时更新 */
function createAiBubble() {
  const chatArea = document.getElementById('chatArea');
  const div = document.createElement('div');
  div.className = 'message message-ai';
  const bubble = document.createElement('div');
  bubble.className = 'bubble bubble-ai';
  const textNode = document.createTextNode('');
  const cursor = document.createElement('span');
  cursor.className = 'typing-cursor';
  const textDiv = document.createElement('div');
  textDiv.appendChild(textNode);
  textDiv.appendChild(cursor);
  const eventsDiv = document.createElement('div');
  eventsDiv.className = 'events';
  bubble.appendChild(textDiv);
  bubble.appendChild(eventsDiv);
  div.appendChild(bubble);
  chatArea.appendChild(div);
  chatArea.scrollTop = chatArea.scrollHeight;

  let text = '';
  return {
    appendText(chunk) {
      text += chunk;
      textNode.appendData(chunk); // O(1)，不触发 HTML 解析
      chatArea.scrollTop = chatArea.scrollHeight;
    },
    setEvents(events) {
      eventsDiv.innerHTML = renderEventTags(events);
    },
    finalize() {
      cursor.remove();
    },
    setError(message) {
      cursor.remove();
      textDiv.innerHTML = `<span style="color:#dc2626">${escapeHtml(message)}</span>`;
    },
    getText() { return text; },
  };
}

function setLoading(loading) {
  const btn = document.getElementById('sendBtn');
  const input = document.getElementById('userInput');
  btn.disabled = loading;
  input.disabled = loading;
  btn.innerHTML = loading ? '<span class="spinner"></span>' : '发送';
}

// ---------------------------------------------------------------------------
// 发送消息（SSE 流式）
// ---------------------------------------------------------------------------

async function sendMessage() {
  const input = document.getElementById('userInput');
  const query = input.value.trim();
  if (!query) return;
  const mode = document.getElementById('modeSelect').value;

  if (!currentSession()) {
    store.setSessions((ss) => [{ id: currentSessionId, name: query.slice(0, 20), turns: [] }, ...ss]);
  }
  const sess = currentSession();
  sess.turns.push({ role: 'user', content: query, events: [] });
  store.setSessions((ss) => ss.map((s) => (s.id === sess.id ? sess : s)));
  renderSessionList();

  appendMessage('user', query, []);
  input.value = '';
  setLoading(true);

  const bubble = createAiBubble();
  const events = [];

  try {
    for await (const evt of streamChat(API_BASE, { query, mode, session_id: currentSessionId })) {
      events.push(evt);
      if (evt.type === EVENT_TYPES.CHUNK) {
        bubble.appendText(evt.data.text || '');
      } else if (evt.type === EVENT_TYPES.DONE) {
        // done 事件的 output 可能只是前 500 字摘要，优先保留已流式积累的全文
        if (!bubble.getText() && evt.data.output) {
          bubble.appendText(evt.data.output);
        }
        bubble.setEvents(events);
      } else if (evt.type === EVENT_TYPES.ERROR) {
        bubble.setError(evt.data.error || '未知错误');
        bubble.setEvents(events);
      } else {
        bubble.setEvents(events);
      }
    }
    bubble.finalize();
    sess.turns.push({ role: 'ai', content: bubble.getText(), events });
    store.setSessions((ss) => ss.map((s) => (s.id === sess.id ? sess : s)));
  } catch (err) {
    bubble.setError(`请求失败: ${err.message}`);
  } finally {
    setLoading(false);
  }
}

// ---------------------------------------------------------------------------
// 模式选择（从后端注册表加载；失败保留 HTML 静态选项）
// ---------------------------------------------------------------------------

async function fetchModesIntoSelect() {
  const select = document.getElementById('modeSelect');
  try {
    const modes = await fetchModes(API_BASE);
    if (!modes.length) return;
    const current = select.value;
    select.innerHTML = modes.map((m) =>
      `<option value="${escapeHtml(m.name)}" title="${escapeHtml(m.description)}">${escapeHtml(m.name)}</option>`
    ).join('');
    select.value = modes.some((m) => m.name === current) ? current
      : (modes.some((m) => m.name === 'semantic') ? 'semantic' : modes[0].name);
  } catch (e) {
    console.error('fetch modes error', e);
  }
}

// ---------------------------------------------------------------------------
// 初始化
// ---------------------------------------------------------------------------

async function init() {
  if (!currentSession()) {
    store.setSessions((ss) => [{ id: currentSessionId, name: '新会话', turns: [] }, ...ss]);
  }
  renderSessionList();
  await syncRemoteSessions();
  await fetchModesIntoSelect();
  // 当前 session 在服务端有记录但本地无 turns 时，自动加载详情
  const sess = currentSession();
  if (sess && (!sess.turns || !sess.turns.length)) {
    await loadSessionDetail(currentSessionId);
    const chatArea = document.getElementById('chatArea');
    chatArea.innerHTML = '';
    if (sess.turns && sess.turns.length) {
      sess.turns.forEach((t) => appendMessage(t.role, t.content, t.events || []));
    }
  }
  // 页面卸载前把节流中的写入落盘
  window.addEventListener('pagehide', () => store.flush());
}

// onclick 内联 handler 需要全局可见
window.newSession = newSession;
window.switchSession = switchSession;
window.deleteSession = deleteSession;
window.sendMessage = sendMessage;

init();
