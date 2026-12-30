// API 封装：所有后端请求的入参/出参集中点
import { createSseParser } from './sse.js';

async function fetchJson(url, options) {
  const resp = await fetch(url, options);
  if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
  return resp.json();
}

export const fetchModes = (base) => fetchJson(`${base}/api/modes`);
export const fetchSessions = (base) => fetchJson(`${base}/api/sessions`);
export const fetchSessionDetail = (base, id) => fetchJson(`${base}/api/sessions/${id}`);

/**
 * 流式聊天：异步生成器，逐条 yield SSE 事件对象。
 * fetchImpl 可注入以便测试。非 2xx 时抛出带后端 detail 的错误。
 */
export async function* streamChat(base, payload, fetchImpl = fetch) {
  const resp = await fetchImpl(`${base}/api/chat`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  });
  if (!resp.ok) {
    let detail = '';
    try {
      detail = (await resp.json()).detail || '';
    } catch (e) { /* ignore */ }
    throw new Error(detail || `HTTP ${resp.status}`);
  }

  const reader = resp.body.getReader();
  const decoder = new TextDecoder();
  const pending = [];
  const parser = createSseParser((ev) => pending.push(ev));

  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    parser.feed(decoder.decode(value, { stream: true }));
    while (pending.length) yield pending.shift();
  }
  parser.end();
  while (pending.length) yield pending.shift();
}
