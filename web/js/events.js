// 后端 ChatEvent 契约：事件类型常量 + 标签渲染（前后端唯一映射点）
// 后端事件结构: { type: string, data: object }，见 api/routers/chat.py 文档字符串

export const EVENT_TYPES = Object.freeze({
  START: 'start',
  INTENT: 'intent',
  SEMANTIC: 'semantic',
  FASTPATH: 'fastpath',
  RETRIEVAL: 'retrieval',
  TOOL_CALL: 'tool_call',
  TOOL_RESULT: 'tool_result',
  SINGLE_LOOP: 'single_loop',
  SINGLE_LOOP_RESULT: 'single_loop_result',
  CHUNK: 'chunk',
  DONE: 'done',
  ERROR: 'error',
});

/** 单个事件 -> HTML 标签；未知类型回退为类型名本身 */
export function eventTagHtml(e) {
  const type = e.type || EVENT_TYPES.START;
  const d = e.data || {};
  let text = type;
  if (type === EVENT_TYPES.INTENT) {
    text = `意图: ${d.domain}${d.confidence != null ? ` (${(d.confidence * 100).toFixed(0)}%)` : ''}`;
  }
  if (type === EVENT_TYPES.SEMANTIC) text = `语义: ${d.intent}`;
  if (type === EVENT_TYPES.FASTPATH) text = `FastPath: ${d.domain || ''}`;
  if (type === EVENT_TYPES.RETRIEVAL) text = `检索 ${d.count ?? 0} 条`;
  if (type === EVENT_TYPES.TOOL_CALL) text = `工具: ${d.tool}`;
  if (type === EVENT_TYPES.TOOL_RESULT) text = `结果: ${d.tool}`;
  if (type === EVENT_TYPES.SINGLE_LOOP) text = '单循环模式';
  if (type === EVENT_TYPES.SINGLE_LOOP_RESULT) {
    text = `法域: ${(d.domains || []).join(',') || '未检索'} | skills: ${(d.skills_loaded || []).join(',') || '无'}`;
  }
  if (type === EVENT_TYPES.DONE) text = '完成';
  if (type === EVENT_TYPES.ERROR) text = `错误: ${(d.error || '').slice(0, 60)}`;
  return `<span class="event-tag event-${type}">${text}</span>`;
}

export function renderEventTags(events) {
  return (events || []).map(eventTagHtml).join('');
}
