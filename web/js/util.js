// 通用工具：HTML 转义（含属性场景）与节流
// 注意：任何用户输入/后端字段进入 innerHTML 或 HTML 属性前必须先过 escapeHtml。

export function escapeHtml(text) {
  return String(text ?? '').replace(/[&<>"']/g, (c) => ({
    '&': '&amp;',
    '<': '&lt;',
    '>': '&gt;',
    '"': '&quot;',
    "'": '&#39;',
  }[c]));
}

/**
 * 节流：首次调用立即执行（leading），窗口内的后续调用合并为窗口结束时一次（trailing）。
 * 定时器可注入以便测试。
 */
export function throttle(fn, waitMs, { setTimer = setTimeout, clearTimer = clearTimeout } = {}) {
  let timer = null;
  let pending = false;
  let lastArgs = null;

  const fire = () => {
    timer = null;
    if (pending) {
      pending = false;
      fn(...lastArgs);
    }
  };

  return (...args) => {
    lastArgs = args;
    if (timer === null) {
      fn(...args);
      timer = setTimer(fire, waitMs);
    } else {
      pending = true;
    }
  };
}
