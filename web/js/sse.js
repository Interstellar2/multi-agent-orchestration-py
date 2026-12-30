// SSE 字节流增量解析：处理半包（行被切断）与粘包（多事件同包），逐事件回调。
// 服务端每条事件为单行 `data: <json>`（sse_starlette 输出），空行分隔。

export function createSseParser(onEvent) {
  let buffer = '';

  const feed = (text) => {
    buffer += text;
    const lines = buffer.split('\n');
    buffer = lines.pop(); // 最后一个可能是不完整的半包，保留到下次 feed
    for (const line of lines) {
      if (!line.startsWith('data:')) continue;
      const jsonStr = line.slice(5).trim();
      if (!jsonStr) continue;
      try {
        onEvent(JSON.parse(jsonStr));
      } catch (e) {
        // 坏行不中断流
      }
    }
  };

  const end = () => {
    buffer = '';
  };

  return { feed, end };
}
