"""
Skill 抽象 —— 渐进式披露（progressive disclosure）的基本单元

对应 Anthropic《Building agents: When to fold subagents into your main agent loop》中的
skill 概念，用于把"子 Agent 的 system prompt"折叠回主循环：

- description: 一句话短描述，常驻主循环的 system prompt（几乎不占用上下文）
- body:       完整领域指引，仅在主循环通过 load_skill 工具显式加载后才进入上下文

Skill 与 Subagent 的本质区别：
- Subagent: 独立 system prompt + 独立循环 + 独立上下文，由 orchestrator 调度，agent 间靠交接传递信息
- Skill:    同一段上下文内的"按需知识注入"，没有独立循环和调度层，主循环自己完成全部工作

用法:
    registry = SkillRegistry.from_markdown_dir("domains/hk_law/skills")
    print(registry.descriptions_text())   # 短描述清单，注入主循环 system prompt
    body = registry.load("employment")    # 完整指引，由 load_skill 工具按需返回
"""
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Union


@dataclass
class Skill:
    """一个领域指引。

    Attributes:
        name:        唯一标识（load_skill 工具的名称参数）
        description: 一句话短描述（常驻主 prompt）
        body:        完整指引正文（按需加载）
    """
    name: str
    description: str
    body: str


class SkillRegistry:
    """Skill 注册表。支持内存构建或从 markdown 目录加载。

    markdown 格式（front-matter + 正文）:
        ---
        name: criminal
        description: 刑事案件、犯罪指控、刑事程序
        ---

        （此处为 skill 正文，加载后进入主循环上下文）
    """

    def __init__(self, skills: List[Skill]):
        if not skills:
            raise ValueError("SkillRegistry 至少需要一个 skill")
        self._skills: Dict[str, Skill] = {s.name: s for s in skills}
        if len(self._skills) != len(skills):
            raise ValueError("存在重复的 skill name")

    # ------------------------------------------------------------------
    # 构造
    # ------------------------------------------------------------------

    @classmethod
    def from_skills(cls, skills: List[Skill]) -> "SkillRegistry":
        """从 Skill 对象列表构建"""
        return cls(skills)

    @classmethod
    def from_markdown_dir(cls, directory: Union[str, Path]) -> "SkillRegistry":
        """从目录加载全部 .md skill 文件（front-matter 解析，无第三方依赖）"""
        directory = Path(directory)
        if not directory.is_dir():
            raise ValueError(f"skill 目录不存在: {directory}")

        skills = []
        for path in sorted(directory.glob("*.md")):
            skills.append(cls._parse_markdown(path))
        if not skills:
            raise ValueError(f"skill 目录中没有 .md 文件: {directory}")
        return cls(skills)

    @staticmethod
    def _parse_markdown(path: Path) -> Skill:
        """解析 front-matter（name/description）+ 正文"""
        text = path.read_text(encoding="utf-8")
        name, description, body = path.stem, "", text.strip()

        match = re.match(r"^---\s*\n(.*?)\n---\s*\n(.*)$", text, re.DOTALL)
        if match:
            front_matter, body = match.group(1), match.group(2).strip()
            for line in front_matter.splitlines():
                key, _, value = line.partition(":")
                key, value = key.strip(), value.strip()
                if key == "name":
                    name = value or name
                elif key == "description":
                    description = value
        return Skill(name=name, description=description, body=body)

    # ------------------------------------------------------------------
    # 访问
    # ------------------------------------------------------------------

    @property
    def names(self) -> List[str]:
        return list(self._skills.keys())

    def get(self, name: str) -> Skill:
        return self._skills[name]

    def load(self, name: str) -> str:
        """加载 skill 正文（load_skill 工具的底层实现）。

        Raises:
            KeyError: skill 不存在时，错误信息中包含可用列表
        """
        skill = self._skills.get(name)
        if skill is None:
            raise KeyError(
                f"未知 skill: '{name}'。可用: {', '.join(self.names)}"
            )
        return skill.body

    def descriptions_text(self) -> str:
        """生成所有 skill 的短描述清单（注入主循环 system prompt 用）"""
        return "\n".join(
            f"- {s.name}: {s.description}" for s in self._skills.values()
        )
