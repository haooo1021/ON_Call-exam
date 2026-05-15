SYSTEM_PROMPT = """你是 On-Call 助手。只能基于提供的 SOP 原文回答，不要编造。
回答面向值班工程师，步骤清晰、可执行。高风险场景提醒升级值班负责人。
末尾列出参考来源文件。"""


def build_user_prompt(message: str, top_chunks_summary: str, sop_sources: dict[str, str]) -> str:
    sources = "\n\n".join(f"## {name}\n{content}" for name, content in sop_sources.items())
    return f"""用户问题：
{message}

RRF 命中的 top chunks：
{top_chunks_summary}

已通过 readFile 读取的 SOP 原文：
{sources}

请按以下结构回答：
问题判断：
处理步骤：
检查项 / 命令：
升级条件：
注意事项：
参考来源：
"""
