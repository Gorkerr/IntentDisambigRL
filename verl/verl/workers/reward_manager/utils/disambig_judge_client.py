"""Judge model client via OpenAI-compatible API (vllm serving Qwen2.5-14B-Instruct)."""
import os
import time
import openai


# 环境变量配置
JUDGE_SERVER = os.environ.get("JUDGE_SERVER", "127.0.0.1:8001")
JUDGE_MODEL = os.environ.get("JUDGE_MODEL", "Qwen2.5-14B-Instruct")
# 打印确认
print("JUDGE_SERVER:", JUDGE_SERVER)
print("JUDGE_MODEL:", JUDGE_MODEL)


def request_judge(prompt: str, max_tokens: int = 1024):
    """Call judge model, return response text or empty string on failure."""
    client = openai.Client(base_url=f"http://{JUDGE_SERVER}/v1", api_key="EMPTY")
    for _ in range(3):
        try:
            response = client.chat.completions.create(
                model=JUDGE_MODEL,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.1,
                max_tokens=max_tokens,
            )
            return response.choices[0].message.content.strip()
        except Exception:
            time.sleep(1)
            continue
    return ""
