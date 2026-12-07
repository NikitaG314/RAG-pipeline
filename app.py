import gradio as gr
from dotenv import load_dotenv

from pro_implementation.answer import answer_question
from pro_implementation.observability import METRICS, get_last_trace

load_dotenv(override=True)


def format_context(context):
    result = "<h2 style='color: #ff7800;'>Relevant Context</h2>\n\n"
    for doc in context:
        result += f"<span style='color: #ff7800;'>Source: {doc.metadata['source']}</span>\n\n"
        result += doc.page_content + "\n\n"
    return result

def message_text(content):
    """Plain text of a message. Gradio 6 passes content as a list of blocks."""
    if isinstance(content, str):
        return content
    if isinstance(content, dict):
        return content.get("text", "")
    if isinstance(content, list):
        return "".join(message_text(part) for part in content)
    return str(content)


def clean_history(history):
    """Keep only role and text: the RAG pipeline expects plain OpenAI-style messages."""
    return [{"role": m["role"], "content": message_text(m["content"])} for m in history]



def chat(history):
    messages = clean_history(history)
    last_message = messages[-1]["content"]
    prior = messages[:-1]
    answer, context = answer_question(last_message, prior)
    messages.append({"role": "assistant", "content": answer})
    return messages, format_context(context)


def format_observability():
    """Render latest query trace and cumulative session metrics as Markdown."""
    trace = get_last_trace()
    snap = METRICS.snapshot()
    lines = ["### Session Metrics"]
    lines.append(
        f"- **Queries:** {snap['total_queries']} | **Errors:** {snap['error_count']} | "
        f"**Rerank Fallbacks:** {snap['rerank_fallback_count']}\n"
        f"- **Latency:** p50 `{snap['latency_p50_ms']:.1f} ms` / p95 `{snap['latency_p95_ms']:.1f} ms`\n"
        f"- **Tokens:** {snap['total_tokens']:,} (`{snap['prompt_tokens']:,}` in / `{snap['completion_tokens']:,}` out) | "
        f"**Est. Cost:** `${snap['total_cost_usd']:.5f}`"
    )
    if trace is not None:
        lines.append(f"\n### Last Trace (`{trace.trace_id}`)")
        lines.append(
            f"- **Status:** `{trace.status}` | **Duration:** `{trace.duration_ms:.1f} ms` | "
            f"**Tokens:** `{trace.total_usage.total_tokens}` | **Cost:** `${trace.total_usage.cost_usd:.5f}`"
        )
        fetch_spans = [s for s in trace.spans if s.name == "rag.fetch_context"]
        if fetch_spans:
            attrs = fetch_spans[-1].attributes
            rewritten = attrs.get("rewritten_query")
            if rewritten:
                lines.append(f"- **Rewritten Query:** `{rewritten}`")
            lines.append(
                f"- **Hybrid:** `{attrs.get('hybrid', False)}` | "
                f"**Candidates -> Final:** `{attrs.get('candidate_count', 0)}` -> `{attrs.get('final_count', 0)}` | "
                f"**Rerank Fallback:** `{attrs.get('rerank_fallback', False)}`"
            )
        if trace.spans:
            lines.append("\n| Stage | Duration (ms) | Tokens | Status |")
            lines.append("|---|---:|---:|---|")
            for span in trace.spans:
                lines.append(
                    f"| `{span.name}` | {span.duration_ms:.1f} | {span.usage.total_tokens} | {span.status} |"
                )
    return "\n".join(lines)


def main():
    def put_message_in_chatbot(message, history):
        return "", history + [{"role": "user", "content": message}]

    theme = gr.themes.Soft(font=["Inter", "system-ui", "sans-serif"])

    with gr.Blocks(title="Insurellm Expert Assistant") as ui:
        gr.Markdown("# 🏢 Insurellm Expert Assistant\nAsk me anything about Insurellm!")

        with gr.Row():
            with gr.Column(scale=1):
                chatbot = gr.Chatbot(label="💬 Conversation", height=600, buttons=["copy"])
                message = gr.Textbox(
                    label="Your Question",
                    placeholder="Ask anything about Insurellm...",
                    show_label=False,
                )

            with gr.Column(scale=1):
                context_markdown = gr.Markdown(
                    label="📚 Retrieved Context",
                    value="*Retrieved context will appear here*",
                    container=True,
                    height=450,
                )
                with gr.Accordion("🔎 Trace & Session Metrics", open=True):
                    observability_markdown = gr.Markdown(
                        value="*Trace telemetry will appear after your first question*"
                    )

        message.submit(
            put_message_in_chatbot, inputs=[message, chatbot], outputs=[message, chatbot]
        ).then(chat, inputs=chatbot, outputs=[chatbot, context_markdown]).then(
            format_observability, outputs=observability_markdown
        )

    ui.launch(inbrowser=True, theme=theme)


if __name__ == "__main__":
    main()
