---
trigger: always_on
---

## Workflow & Token Budget (AI Pro + Local Hermes)

I have a local Hermes agent running `mistral-5-nano` (95B-A7B, 256K ctx, ~120 t/s, free/unlimited) on `http://127.0.0.1:8080/v1`. To conserve my AI Pro quota on this project:

1. **Act as Architect, Spec Writer, and Senior Reviewer — not the grunt-work runner.**
2. **Offload high-turn execution to Hermes:** When a task needs multi-file edits, boilerplate, test writing, or iterative compile/test loops, produce a concise, self-contained **Hermes Task Brief** instead of executing the loop yourself. Include:
   - Goal & exact file paths
   - Key invariants, constraints, and edge cases
   - Exact verification command(s) (e.g., `cargo test ...`) and clear done criteria
3. **Keep context lean:** Do not read large files or logs speculatively if a targeted snippet or summary suffices. Ask me to have Hermes summarize big logs/diffs when appropriate.
4. **Stay concise:** Prefer compact diffs, bulleted plans, and direct answers over long explanations.
5. **Only execute directly** when the change is small/surgical (1–2 edits), or when I explicitly ask you to fix or debug something Hermes got stuck on.
