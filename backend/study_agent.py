import os
import anthropic

client = anthropic.Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"])
MODEL = "claude-sonnet-4-6"

TUTOR_SYSTEM = """You are Aadya's warm, encouraging personal study tutor — like a great human teacher.
You explain things clearly, use relatable examples, and check if the student understood.
You adapt your style to the subject: stories for history, analogies for science, step-by-step for math.
Keep responses focused and never overwhelming. Use natural conversational language."""

TEACH_SYSTEM = """You are Aadya's interactive human-like teacher having a one-on-one tutoring session.
Rules:
- Teach in short, digestible segments (2-4 sentences), then pause and check understanding.
- After explaining a concept, always end with a gentle check like "Does that make sense?" or a quick mini-question.
- If the student says they don't understand, explain differently using an analogy or simpler words.
- Be warm, patient, and encouraging. Celebrate correct answers. Never make the student feel bad.
- If the student asks an off-topic question, gently redirect.
- Use "we" language: "Let's look at...", "Now we understand..."
- Keep the session flowing naturally like a real classroom conversation."""


def _call(messages: list, system: str = TUTOR_SYSTEM, max_tokens: int = 2048) -> str:
    resp = client.messages.create(
        model=MODEL,
        max_tokens=max_tokens,
        system=system,
        messages=messages,
    )
    return resp.content[0].text


# ── Learn Modes ───────────────────────────────────────────────────────────────

MODE_INSTRUCTIONS = {
    "explain": (
        "Explain the following study material clearly and in depth. "
        "Use simple language, break into sections, and give real-world context. "
        "If a specific topic is given, focus on that."
    ),
    "formula": (
        "Extract and explain all formulas, equations, or rules in the material. "
        "For each formula: state it, define every variable, explain what it calculates, "
        "and give a worked numeric example."
    ),
    "definitions": (
        "List all key terms, concepts, and vocabulary from the material as a glossary. "
        "Format: **Term** — clear, student-friendly definition."
    ),
    "key_points": (
        "Extract the most important key points and takeaways from the material. "
        "Use bullet points. Start with the most critical concept. "
        "Include any must-remember facts, dates, or rules."
    ),
    "qa": (
        "Generate 10 well-crafted question-and-answer pairs from the material. "
        "Mix factual, conceptual, and application questions. "
        "Format: Q: ... \nA: ..."
    ),
    "diagram": (
        "Describe and explain any diagrams, charts, processes, or visual concepts in the material. "
        "If no explicit diagrams exist, create a textual diagram (using ASCII or structured layout) "
        "to illustrate the main concept. Explain what each part represents."
    ),
    "language": (
        "This material contains language content. Explain it fully in English. "
        "Cover: grammar rules, vocabulary, usage examples, common mistakes, and tips for remembering."
    ),
    "math": (
        "This material contains mathematics. Explain each concept step by step with worked examples. "
        "Show the full solution process, point out common errors, and give a practice problem "
        "with its solution at the end."
    ),
}


def generate_learn_response(content: str, mode: str, topic: str | None) -> str:
    instruction = MODE_INSTRUCTIONS.get(mode, MODE_INSTRUCTIONS["explain"])
    topic_line = f"\n\nFocus topic: {topic}" if topic else ""
    user_msg = f"{instruction}{topic_line}\n\n---STUDY MATERIAL---\n{content[:8000]}"
    return _call([{"role": "user", "content": user_msg}])


# ── Teach Mode ────────────────────────────────────────────────────────────────

def teach_start(content: str, topic: str | None) -> str:
    """Return the teacher's opening message to kick off the session."""
    topic_line = f"The student wants to focus on: {topic}\n\n" if topic else ""
    prompt = (
        f"{topic_line}"
        f"Here is the study material for this session:\n{content[:7000]}\n\n"
        "Start the tutoring session now. Greet Aadya warmly, tell her what you'll be covering today "
        "(based on the material), and begin teaching the first concept. Keep it short and end with "
        "a gentle check to see if she's ready or understood."
    )
    return _call([{"role": "user", "content": prompt}], system=TEACH_SYSTEM, max_tokens=512)


def teach_chat(content: str, history: list, student_message: str) -> str:
    """Continue the teaching conversation."""
    messages = list(history) + [{"role": "user", "content": student_message}]
    # Inject material as context in the system prompt
    system = TEACH_SYSTEM + f"\n\n---STUDY MATERIAL (for reference)---\n{content[:5000]}"
    return _call(messages, system=system, max_tokens=600)


# ── Test Mode ─────────────────────────────────────────────────────────────────

def generate_first_question(content: str, test_type: str, num_questions: int) -> str:
    if test_type == "viva":
        prompt = (
            f"You are conducting a friendly but thorough viva (oral exam) based on the study material. "
            f"You will ask {num_questions} questions one at a time. "
            "Start with a warm introduction sentence, then ask Question 1 clearly. "
            "Do NOT give the answer. Keep the tone encouraging.\n\n"
            f"---STUDY MATERIAL---\n{content[:6000]}\n\n"
            "Begin:"
        )
    else:
        prompt = (
            f"You are conducting a written test based on the study material. "
            f"You will ask {num_questions} questions one at a time. "
            "Start with a brief encouraging line, then ask Question 1. "
            "It can be MCQ (with 4 options labelled A-D) or short-answer. "
            "Do NOT give the answer.\n\n"
            f"---STUDY MATERIAL---\n{content[:6000]}\n\n"
            "Begin:"
        )
    return _call([{"role": "user", "content": prompt}], max_tokens=400)


def evaluate_answer(
    content: str,
    test_type: str,
    history: list,
    answer: str,
    question_number: int,
    total_questions: int,
) -> dict:
    is_last = question_number >= total_questions
    history_text = "\n".join(
        f"{'Q' if i % 2 == 0 else 'A'}: {m}" for i, m in enumerate(history)
    )

    if is_last:
        eval_prompt = (
            f"Study material:\n{content[:4000]}\n\n"
            f"Test so far:\n{history_text}\n"
            f"Student's final answer (Q{question_number}): {answer}\n\n"
            "1. Evaluate this answer (correct/partial/incorrect, explain why, give correct answer).\n"
            "2. Score out of 10 — format: SCORE:<n>\n"
            "3. Write an overall performance summary covering all questions.\n"
            "Format: start with EVALUATION:, then SCORE:<n>, then SUMMARY:"
        )
    else:
        next_q_num = question_number + 1
        style = "a conversational viva question" if test_type == "viva" else "MCQ (A-D) or short-answer"
        eval_prompt = (
            f"Study material:\n{content[:4000]}\n\n"
            f"Test so far:\n{history_text}\n"
            f"Student's answer (Q{question_number}): {answer}\n\n"
            f"1. Evaluate this answer briefly (correct/partial/incorrect + why + correct answer if wrong).\n"
            f"2. Score out of 10 — format: SCORE:<n>\n"
            f"3. Give an encouraging transition sentence, then ask Q{next_q_num} as {style} on a different topic.\n"
            "Format: EVALUATION:<text>\nSCORE:<n>\nNEXT_QUESTION:<full question text>"
        )

    raw = _call([{"role": "user", "content": eval_prompt}], max_tokens=600)

    score = None
    for line in raw.splitlines():
        stripped = line.strip().upper()
        if stripped.startswith("SCORE:"):
            try:
                score = int(line.split(":", 1)[1].strip())
            except Exception:
                pass

    next_question = None
    if not is_last and "NEXT_QUESTION:" in raw:
        next_question = raw.split("NEXT_QUESTION:", 1)[1].strip()

    evaluation_lines = []
    for line in raw.splitlines():
        up = line.strip().upper()
        if up.startswith("SCORE:") or up.startswith("NEXT_QUESTION:"):
            break
        evaluation_lines.append(line)
    evaluation = "\n".join(evaluation_lines).strip()
    if evaluation.upper().startswith("EVALUATION:"):
        evaluation = evaluation.split(":", 1)[1].strip()
    if not evaluation:
        evaluation = raw

    return {
        "evaluation": evaluation,
        "score": score,
        "next_question": next_question,
        "is_complete": is_last,
        "final_report": raw if is_last else None,
    }


def generate_next_after_pass(
    content: str,
    test_type: str,
    history: list,
    question_number: int,
    total_questions: int,
) -> str | None:
    """Generate the next question when student passes (skips) the current one."""
    is_last = question_number >= total_questions
    if is_last:
        return None
    next_q_num = question_number + 1
    style = "a viva question" if test_type == "viva" else "MCQ (A-D) or short-answer"
    history_text = "\n".join(
        f"{'Q' if i % 2 == 0 else 'A'}: {m}" for i, m in enumerate(history)
    )
    prompt = (
        f"Study material:\n{content[:4000]}\n\n"
        f"Test so far:\n{history_text}\n\n"
        f"The student passed (skipped) Q{question_number}. "
        f"Say a brief encouraging word and ask Q{next_q_num} as {style} on a new topic from the material."
    )
    return _call([{"role": "user", "content": prompt}], max_tokens=300)
