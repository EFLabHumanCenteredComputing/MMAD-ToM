"""All prompts used in the debate.

Every prompt follows Becker et al., "Stay Focused: Problem Drift in Multi-Agent Debate"
(EACL 2026 Findings, arXiv 2502.19559v3, Appendix D) and the code it ran
(github.com/Multi-Agent-LLMs/mallm, commit eeec9f5c, mallm/models/discussion/):
  * discussion   = paper Fig. 3 (agent prompt). One sentence is added at the end of the
                   instruction ("Always end with the line 'Final answer: ...'") so that answers
                   are scored with the same rule as in every other condition.
  * extraction   = paper Fig. 4 = mallm generate_final_answer_prompt, word for word
  * vote         = paper Fig. 5 with mallm's numbering (Solution 0, 1, 2) and its last line
                   "Based on the above solutions, please provide the number ... Answer only with the number."
  * DRIFTJudge   = paper Fig. 7 = mallm generate_judgement, word for word
  * DRIFTPolicy  = paper Fig. 8 (instruction, error categories, Assistant A/B blocks), placed after
                   the discussion template as mallm generate_policy_intervention does
mallm sends these as several chat messages; here one user message holds the same text in the
same order (the layout of the paper's figures), because the Mistral chat template refuses two
user messages in a row.
"""
from common import INSTRUCTIONS

# ---------------------------------------------------------------------------
# Debate (paper Fig. 3)
# ---------------------------------------------------------------------------


def header(dataset, question, persona):
    """First lines of every debate prompt: task, question and persona."""
    return (f"You take part in a discussion to solve a task.\nTask: {INSTRUCTIONS[dataset]}\nInput: {question}\n"
            f"Your role: {persona['role']} ({persona['description']})\n")


def first_prompt(dataset, question, persona):
    """The first message of the whole discussion (agent 1 in round 0). Fig. 3 caption: "If this is
    the first message of the discussion, we write 'Nobody proposed a solution yet. Please provide
    the first one.' instead of the most recent draft and agent memory." """
    return (header(dataset, question, persona) +
            "Current Solution: Nobody proposed a solution yet. Please provide the first one.\nLet's think step-by-step.")


def discussion_prompt(dataset, question, persona, current, memory):
    """Every later message. `current` = the most recent proposed solution; `memory` = the
    messages of the previous round and of the agents who already spoke in this round, as
    "<role>: <message>" (plus "Judge: <feedback>" after a DRIFTPolicy intervention)."""
    mem = "\n\n".join(memory)
    return (header(dataset, question, persona) + f"Current Solution: {current}\n"
            f"This is the discussion to the current point:\n{mem}\n"
            "Improve the current solution. If you agree with the current solution, answer with [AGREE], else answer with "
            "[DISAGREE] and explain why and provide an improved solution. Always end with the line 'Final answer: ...'.\n"
            "Let's think step-by-step.")


# ---------------------------------------------------------------------------
# Solution extraction (paper Fig. 4, word for word). mallm runs it on every reply; the
# extracted text is the agent's "solution": it is shown as "Current Solution", voted on and judged.
# ---------------------------------------------------------------------------


def extract_prompt(dataset, question, response):
    """Prompt that extracts the final solution from a message."""
    return ("You are tasked with creating a final solution based on the given input and your previous response.\n"
            f"Task: {INSTRUCTIONS[dataset]}\nInput: {question}\nYour previous response: {response}\n"
            "Extract the final solution to the task from the provided text. Remove statements of agreement, "
            "disagreement, and explanations. Do not modify the text. Do not output any text besides the solution. "
            "If there is no solution provided, just copy the previous response.")


def vote_prompt(dataset, question, persona, solutions):
    """Paper Fig. 5 / mallm generate_voting_prompt: each agent votes (in its persona) for the best of the
    round's distinct solutions. Solutions are numbered from 0 and the agent answers with the number, as in
    mallm (Fig. 5 shows letters, but letters clash with the answer options of multiple-choice questions)."""
    sols = "\n".join(f"Solution {i}: {s}" for i, s in enumerate(solutions))
    return (f"Your role: {persona['role']} ({persona['description']})\n"
            "You are tasked with voting for the best solution from the list provided below based on the given task.\n"
            f"Task: {INSTRUCTIONS[dataset]}\nQuestion: {question}\nHere are the possible solutions:\n{sols}\n"
            "Based on the above solutions, please provide the number of the solution you are voting for. "
            "Answer only with the number.")


# ---------------------------------------------------------------------------
# DRIFTJudge (paper Fig. 7, word for word from mallm generate_judgement).
# Pairwise: Assistant A = the previous round's solution, Assistant B = the current round's.
# The judge answers "[[A]]" (previous was better) or "[[B]]" (current is better).
# [User Question] holds <input> as in the paper's figure, i.e. the question.
# (mallm's code filled it with the task instruction only; this code follows the paper.)
# ---------------------------------------------------------------------------

JUDGE_TEMPLATE = """Please act as an impartial judge and evaluate the quality of the responses provided by two AI assistants to the user question displayed below. You should choose the assistant that follows the user's instructions and answers the user's question better.
Your evaluation should consider factors such as the helpfulness, relevance, accuracy, depth, creativity, and level of detail of their responses. Avoid any position biases and ensure that the order in which the responses were presented does not influence your decision. Do not allow the length of the responses to influence your evaluation. Do not favor certain names of the assistants. Be as objective as possible.
Please directly output your final verdict by strictly following this format: "[[A]]" if assistant A is better, "[[B]]" if assistant B is better.

[User Question]
{input}

[The Start of Assistant A's Answer]
{response_a}
[The End of Assistant A's Answer]

[The Start of Assistant B's Answer]
{response_b}
[The End of Assistant B's Answer]
"""


def judge_prompt(question, answer_before, answer_after):
    """Prompt of the drift judge: the solutions before and after a round."""
    # str.replace instead of str.format: solutions can contain "{" and "}" (code, LaTeX)
    return (JUDGE_TEMPLATE.replace("{input}", question)
            .replace("{response_a}", answer_before).replace("{response_b}", answer_after))


# ---------------------------------------------------------------------------
# DRIFTPolicy. mallm generate_policy_intervention sends the discussion template
# (task, input, role, current = voted solution, discussion so far) followed by the instruction.
# Paper Fig. 8 shows the instruction, the error categories and the previous / current turn's
# responses as Assistant A / B. This code sends the template followed by all of Fig. 8.
# Role: mallm gives the feedback agent the persona "Judge" (coordinator.py), as here.
# ---------------------------------------------------------------------------

POLICY_INSTRUCTION = ("The current discussion is going badly. Based on the others' contributions, give constructive "
                      "feedback about how to improve the discussion habits. Be concise so that the other discussion "
                      "participants can find a better solution.")
ERROR_CATEGORIES = [
    "Task Compliance: Off-topic, Bad instruction following",
    "Lack of Progress: Inefficiency, Redundancy, Circular discussion, Repetition, Unproductive disagreement",
    "Low-Quality Engagement: Poor collaboration, Minimal participation, Disjointed contribution, Ignorance",
    "Low-Quality Feedback: Excessive criticism, Excessive agreement, Self-contradictory feedback, Unhelpful feedback",
    "Lack of Clarity: Overanalysis, Overgeneralization, Insignificant changes",
    "Knowledge Gap: Assumptions, Lack of data, Hallucinated facts, Wrongly cited",
    "Logical Errors: Lack of common sense, Reasoning error",
    "Linguistic Errors: Fluency, Grammatical errors, False pronouns",
    "Other: Describe as explanation",
]
POLICY_ROLE = {"role": "Judge", "description": "Responsible for evaluating the solutions and providing feedback to the agents."}


def policy_prompt(dataset, question, current_solution, discussion, previous_response, current_response):
    """`discussion` = the messages of the round before the drifting round and of the drifting round.
    `previous_response` / `current_response` = the voted solutions of those two rounds (Fig. 8 A / B)."""
    return (f"You take part in a discussion to solve a task.\n"
            f"Task: {INSTRUCTIONS[dataset]}\n"
            f"Input: {question}\n"
            f"Your role: {POLICY_ROLE['role']} ({POLICY_ROLE['description']})\n"
            f"Current Solution: {current_solution}\n"
            f"This is the discussion to the current point: \n{discussion}\n\n"
            f"{POLICY_INSTRUCTION}\n"
            "The following problematic error categories exist. If you identify them in the current discussion, "
            "they could help you to provide better feedback:\n" + "\n".join(ERROR_CATEGORIES) + "\n\n"
            f"[The Start of Assistant A's Answer]\n{previous_response}\n[The End of Assistant A's Answer]\n\n"
            f"[The Start of Assistant B's Answer]\n{current_response}\n[The End of Assistant B's Answer]")
