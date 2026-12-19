"""L1 on the estimate: one LLM call returns the binding (ADR 0002, method 2).

The model gets the estimate, the tree paths and the knowledge base in one request and answers
with the type and object of every work, the order of objects in every section and the
conditions of every object. It draws no edges: `apply()` does.

The parser is lenient and judges nothing: an unknown type or object is kept as written and left
to `apply()` to report; a work the answer leaves out gets no type. Bump PROMPT_VERSION on any
change of the text: it is logged with every run.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from typing import Any

import yaml

from nir_project.baselines.llm import ChatClient, Completion, LLMConfig
from nir_project.methods.task import BindingOutput, BindingTask, Knowledge, binding_dict
from nir_project.project.binding import Binding, WorkBinding
from nir_project.project.estimate import Estimate
from nir_project.verifier.model import Pair

PROMPT_VERSION = "l1-binding-v1"

SYSTEM_PROMPT = """\
Ты инженер-сметчик и технолог строительного производства. Тебе дают смету многообъектного \
проекта (здание из секций, в секции этажи и кровля) и базу знаний: типы работ, параметры \
объектов и технологические правила между типами.

Твоя задача — привязка, а не график. Связи между работами не строй: их построит программа \
по правилам базы. Определи:
1. для каждой работы сметы — её тип из базы знаний (id типа) или null, если ни один тип не \
подходит; в одном объекте каждый тип встречается не больше одного раза;
2. для каждой работы — её объект: узел дерева, который обозначает один этаж одной секции \
или кровлю одной секции (например «Секция 1 / Этаж 2»);
3. для каждой секции — её объекты снизу вверх;
4. для каждого объекта — значения его параметров (true / false).

Сметные названия отличаются от названий типов: сопоставляй по смыслу, учитывай путь работы \
в дереве. Одинаковые названия на разных объектах — это разные работы.
Одна позиция сметы может включать несколько последовательных работ базы знаний. Тогда \
укажи тип той из них, что идёт первой по технологическим правилам базы.

Ответ — только JSON такого вида:
{"works": {"<id работы>": {"type": "<id типа или null>", "object": "<узел объекта>"}},
 "sections": {"<секция>": ["<объект снизу>", "...", "<объект сверху>"]},
 "conditions": {"<объект>": {"<параметр>": true}},
 "unknown_pairs": []}
В unknown_pairs можно перечислить пары работ ["<id>", "<id>"], порядок между которыми ты \
считаешь неустановленным; обычно список пуст.
"""


def render_knowledge(knowledge: Knowledge, *, rules: bool) -> list[str]:
    lines = ["База знаний.", ""]
    for family, title in knowledge.families.items():
        types = [t for t in knowledge.types if t.family == family]
        lines.append(f"Семейство {family} — {title}. Типы работ ({len(types)}):")
        lines.extend(f"- {t.id} [{t.kind or '-'}]: {t.name}" for t in types)
        params = [p for p in knowledge.parameters if p.family == family]
        if params:
            lines.append("Параметры объекта:")
            for p in params:
                switched = ", ".join(p.types) or "—"
                lines.append(f"- {p.name}: {p.description} (включает типы: {switched})")
        lines.append("")
    if rules:
        lines.append("Правила «тип A раньше типа B»:")
        for r in knowledge.rules:
            cond = f", при {r.condition}" if r.condition else ""
            lines.append(f"- {r.id}: {r.src} -> {r.dst} ({r.type}, {r.scope}{cond})")
        lines.append("")
    return lines


def render_user_prompt(task: BindingTask, *, rules: bool = True) -> str:
    lines = render_knowledge(task.knowledge, rules=rules)
    works = task.estimate.works
    lines.append(f"Смета «{task.estimate.name}»: {len(works)} работ, порядок случайный.")
    lines.append("Формат: id | сметное название | путь в дереве.")
    lines.extend(f"- {w.id} | {w.name} | {' / '.join(w.path)}" for w in works)
    lines.append("")
    lines.append("Верни JSON с привязкой.")
    return "\n".join(lines)


def build_messages(task: BindingTask, *, rules: bool = True) -> list[dict[str, str]]:
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": render_user_prompt(task, rules=rules)},
    ]


def _json(text: str) -> Any:
    """The JSON object of an answer; a code fence or text around it is skipped."""
    fenced = re.search(r"```(?:json)?\s*(.*?)```", text, re.DOTALL)
    body = fenced.group(1) if fenced else text
    start, end = body.find("{"), body.rfind("}")
    if start < 0 or end <= start:
        raise ValueError("no JSON object in the answer")
    return json.loads(body[start : end + 1])


def parse_binding(text: str, estimate: Estimate) -> tuple[Binding, tuple[str, ...]]:
    """Read a binding from the model's text. Never raises: problems are listed instead."""
    problems: list[str] = []
    try:
        data = _json(text)
    except ValueError as exc:  # json.JSONDecodeError is a ValueError
        data = {}
        problems.append(f"unreadable answer: {exc}")
    if not isinstance(data, Mapping):
        data, problems = {}, [*problems, "the answer is not a JSON object"]

    raw_works = data.get("works")
    raw_works = raw_works if isinstance(raw_works, Mapping) else {}
    works: dict[str, WorkBinding] = {}
    for w in estimate.works:
        item = raw_works.get(w.id)
        if not isinstance(item, Mapping):
            problems.append(f"{w.id}: no binding in the answer")
            works[w.id] = WorkBinding(None, "")
            continue
        type_ = item.get("type")
        works[w.id] = WorkBinding(
            None if type_ in (None, "", "null") else str(type_), str(item.get("object") or "")
        )
    extra = sorted(set(map(str, raw_works)) - set(works))
    if extra:
        problems.append(f"works not in the estimate: {extra[:5]}")

    sections: dict[str, tuple[str, ...]] = {}
    raw_sections = data.get("sections")
    for s, objs in raw_sections.items() if isinstance(raw_sections, Mapping) else ():
        if isinstance(objs, list):
            sections[str(s)] = tuple(str(o) for o in objs)
        else:
            problems.append(f"section {s}: objects must be a list")

    conditions: dict[str, dict[str, bool]] = {}
    raw_conditions = data.get("conditions")
    for obj, params in raw_conditions.items() if isinstance(raw_conditions, Mapping) else ():
        if not isinstance(params, Mapping):
            problems.append(f"conditions of {obj}: must be a mapping")
            continue
        values = {str(p): v for p, v in params.items() if isinstance(v, bool)}
        if len(values) != len(params):
            problems.append(f"conditions of {obj}: non-boolean values dropped")
        conditions[str(obj)] = values

    unknown: list[Pair] = []
    raw_unknown = data.get("unknown_pairs")
    for pair in raw_unknown if isinstance(raw_unknown, list) else ():
        if isinstance(pair, list) and len(pair) == 2:
            unknown.append((str(pair[0]), str(pair[1])))
        else:
            problems.append(f"unknown pair {pair!r} dropped")

    binding = Binding(works, sections, conditions, tuple(unknown))
    return binding, tuple(problems)


@dataclass(frozen=True)
class L1Result:
    messages: list[dict[str, str]]
    completion: Completion
    binding: Binding
    problems: tuple[str, ...]


class LLMBinding:
    """Method 2 of the ladder: L1, one call. Reads the estimate and the knowledge base."""

    model_family = "llm-binding"

    def __init__(self, cfg: LLMConfig, client: ChatClient, *, include_rules: bool = True) -> None:
        self.cfg = cfg
        self.client = client
        self.include_rules = include_rules
        self.name = cfg.name

    def params(self) -> Mapping[str, Any]:
        return {
            **asdict(self.cfg),
            "prompt_version": PROMPT_VERSION,
            "include_rules": self.include_rules,
        }

    def run(self, task: BindingTask) -> L1Result:
        messages = build_messages(task, rules=self.include_rules)
        completion = self.client.complete(messages)
        binding, problems = parse_binding(completion.text, task.estimate)
        return L1Result(messages, completion, binding, problems)

    def predict(self, task: BindingTask) -> BindingOutput:
        r = self.run(task)
        c = r.completion
        return BindingOutput(
            binding=r.binding,
            cost={
                "prompt_tokens": c.prompt_tokens,
                "completion_tokens": c.completion_tokens,
                "seconds": c.seconds,
                "calls": c.attempts,
                "cut_off": float(c.finish_reason == "length"),
            },
            artifacts={
                "prompt.json": json.dumps(r.messages, ensure_ascii=False, indent=1),
                "raw.txt": c.text,
                "binding.yaml": yaml.safe_dump(
                    binding_dict(r.binding), allow_unicode=True, sort_keys=False
                ),
                "provider.json": json.dumps(
                    {
                        "model": c.model,
                        "response_id": c.response_id,
                        "system_fingerprint": c.system_fingerprint,
                        "finish_reason": c.finish_reason,
                    },
                    ensure_ascii=False,
                ),
            },
            problems=r.problems,
        )
