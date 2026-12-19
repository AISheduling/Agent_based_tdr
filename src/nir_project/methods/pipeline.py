"""Methods 3 and 4 of: the pipeline and the agent with a formal check.

Pipeline (method 3); every step is one LLM call:

1. structure: the model gets every work of the estimate (id, estimate name, tree path) with no
   knowledge base and says the object of every work, as L1 does, and how the objects stand in
   each section, from the bottom up;
2. objects: for every object the model gets its works and the knowledge base and says the type
   of every work and the conditions of the object.

The structure call answers only the objects of works, an object call sees one object: the answers
stay short, and the knowledge base never meets the whole estimate in one request.

Agent (method 4): the pipeline, then up to `max_rounds` rounds of a check without the reference.
`apply()` with the agent's own binding reports formal problems (two works of one type on an
object, a type the object's conditions rule out, families mixed on an object, an object in no
section or in two, a cycle) and lists the works the technology adds. Structure problems and works
with no object redo the structure call, with the works of the objects concerned, their objects and
types; objects with problems, and in the first round objects with added works, are asked
again with their previous answer, the problems and the added works. An added work may be right:
acceptance, control and works priced inside another estimate item are often missing from an
estimate, and the prompt says so. The agent stops when a round finds nothing to fix or changes
nothing, or after `max_rounds`, and returns the binding with the fewest problems by its own check,
the later one on a tie: a fix that breaks more than it mends is not kept. The reference is never
seen.

The parsers are lenient like the one of L1: what cannot be read is listed in `problems` and left
to `apply()`. Bump the versions on any change of the prompts: they are logged with every run.
"""

from __future__ import annotations

import json
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from typing import Any

import yaml

from nir_project.baselines.llm import ChatClient, Completion, LLMConfig
from nir_project.methods.llm_binding import _json as read_json
from nir_project.methods.llm_binding import render_knowledge
from nir_project.methods.task import BindingOutput, BindingTask, binding_dict
from nir_project.project.binding import (
    ADDED_PREFIX,
    AddedWork,
    Applied,
    Binding,
    WorkBinding,
    apply,
)
from nir_project.project.estimate import PATH_SEP, EstimateWork
from nir_project.project.rules import RuleBase
from nir_project.verifier.checks import Issue

PIPELINE_VERSION = "pipeline-v1"
AGENT_VERSION = "agent-v1"

# problems that come from the structure: the object of a work, the objects of sections
STRUCTURE_CODES = frozenset(
    {"object_without_section", "duplicate_object", "mixed_families", "cycle"}
)
CODE_TEXT = {
    "duplicate_type": "две работы одного типа на одном объекте",
    "type_not_in_instance": "такой тип не бывает на объекте при указанных условиях",
    "unknown_type": "такого типа нет в базе знаний",
    "mixed_families": "на объекте типы разных семейств",
    "unknown_parameter": "у семейства объекта нет такого параметра",
    "object_without_section": "объект не входит ни в одну секцию",
    "duplicate_object": "объект указан в двух секциях",
    "cycle": "по привязке получается цикл",
}

STRUCTURE_SYSTEM = """\
Ты инженер-сметчик и технолог строительного производства. Тебе дают смету многообъектного \
проекта (здание из секций, в секции этажи и кровля): работы с путями в дереве детализации.

Определи:
1. для каждой работы — её объект: узел дерева, который обозначает один этаж одной секции \
или кровлю одной секции (например «Секция 1 / Этаж 2»);
2. для каждой секции — её объекты снизу вверх.

Типы работ на этом шаге не нужны.

Ответ — только JSON такого вида:
{"works": {"<id работы>": "<объект>"},
 "sections": {"<секция>": ["<объект снизу>", "...", "<объект сверху>"]}}
"""

OBJECT_SYSTEM = """\
Ты инженер-сметчик и технолог строительного производства. Тебе дают работы одного объекта \
многообъектного проекта (один этаж одной секции или кровля одной секции) и базу знаний: типы \
работ, параметры объектов и технологические правила между типами.

Твоя задача — привязка, а не график. Определи:
1. для каждой работы — её тип из базы знаний (id типа) или null, если ни один тип не \
подходит; на объекте каждый тип встречается не больше одного раза;
2. значения параметров объекта (true / false).

Сметные названия отличаются от названий типов: сопоставляй по смыслу, учитывай путь работы \
в дереве. Часть работ, которые требует технология (приёмки, контроль, шаги, учтённые в другой \
позиции сметы), в смете может не быть: их добавит программа. Не приписывай работе тип только \
ради того, чтобы были все типы.
Одна позиция сметы может включать несколько последовательных работ базы знаний. Тогда \
укажи тип той из них, что идёт первой по технологическим правилам базы.

Ответ — только JSON такого вида:
{"works": {"<id работы>": "<id типа или null>"}, "conditions": {"<параметр>": true}}
"""


# --- prompts --------------------------------------------------------------------------------------


def _node(work: EstimateWork) -> str:
    """The tree node a work hangs on: its full path."""
    return PATH_SEP.join(work.path)


def structure_messages(task: BindingTask) -> list[dict[str, str]]:
    works = task.estimate.works
    lines = [f"Смета «{task.estimate.name}»: {len(works)} работ, порядок случайный."]
    lines.append("Формат: id | сметное название | путь в дереве.")
    lines.extend(f"- {w.id} | {w.name} | {_node(w)}" for w in works)
    lines += ["", "Верни JSON с объектами работ и объектами секций."]
    return [
        {"role": "system", "content": STRUCTURE_SYSTEM},
        {"role": "user", "content": "\n".join(lines)},
    ]


def object_messages(
    task: BindingTask, obj: str, works: Sequence[EstimateWork], *, rules: bool
) -> list[dict[str, str]]:
    lines = render_knowledge(task.knowledge, rules=rules)
    lines.append(f"Объект «{obj}»: {len(works)} работ, порядок случайный.")
    lines.append("Формат: id | сметное название | путь в дереве.")
    lines.extend(f"- {w.id} | {w.name} | {_node(w)}" for w in works)
    lines += ["", "Верни JSON с типами работ и параметрами объекта."]
    return [
        {"role": "system", "content": OBJECT_SYSTEM},
        {"role": "user", "content": "\n".join(lines)},
    ]


def _issue_lines(issues: Sequence[Issue]) -> list[str]:
    return [f"- {CODE_TEXT.get(i.code, i.code)} ({i.subject}): {i.message}" for i in issues]


def _added_lines(added: Sequence[AddedWork]) -> list[str]:
    lines = []
    for a in added:
        around = []
        if a.after:
            around.append("после " + ", ".join(a.after))
        if a.before:
            around.append("перед " + ", ".join(a.before))
        where = f" ({'; '.join(around)})" if around else ""
        lines.append(f"- {a.type} — {a.name}{where}")
    return lines


def revise_object_messages(
    task: BindingTask,
    obj: str,
    works: Sequence[EstimateWork],
    previous: str,
    issues: Sequence[Issue],
    added: Sequence[AddedWork],
    *,
    rules: bool,
) -> list[dict[str, str]]:
    messages = object_messages(task, obj, works, rules=rules)
    lines = [messages[1]["content"], "", "Твой прежний ответ:", previous.strip(), ""]
    if issues:
        lines.append("Проверка программы (без эталона) нашла на этом объекте:")
        lines += [*_issue_lines(issues), ""]
    if added:
        lines.append(
            "Программа добавила по технологии работы, которым в твоём ответе не нашлось "
            "строки сметы:"
        )
        lines += _added_lines(added)
        lines.append(
            "Это может быть верно: часть работ в смете не записана. Но если одна из строк "
            "объекта на самом деле такая работа, исправь её тип."
        )
        lines.append("")
    lines.append("Верни исправленный JSON того же вида для всех работ объекта.")
    messages[1] = {"role": "user", "content": "\n".join(lines)}
    return messages


def revise_structure_messages(
    task: BindingTask, previous: str, issues: Sequence[Issue], works: Sequence[str] = ()
) -> list[dict[str, str]]:
    """`works`: lines on the works of the objects concerned, with their objects and types."""
    messages = structure_messages(task)
    lines = [messages[1]["content"], "", "Твой прежний ответ:", previous.strip(), ""]
    lines.append("Проверка программы (без эталона) нашла:")
    lines += [*_issue_lines(issues), ""]
    if works:
        lines.append("Работы этих объектов: объект по твоему ответу и тип по ответу о типах.")
        lines += [*works, ""]
    lines.append("Верни исправленный JSON того же вида для всех работ.")
    messages[1] = {"role": "user", "content": "\n".join(lines)}
    return messages


# --- parsers --------------------------------------------------------------------------------------


def _load(text: str, problems: list[str], what: str) -> Mapping[str, Any]:
    try:
        data = read_json(text)
    except ValueError as exc:  # json.JSONDecodeError is a ValueError
        problems.append(f"{what}: unreadable answer: {exc}")
        return {}
    if not isinstance(data, Mapping):
        problems.append(f"{what}: the answer is not a JSON object")
        return {}
    return data


def parse_structure(
    text: str, works: Sequence[EstimateWork]
) -> tuple[dict[str, str], dict[str, tuple[str, ...]], list[str]]:
    """Objects of works and objects of sections. Never raises."""
    problems: list[str] = []
    data = _load(text, problems, "structure")
    raw_works = data.get("works")
    raw_works = raw_works if isinstance(raw_works, Mapping) else {}
    objects: dict[str, str] = {}
    for w in works:
        obj = raw_works.get(w.id)
        if isinstance(obj, Mapping):  # {"object": ...} is read too
            obj = obj.get("object")
        if isinstance(obj, str) and obj:
            objects[w.id] = obj
        else:
            problems.append(f"structure: no object for {w.id}")
    sections: dict[str, tuple[str, ...]] = {}
    raw_sections = data.get("sections")
    for s, objs in raw_sections.items() if isinstance(raw_sections, Mapping) else ():
        if isinstance(objs, list):
            sections[str(s)] = tuple(str(o) for o in objs)
        else:
            problems.append(f"structure: section {s}: objects must be a list")
    return objects, sections, problems


def parse_object(
    text: str, obj: str, works: Sequence[EstimateWork]
) -> tuple[dict[str, str | None], dict[str, bool], list[str]]:
    """Types of the object's works and its conditions. Never raises."""
    problems: list[str] = []
    data = _load(text, problems, obj)
    raw_works = data.get("works")
    raw_works = raw_works if isinstance(raw_works, Mapping) else {}
    types: dict[str, str | None] = {}
    for w in works:
        value = raw_works.get(w.id)
        if isinstance(value, Mapping):  # {"type": ...} is read too
            value = value.get("type")
        if value in (None, "", "null"):
            if w.id not in raw_works:
                problems.append(f"{obj}: {w.id}: no type in the answer")
            types[w.id] = None
        else:
            types[w.id] = str(value)
    conditions: dict[str, bool] = {}
    raw_conditions = data.get("conditions")
    for p, v in raw_conditions.items() if isinstance(raw_conditions, Mapping) else ():
        if isinstance(v, bool):
            conditions[str(p)] = v
        else:
            problems.append(f"{obj}: condition {p}: not true or false")
    return types, conditions, problems


# --- the pipeline ---------------------------------------------------------------------------------


@dataclass
class _Call:
    step: str  # structure, object, revise-structure, revise-object
    target: str  # the object, or "" for the structure
    round: int
    messages: list[dict[str, str]]
    completion: Completion


@dataclass
class _State:
    """What the method knows so far; the binding is built from it."""

    objects_of: dict[str, str] = field(default_factory=dict)  # work -> object
    sections: dict[str, tuple[str, ...]] = field(default_factory=dict)
    types: dict[str, str | None] = field(default_factory=dict)  # work -> type
    conditions: dict[str, dict[str, bool]] = field(default_factory=dict)  # object -> params
    structure_answer: str = ""
    object_answers: dict[str, str] = field(default_factory=dict)  # object -> last answer

    def objects(self, task: BindingTask) -> dict[str, list[EstimateWork]]:
        """Works of every object; works with no object are left out."""
        out: dict[str, list[EstimateWork]] = defaultdict(list)
        for w in task.estimate.works:
            obj = self.objects_of.get(w.id)
            if obj:
                out[obj].append(w)
        return dict(out)

    def binding(self, task: BindingTask) -> Binding:
        works = {
            w.id: WorkBinding(self.types.get(w.id), self.objects_of.get(w.id, ""))
            for w in task.estimate.works
        }
        return Binding(works, dict(self.sections), {o: dict(p) for o, p in self.conditions.items()})


class PipelineBinding:
    """Method 3: the structure first, then every object in its own call."""

    model_family = "pipeline"
    version = PIPELINE_VERSION

    def __init__(self, cfg: LLMConfig, client: ChatClient, *, include_rules: bool = True) -> None:
        self.cfg = cfg
        self.client = client
        self.include_rules = include_rules
        self.name = self.model_family

    def params(self) -> Mapping[str, Any]:
        return {
            **asdict(self.cfg),
            "prompt_version": self.version,
            "include_rules": self.include_rules,
        }

    # one call, logged
    def _ask(
        self, calls: list[_Call], step: str, target: str, rnd: int, messages: list[dict[str, str]]
    ) -> str:
        completion = self.client.complete(messages)
        calls.append(_Call(step, target, rnd, messages, completion))
        return completion.text

    def _structure(
        self,
        task: BindingTask,
        state: _State,
        calls: list[_Call],
        problems: list[str],
        rnd: int,
        messages: list[dict[str, str]],
    ) -> None:
        text = self._ask(calls, "structure" if rnd == 0 else "revise-structure", "", rnd, messages)
        objects, sections, found = parse_structure(text, task.estimate.works)
        state.objects_of, state.sections, state.structure_answer = objects, sections, text
        problems.extend(found)

    def _object(
        self,
        task: BindingTask,
        state: _State,
        calls: list[_Call],
        problems: list[str],
        rnd: int,
        obj: str,
        works: Sequence[EstimateWork],
        messages: list[dict[str, str]],
    ) -> None:
        step = "object" if rnd == 0 else "revise-object"
        text = self._ask(calls, step, obj, rnd, messages)
        types, conditions, found = parse_object(text, obj, works)
        state.types.update(types)
        state.conditions[obj] = conditions
        state.object_answers[obj] = text
        problems.extend(found)

    def _first(self, task: BindingTask, calls: list[_Call], problems: list[str]) -> _State:
        state = _State()
        self._structure(task, state, calls, problems, 0, structure_messages(task))
        for obj, works in state.objects(task).items():
            messages = object_messages(task, obj, works, rules=self.include_rules)
            self._object(task, state, calls, problems, 0, obj, works, messages)
        return state

    def predict(self, task: BindingTask) -> BindingOutput:
        calls: list[_Call] = []
        problems: list[str] = []
        state = self._first(task, calls, problems)
        return self._output(state.binding(task), calls, problems, {})

    def _output(
        self,
        binding: Binding,
        calls: Sequence[_Call],
        problems: Sequence[str],
        extra: Mapping[str, str],
    ) -> BindingOutput:
        cs = [c.completion for c in calls]
        log = [
            {
                "step": c.step,
                "target": c.target,
                "round": c.round,
                "finish_reason": c.completion.finish_reason,
                "prompt_tokens": c.completion.prompt_tokens,
                "completion_tokens": c.completion.completion_tokens,
                "messages": c.messages,
                "raw": c.completion.text,
            }
            for c in calls
        ]
        last = cs[-1] if cs else None
        return BindingOutput(
            binding=binding,
            cost={
                "prompt_tokens": float(sum(c.prompt_tokens for c in cs)),
                "completion_tokens": float(sum(c.completion_tokens for c in cs)),
                "seconds": sum(c.seconds for c in cs),
                "calls": float(sum(c.attempts for c in cs)),
                "cut_off": float(any(c.finish_reason == "length" for c in cs)),
            },
            artifacts={
                "calls.json": json.dumps(log, ensure_ascii=False, indent=1),
                "binding.yaml": yaml.safe_dump(
                    binding_dict(binding), allow_unicode=True, sort_keys=False
                ),
                "provider.json": json.dumps(
                    {
                        "model": last.model if last else "",
                        "system_fingerprints": sorted({c.system_fingerprint for c in cs}),
                        "response_ids": [c.response_id for c in cs],
                    },
                    ensure_ascii=False,
                ),
                **extra,
            },
            problems=tuple(problems),
        )


# --- the agent ------------------------------------------------------------------------------------


def _object_of(subject: str, binding: Binding) -> str | None:
    """The object an issue of `apply()` is about: a work, an added work or an object itself."""
    if subject in binding.works:
        return binding.works[subject].object or None
    if subject.startswith(ADDED_PREFIX):
        return subject[len(ADDED_PREFIX) :].rsplit("/", 1)[0]
    objects = {b.object for b in binding.works.values()}
    return subject if subject in objects else None


def concerned_works(task: BindingTask, binding: Binding, issues: Sequence[Issue]) -> list[str]:
    """Lines on the works of the objects that structure problems name, and on works with no
    object: what the model needs to move a single work to another object."""
    concerned = {o for i in issues if (o := _object_of(i.subject, binding))}
    lines = []
    for w in task.estimate.works:
        b = binding.works.get(w.id)
        if b is not None and (b.object in concerned or not b.object):
            obj = b.object or "не указан"
            lines.append(
                f"- {w.id} | {w.name} | {_node(w)} | объект: {obj} | тип: {b.type or 'нет'}"
            )
    return lines


@dataclass(frozen=True)
class Findings:
    """What a check of the agent's binding finds, without the reference."""

    structure: tuple[Issue, ...]  # problems of the structure step
    by_object: Mapping[str, tuple[Issue, ...]]  # problems of the object steps
    added: Mapping[str, tuple[AddedWork, ...]]  # works the technology adds, by object
    unplaced: tuple[str, ...]  # works that got no object


def count_errors(found: Findings) -> int:
    """How many problems the agent's own check found: errors and works with no object."""
    return (
        sum(len(i) for i in found.by_object.values()) + len(found.structure) + len(found.unplaced)
    )


def check(applied: Applied, binding: Binding) -> Findings:
    structure: list[Issue] = []
    by_object: dict[str, list[Issue]] = defaultdict(list)
    for issue in applied.report.errors:
        if issue.code in STRUCTURE_CODES:
            structure.append(issue)
        obj = _object_of(issue.subject, binding)
        if issue.code not in ("object_without_section", "duplicate_object") and obj:
            by_object[obj].append(issue)
    added: dict[str, list[AddedWork]] = defaultdict(list)
    for a in applied.added:
        added[a.object].append(a)
    unplaced = tuple(w for w, b in binding.works.items() if not b.object)
    return Findings(
        tuple(structure),
        {o: tuple(i) for o, i in by_object.items()},
        {o: tuple(a) for o, a in added.items()},
        unplaced,
    )


class AgentBinding(PipelineBinding):
    """Method 4: the pipeline with a formal check of its own binding and fixes."""

    model_family = "agent"
    version = AGENT_VERSION

    def __init__(
        self,
        cfg: LLMConfig,
        client: ChatClient,
        rules: RuleBase,
        *,
        include_rules: bool = True,
        max_rounds: int = 3,
    ) -> None:
        super().__init__(cfg, client, include_rules=include_rules)
        self.rules = rules
        self.max_rounds = max_rounds

    def params(self) -> Mapping[str, Any]:
        return {**super().params(), "max_rounds": self.max_rounds}

    def predict(self, task: BindingTask) -> BindingOutput:
        calls: list[_Call] = []
        problems: list[str] = []
        state = self._first(task, calls, problems)
        binding = state.binding(task)
        rounds: list[dict[str, Any]] = []
        # the binding with the fewest problems by the agent's own check; on a tie the later one
        best: tuple[Binding, int, int | str] | None = None
        for rnd in range(1, self.max_rounds + 1):
            found = check(apply(self.rules, binding), binding)
            if best is None or count_errors(found) <= best[1]:
                best = (binding, count_errors(found), rnd)
            redo_structure = bool(found.structure or found.unplaced)
            targets = set(found.by_object)
            if rnd == 1:
                targets |= set(found.added)
            rounds.append(
                {
                    "round": rnd,
                    "errors": count_errors(found),
                    "structure": [f"{i.code}: {i.subject}" for i in found.structure],
                    "objects": sorted(targets),
                    "added": sum(len(a) for a in found.added.values()),
                }
            )
            if not redo_structure and not targets:
                break
            if redo_structure:
                before = state.objects(task)
                issues = list(found.structure) + [
                    Issue("error", "object_without_section", "the work got no object", w)
                    for w in found.unplaced
                ]
                works_lines = concerned_works(task, binding, issues)
                messages = revise_structure_messages(
                    task, state.structure_answer, issues, works_lines
                )
                self._structure(task, state, calls, problems, rnd, messages)
                # objects whose works changed are read afresh; the rest wait for the next round
                for obj, works in state.objects(task).items():
                    if [w.id for w in works] != [w.id for w in before.get(obj, [])]:
                        messages = object_messages(task, obj, works, rules=self.include_rules)
                        self._object(task, state, calls, problems, rnd, obj, works, messages)
            else:
                objects = state.objects(task)
                for obj in sorted(targets):
                    own = objects.get(obj)
                    if not own:
                        continue
                    messages = revise_object_messages(
                        task,
                        obj,
                        own,
                        state.object_answers.get(obj, ""),
                        found.by_object.get(obj, ()),
                        found.added.get(obj, ()),
                        rules=self.include_rules,
                    )
                    self._object(task, state, calls, problems, rnd, obj, own, messages)
            new = state.binding(task)
            rounds[-1]["changed_works"] = sum(
                new.works[w] != binding.works.get(w) for w in new.works
            )
            if new == binding:
                break
            binding = new
        else:  # the rounds ran out: the last answers are not checked yet
            last = check(apply(self.rules, binding), binding)
            if best is None or count_errors(last) <= best[1]:
                best = (binding, count_errors(last), "last")
        assert best is not None
        binding, errors, source = best
        final = check(apply(self.rules, binding), binding)
        rounds.append(
            {
                "round": "final",
                "errors": errors,
                "added": sum(len(a) for a in final.added.values()),
                "returned": source,  # the round whose binding is returned, or the last answer
            }
        )
        extra = {"rounds.json": json.dumps(rounds, ensure_ascii=False, indent=1)}
        return self._output(binding, calls, problems, extra)
