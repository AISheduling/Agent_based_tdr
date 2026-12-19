"""Classical baseline: lexical binding without an LLM (ADR 0002, method 1).

* type - TF-IDF similarity of the estimate name to the canonical names of the types. Words are
  brought to their dictionary form (lemmas, pymorphy3: "в стенах" and "стен" are both "стена"),
  so the name and the type description meet whatever case they are in; no hand word lists.
  Cutting words to their first letters (`normalize="prefix"`) is kept for a sensitivity check
  only: its length would have to be tuned on the reference. In one object the family is the one
  whose types fit the works best in sum, and every type goes to at most one work, the best
  matching pairs first;
* object - the first two levels of the path, section / object;
* order of objects in a section - by the number in the object's name; objects without a number
  go after the numbered ones;
* conditions - true when a work of the object got a type the parameter switches on.
"""

from __future__ import annotations

import functools
import math
import re
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Mapping, Sequence
from typing import Any

import pymorphy3
import yaml

from nir_project.methods.task import (
    BindingOutput,
    BindingTask,
    Knowledge,
    TypeView,
    binding_dict,
    object_of_path,
)
from nir_project.project.binding import Binding, WorkBinding
from nir_project.project.estimate import PATH_SEP, EstimateWork

VERSION = "lexical-v1"
NORMALIZATIONS = ("lemma", "prefix")
WORD = re.compile(r"[а-яa-z]+")
NUMBER = re.compile(r"\d+")

# similarity of every work of one object to every type of the knowledge base
Scorer = Callable[[Sequence[EstimateWork]], dict[tuple[str, str], float]]


def _words(text: str) -> list[str]:
    return [w for w in WORD.findall(text.lower().replace("ё", "е")) if len(w) > 2]


def stems(text: str, length: int) -> list[str]:
    """Words cut to their first `length` letters: a crude stem, for the sensitivity check."""
    return [w[:length] for w in _words(text)]


@functools.cache
def _analyzer() -> Any:
    return pymorphy3.MorphAnalyzer()  # loads the dictionaries once, on first use


@functools.cache
def _lemma(word: str) -> str:
    return str(_analyzer().parse(word)[0].normal_form)  # the most probable parse


def lemmas(text: str) -> list[str]:
    """Words in their dictionary form: "Установка каркасов в стенах" -> установка, каркас, стена."""
    return [_lemma(w) for w in _words(text)]


class TfIdf:
    """TF-IDF over the canonical names of the types; cosine similarity of two texts."""

    def __init__(self, documents: Iterable[str], terms: Callable[[str], list[str]]) -> None:
        self.terms = terms
        docs = [set(terms(d)) for d in documents]
        df = Counter(s for d in docs for s in d)
        n = len(docs)
        self.idf = {s: math.log((1 + n) / (1 + c)) + 1.0 for s, c in df.items()}

    def vector(self, text: str) -> dict[str, float]:
        counts = Counter(self.terms(text))
        vec = {s: c * self.idf.get(s, 0.0) for s, c in counts.items()}
        norm = math.sqrt(sum(v * v for v in vec.values()))
        return {s: v / norm for s, v in vec.items()} if norm else {}

    @staticmethod
    def cosine(a: Mapping[str, float], b: Mapping[str, float]) -> float:
        return sum(v * b.get(s, 0.0) for s, v in a.items())


def _order(objects: Iterable[str]) -> tuple[str, ...]:
    def key(obj: str) -> tuple[int, int, str]:
        title = obj.split(PATH_SEP)[-1]
        found = NUMBER.search(title)
        return (0, int(found.group()), obj) if found else (1, 0, obj)

    return tuple(sorted(set(objects), key=key))


class LexicalBinding:
    """Method 1 of the ladder. Reads the estimate and the type names of the knowledge base."""

    model_family = "lexical"

    def __init__(
        self, normalize: str = "lemma", stem_length: int = 5, name: str = "lexical"
    ) -> None:
        if normalize not in NORMALIZATIONS:
            raise ValueError(f"normalize must be one of {NORMALIZATIONS}, got {normalize!r}")
        self.normalize = normalize
        self.stem_length = stem_length  # used by "prefix" only
        self.name = name

    def params(self) -> Mapping[str, Any]:
        out: dict[str, Any] = {"version": VERSION, "normalize": self.normalize}
        if self.normalize == "prefix":
            out["stem_length"] = self.stem_length
        return out

    def _terms(self, text: str) -> list[str]:
        return lemmas(text) if self.normalize == "lemma" else stems(text, self.stem_length)

    def _scorer(self, knowledge: Knowledge) -> Scorer:
        """Similarity of each work of an object to each type: TF-IDF cosine of the names."""
        tfidf = TfIdf((t.name for t in knowledge.types), self._terms)
        type_vectors = {t.id: tfidf.vector(t.name) for t in knowledge.types}

        def score(works: Sequence[EstimateWork]) -> dict[tuple[str, str], float]:
            work_vectors = {w.id: tfidf.vector(w.name) for w in works}
            return {
                (w.id, t.id): TfIdf.cosine(work_vectors[w.id], type_vectors[t.id])
                for w in works
                for t in knowledge.types
            }

        return score

    def _assign(
        self,
        works: Sequence[EstimateWork],
        knowledge: Knowledge,
        sim: Mapping[tuple[str, str], float],
    ) -> tuple[str | None, dict[str, str | None]]:
        """Family of one object and the type of each of its works."""
        by_family: dict[str, list[TypeView]] = defaultdict(list)
        for t in knowledge.types:
            by_family[t.family].append(t)

        def fit(family: str) -> float:
            return sum(max(sim[(w.id, t.id)] for t in by_family[family]) for w in works)

        family = max(sorted(by_family), key=fit) if works else None
        assigned: dict[str, str | None] = {w.id: None for w in works}
        if family is None:
            return None, assigned
        pairs = sorted(
            ((sim[(w.id, t.id)], w.id, t.id) for w in works for t in by_family[family]),
            key=lambda x: (-x[0], x[1], x[2]),
        )
        used: set[str] = set()
        for score, work, type_ in pairs:
            if score <= 0.0:
                break
            if assigned[work] is None and type_ not in used:
                assigned[work] = type_
                used.add(type_)
        return family, assigned

    def predict(self, task: BindingTask) -> BindingOutput:
        knowledge = task.knowledge
        score = self._scorer(knowledge)

        by_object: dict[str, list[EstimateWork]] = defaultdict(list)
        for w in task.estimate.works:
            by_object[object_of_path(w)].append(w)

        works: dict[str, WorkBinding] = {}
        families: dict[str, str] = {}
        for obj, group in sorted(by_object.items()):
            family, assigned = self._assign(group, knowledge, score(group))
            if family is not None:
                families[obj] = family
            works.update({w: WorkBinding(t, obj) for w, t in assigned.items()})

        sections: dict[str, list[str]] = defaultdict(list)
        for obj in by_object:
            sections[obj.split(PATH_SEP)[0]].append(obj)

        conditions: dict[str, dict[str, bool]] = {}
        for obj, family in families.items():
            types = {b.type for b in works.values() if b.object == obj and b.type is not None}
            conditions[obj] = {
                p.name: bool(types & set(p.types))
                for p in knowledge.parameters
                if p.family == family
            }

        binding = Binding(
            works=works,
            sections={s: _order(objs) for s, objs in sorted(sections.items())},
            conditions=conditions,
        )
        return BindingOutput(
            binding=binding,
            artifacts={
                "binding.yaml": yaml.safe_dump(
                    binding_dict(binding), allow_unicode=True, sort_keys=False
                )
            },
        )
