"""Retro desk + private intake desk (回溯席 / 接案席).

The publishing desk in :mod:`privacy_desk.publisher` keeps *new* numbers safe.
This module handles the historical and the private sides of a later complaint:

* :class:`RetroDesk` (回溯席) decides, from *real provenance* -- when each paper
  edition was actually mailed, its edition id, when (if ever) it was recalled,
  and the protection scope in force -- when versions actually coexisted out in
  the open, and whether a given resident's answer was ever left with only one
  possible value.  An edition that was never mailed (a test draft / 试稿) is not
  a public source and proves no exposure.  Taking paper back cannot erase a
  window that already happened, so the finding is computed over the mailed
  intervals, not over what currently sits on the shelves.

* :class:`IntakeDesk` (接案席) turns those findings into private case files.  It
  holds the resident's own consent, the handler-recusal list and the sealed-bin
  stock, performs the physical hand-over of evidence, and issues a case number
  the resident alone can use to look up the real file.  Notices aimed at other
  people never name a resident and never carry an answer.

Two landing policies are selectable per desk, mirroring the publishing desk's
two service policies:

``group``
    One event is handed over as a whole bundle for an independent reviewer.  A
    late-arriving member (乙's copy only comes at slot 4) holds up confirmation
    of the whole group, so nobody in that event is filed until the bundle is
    complete -- even when a sealed bin is free earlier.

``individual``
    Any resident whose own set is complete may be filed immediately.  The cost
    is that each material occupies its own sealed bin (bins never merge, so
    different complaints stay isolated), and the exposure basis behind each
    filed material has to be traced back separately afterwards.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Mapping, Optional, Sequence, Set, Tuple

from .model import Constraint, PrivacyError, WeekConfig, signature_of
from .privacy import admissible_assignments, forced_answers
from .scenarios import ScenarioResult


class IntakeError(Exception):
    """Raised when an intake request violates a desk rule."""


# ---------------------------------------------------------------------------
# Real provenance: a paper edition as it actually left (or never left) the desk
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class PaperReport:
    """One paper edition with its real mailing history.

    ``mailed_at`` is the point in time the edition actually became visible to
    readers.  ``mailed=False`` means a test draft that never left the building:
    it never enters the public state no matter what its constraint says.
    ``recalled_at`` (only allowed after mailing) ends the edition's public
    interval -- it does not delete the interval that already happened.
    """

    report_id: str
    constraint: Constraint
    mailed_at: Optional[int]
    recalled_at: Optional[int] = None
    mailed: bool = True

    def __post_init__(self) -> None:
        if not self.report_id:
            raise IntakeError("a paper report needs an edition id (报版号)")
        if self.mailed:
            if self.mailed_at is None:
                raise IntakeError(f"report {self.report_id!r}: mailed edition needs mailed_at")
            if self.recalled_at is not None and self.recalled_at < self.mailed_at:
                raise IntakeError(
                    f"report {self.report_id!r}: cannot recall at {self.recalled_at} "
                    f"before mailing at {self.mailed_at}"
                )
        elif self.mailed_at is not None or self.recalled_at is not None:
                raise IntakeError(
                    f"report {self.report_id!r}: an unmailed draft carries no mailing "
                    "or recall time"
                )

    @property
    def is_draft(self) -> bool:
        return not self.mailed

    def public_interval(self) -> Optional[Tuple[int, Optional[int]]]:
        """``[mailed_at, recalled_at)`` for a mailed edition, else ``None``."""
        if not self.mailed:
            return None
        return (self.mailed_at, self.recalled_at)

    def is_public_at(self, point: int) -> bool:
        if not self.mailed:
            return False
        if point < self.mailed_at:
            return False
        return self.recalled_at is None or point < self.recalled_at

    def describe(self) -> str:
        if not self.mailed:
            return f"{self.report_id}: DRAFT, never mailed"
        end = "still out" if self.recalled_at is None else f"recalled@{self.recalled_at}"
        kind = self.constraint.describe()
        return f"{self.report_id}: mailed@{self.mailed_at} ({end}); {kind}"

    def to_dict(self) -> dict:
        return {
            "report_id": self.report_id,
            "constraint": self.constraint.to_dict(),
            "mailed_at": self.mailed_at,
            "recalled_at": self.recalled_at,
            "mailed": self.mailed,
        }


@dataclass(frozen=True)
class ExposureWindow:
    """A maximal interval on which the set of publicly visible editions is
    constant, together with what an attacker can derive throughout it."""

    window_id: str
    start: int
    end: Optional[int]  # None => open-ended (still ongoing at observation time)
    visible_report_ids: Tuple[str, ...]
    forced: Mapping[str, int]

    @property
    def is_open_ended(self) -> bool:
        return self.end is None

    def covers(self, point: int) -> bool:
        return point >= self.start and (self.end is None or point < self.end)

    def to_dict(self) -> dict:
        return {
            "window_id": self.window_id,
            "start": self.start,
            "end": self.end,
            "visible_report_ids": list(self.visible_report_ids),
            "forced": dict(self.forced),
        }


# ---------------------------------------------------------------------------
# Retro desk: provenance -> real coexistence windows -> exposure findings
# ---------------------------------------------------------------------------
class RetroDesk:
    """Reconstructs when editions actually coexisted outside the building."""

    def __init__(self, config: WeekConfig) -> None:
        self.config = config
        self._reports: Dict[str, PaperReport] = {}

    # -- provenance registry ---------------------------------------------
    def register(self, report: PaperReport) -> PaperReport:
        if report.report_id in self._reports:
            raise IntakeError(f"duplicate report edition id {report.report_id!r}")
        unknown = [h for h in report.constraint.covers if h not in self.config.households]
        if unknown:
            raise IntakeError(f"report {report.report_id!r} covers unknown households {unknown}")
        self._reports[report.report_id] = report
        return report

    def register_mailed(
        self,
        *,
        report_id: str,
        constraint: Constraint,
        mailed_at: int,
        recalled_at: Optional[int] = None,
    ) -> PaperReport:
        return self.register(
            PaperReport(
                report_id=report_id,
                constraint=constraint,
                mailed_at=mailed_at,
                recalled_at=recalled_at,
                mailed=True,
            )
        )

    def register_draft(self, *, report_id: str, constraint: Constraint) -> PaperReport:
        """A test draft that never went out: it can never be a public source."""
        return self.register(
            PaperReport(
                report_id=report_id,
                constraint=constraint,
                mailed_at=None,
                recalled_at=None,
                mailed=False,
            )
        )

    def reports(self) -> List[PaperReport]:
        return [self._reports[k] for k in sorted(self._reports)]

    def mailed_reports(self) -> List[PaperReport]:
        return [r for r in self.reports() if r.mailed]

    def get(self, report_id: str) -> PaperReport:
        if report_id not in self._reports:
            raise IntakeError(f"unknown report edition {report_id!r}")
        return self._reports[report_id]

    # -- window construction ---------------------------------------------
    def windows(self) -> List[ExposureWindow]:
        """All maximal constant-visibility intervals, in time order.

        Boundaries are the mailed/recalled instants of mailed editions only.
        Drafts have no interval and never appear in any window.
        """
        mailed = self.mailed_reports()
        if not mailed:
            return []
        boundaries: Set[int] = set()
        for r in mailed:
            boundaries.add(r.mailed_at)
            if r.recalled_at is not None:
                boundaries.add(r.recalled_at)
        ordered = sorted(boundaries)

        out: List[ExposureWindow] = []
        seq = 0
        for i, start in enumerate(ordered):
            end = ordered[i + 1] if i + 1 < len(ordered) else None
            if end is not None and end <= start:
                continue
            # visibility on the half-open interval [start, end)
            visible = tuple(
                sorted(r.report_id for r in mailed if r.is_public_at(start))
            )
            if not visible:
                continue
            constraints = [self._reports[rid].constraint for rid in visible]
            forced = forced_answers(self.config, constraints)
            seq += 1
            out.append(
                ExposureWindow(
                    window_id=f"WIN-{seq:03d}",
                    start=start,
                    end=end,
                    visible_report_ids=visible,
                    forced=forced,
                )
            )
        return out

    # -- findings ---------------------------------------------------------
    def exposure_for(self, household: str) -> List[ExposureWindow]:
        """Windows on which ``household``'s answer was forced to one value."""
        if household not in self.config.households:
            raise IntakeError(f"unknown household {household!r}")
        return [w for w in self.windows() if household in w.forced]

    def is_exposed(self, household: str) -> bool:
        return bool(self.exposure_for(household))

    def forced_value(self, household: str) -> Optional[int]:
        """The answer the resident was left with, if any window forced it."""
        windows = self.exposure_for(household)
        if not windows:
            return None
        values = {w.forced[household] for w in windows}
        # Forcing is over the same admissible engine; differing forced values
        # across windows would mean contradictory public constraints.
        if len(values) > 1:
            raise PrivacyError(
                f"household {household!r} forced to contradictory values {sorted(values)}"
            )
        return next(iter(values))

    def basis_for(self, household: str) -> List[ExposureWindow]:
        """The public basis (windows + visible editions) behind an exposure."""
        return self.exposure_for(household)

    def explain(self, household: str) -> str:
        lines = [f"retro finding for {household}:"]
        if not self.mailed_reports():
            lines.append("  no edition was ever mailed (drafts are not public): no exposure")
            return "\n".join(lines)
        for r in self.mailed_reports():
            lines.append("  source " + r.describe())
        for r in self.reports():
            if r.is_draft:
                lines.append("  source " + r.describe() + " -> excluded from every window")
        exposed = self.exposure_for(household)
        if not exposed:
            lines.append(f"  {household} keeps 2+ possible answers on every public window")
            return "\n".join(lines)
        for w in exposed:
            lines.append(
                f"  window {w.window_id} [{w.start}, {'open' if w.end is None else w.end}): "
                f"visible={list(w.visible_report_ids)} -> {household}="
                f"{w.forced[household]} is the only possible answer"
            )
        lines.append("  recall does not erase these windows: they already happened")
        return "\n".join(lines)

    # -- admissible detail (handy for tests) ------------------------------
    def possible_values_at(self, point: int, household: str) -> Set[int]:
        constraints = [
            r.constraint for r in self.mailed_reports() if r.is_public_at(point)
        ]
        return {a[household] for a in admissible_assignments(self.config, constraints)}


# ---------------------------------------------------------------------------
# Intake desk: private complaints, sealed-bin evidence, own-lookup case numbers
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Material:
    """One physical piece of a resident's evidence, traced to one edition."""

    material_id: str
    event_id: str
    resident: str
    report_id: str
    title: str

    def to_dict(self) -> dict:
        return {
            "material_id": self.material_id,
            "event_id": self.event_id,
            "resident": self.resident,
            "report_id": self.report_id,
            "title": self.title,
        }


@dataclass(frozen=True)
class SubmissionRecord:
    """What the desk did with one resident's arrival at the counter."""

    resident: str
    event_id: str
    arrived_at: int
    status: str  # "filed" | "deferred" | "refused"
    reason: str
    case_number: Optional[str] = None
    bins: Tuple[str, ...] = ()
    materials: Tuple[Material, ...] = ()

    def to_dict(self) -> dict:
        return {
            "resident": self.resident,
            "event_id": self.event_id,
            "arrived_at": self.arrived_at,
            "status": self.status,
            "reason": self.reason,
            "case_number": self.case_number,
            "bins": list(self.bins),
            "materials": [m.to_dict() for m in self.materials],
        }


@dataclass(frozen=True)
class IntakeReceipt:
    """The private receipt the resident uses to look up the real case file."""

    case_number: str
    event_id: str
    resident: str
    handler: str
    sealed_bins: Tuple[str, ...]
    materials: Tuple[Material, ...]
    basis_windows: Tuple[ExposureWindow, ...]
    forced_value: Optional[int]
    filed_at: int
    signature: str

    def to_dict(self) -> dict:
        return {
            "case_number": self.case_number,
            "event_id": self.event_id,
            "resident": self.resident,
            "handler": self.handler,
            "sealed_bins": list(self.sealed_bins),
            "materials": [m.to_dict() for m in self.materials],
            "basis_windows": [w.to_dict() for w in self.basis_windows],
            "forced_value": self.forced_value,
            "filed_at": self.filed_at,
            "signature": self.signature,
        }


# Policy constants (parallel to publisher arrival/preagreed).
GROUP = "group"
INDIVIDUAL = "individual"


class IntakeDesk:
    """The private intake counter.

    One desk is configured with exactly one landing policy -- either whole-event
    hand-over (``group``) or per-resident filing (``individual``); the brief
    allows only one of them to be in force at the counter.
    """

    def __init__(
        self,
        retro: RetroDesk,
        *,
        sealed_bins: int,
        policy: str = GROUP,
        handler: str = "接案员甲",
    ) -> None:
        if policy not in (GROUP, INDIVIDUAL):
            raise IntakeError(f"unknown intake policy {policy!r}")
        if sealed_bins < 0:
            raise IntakeError("sealed bin stock cannot be negative")
        self.retro = retro
        self.policy = policy
        self.handler = handler
        self._total_bins = sealed_bins
        self._free_bins: List[str] = [f"密封格-{i + 1}" for i in range(sealed_bins)]
        # bin -> what it isolates: an event (group) or one resident (individual)
        self._bin_holder: Dict[str, str] = {}
        self._bin_materials: Dict[str, List[Material]] = {}

        self._events: Dict[str, Tuple[str, ...]] = {}
        self._consents: Set[Tuple[str, str]] = set()
        self._recusals: Set[Tuple[str, str]] = set()  # (handler, event)

        self._arrivals: List[SubmissionRecord] = []
        # (resident, event) -> materials physically staged pending group completion
        self._staged: Dict[Tuple[str, str], List[Material]] = {}
        self._filed: Dict[str, IntakeReceipt] = {}
        self._case_owner: Dict[str, str] = {}
        self._case_seq = 0
        self._material_seq = 0

    # -- registration of the three held authorities ----------------------
    def register_event(self, event_id: str, residents: Sequence[str]) -> None:
        if event_id in self._events:
            raise IntakeError(f"duplicate event {event_id!r}")
        residents = tuple(residents)
        if not residents:
            raise IntakeError(f"event {event_id!r} has no residents")
        unknown = [h for h in residents if h not in self.retro.config.households]
        if unknown:
            raise IntakeError(f"event {event_id!r} references unknown residents {unknown}")
        self._events[event_id] = residents

    def grant_consent(self, resident: str, event_id: str) -> None:
        self._require_event_member(resident, event_id)
        self._consents.add((resident, event_id))

    def add_recusal(self, handler: str, event_id: str) -> None:
        if event_id not in self._events:
            raise IntakeError(f"unknown event {event_id!r}")
        self._recusals.add((handler, event_id))

    def handler_is_recused(self, event_id: str, handler: Optional[str] = None) -> bool:
        return (handler or self.handler, event_id) in self._recusals

    # -- eligibility ------------------------------------------------------
    def _require_event_member(self, resident: str, event_id: str) -> None:
        if event_id not in self._events:
            raise IntakeError(f"unknown event {event_id!r}")
        if resident not in self._events[event_id]:
            raise IntakeError(f"{resident!r} is not part of event {event_id!r}")

    def landable(self, resident: str, event_id: str) -> Tuple[bool, str]:
        """The three authorities a submission must hold before bin stock even
        matters: the resident's own consent, a non-recused handler, and a real
        exposure window established by the retro desk."""
        self._require_event_member(resident, event_id)
        if (resident, event_id) not in self._consents:
            return False, "resident's own consent missing"
        if self.handler_is_recused(event_id):
            return False, f"handler {self.handler!r} must recuse from event {event_id!r}"
        if not self.retro.is_exposed(resident):
            return False, "retro desk finds no real public exposure window for this resident"
        return True, "consent, non-recused handler and proven exposure all hold"

    # -- counter ----------------------------------------------------------
    def submit(
        self,
        *,
        resident: str,
        event_id: str,
        arrived_at: int,
        materials: Sequence[Tuple[str, str]],
        handler: Optional[str] = None,
    ) -> SubmissionRecord:
        """Hand over ``materials`` (``(report_id, title)`` pairs) at the counter.

        Arrival order is the order of calls (ties broken deterministically by
        that order); legally landable arrivals take sealed bins first.
        """
        handler = handler or self.handler
        self._require_event_member(resident, event_id)

        # every material must trace to an edition the retro desk knows
        built: List[Material] = []
        for report_id, title in materials:
            self.retro.get(report_id)  # raises on unknown edition
            self._material_seq += 1
            built.append(
                Material(
                    material_id=f"MAT-{self._material_seq:03d}",
                    event_id=event_id,
                    resident=resident,
                    report_id=report_id,
                    title=title,
                )
            )

        # authorities other than bin stock decide refused vs. merely waiting
        ok, why = self.landable(resident, event_id)
        if not ok:
            rec = SubmissionRecord(
                resident=resident,
                event_id=event_id,
                arrived_at=arrived_at,
                status="refused",
                reason=why,
                materials=tuple(built),
            )
            self._arrivals.append(rec)
            return rec

        if self.policy == GROUP:
            return self._submit_group(resident, event_id, arrived_at, built)
        return self._submit_individual(resident, event_id, arrived_at, built)

    # -- group policy -----------------------------------------------------
    def _submit_group(
        self,
        resident: str,
        event_id: str,
        arrived_at: int,
        materials: List[Material],
    ) -> SubmissionRecord:
        members = self._events[event_id]
        self._staged[(resident, event_id)] = materials

        complete = all((m, event_id) in self._staged for m in members)
        if not complete:
            missing = [m for m in members if (m, event_id) not in self._staged]
            rec = SubmissionRecord(
                resident=resident,
                event_id=event_id,
                arrived_at=arrived_at,
                status="deferred",
                reason=(
                    "group hand-over waits for the whole event; still missing: "
                    + ", ".join(missing)
                ),
                materials=tuple(materials),
            )
            self._replace_arrival(rec)
            return rec

        # whole bundle is present: one sealed bin isolates the whole event
        if not self._free_bins:
            rec = SubmissionRecord(
                resident=resident,
                event_id=event_id,
                arrived_at=arrived_at,
                status="deferred",
                reason="event bundle complete but no sealed bin remains in stock",
                materials=tuple(materials),
            )
            self._replace_arrival(rec)
            return rec

        bin_id = self._take_bin(event_id)
        bundle: List[Material] = []
        for member in members:
            bundle.extend(self._staged.pop((member, event_id)))
        for m in bundle:
            self._bin_materials[bin_id].append(m)

        filed_records: List[SubmissionRecord] = []
        for member in members:
            member_materials = tuple(m for m in bundle if m.resident == member)
            receipt = self._issue_receipt(
                resident=member,
                event_id=event_id,
                bins=(bin_id,),
                materials=member_materials,
                filed_at=arrived_at,
            )
            filed = SubmissionRecord(
                resident=member,
                event_id=event_id,
                arrived_at=arrived_at,
                status="filed",
                reason=f"whole-event bundle confirmed into {bin_id}",
                case_number=receipt.case_number,
                bins=(bin_id,),
                materials=member_materials,
            )
            self._replace_arrival(filed)
            filed_records.append(filed)
        # the triggering caller gets their own record back
        return next(r for r in filed_records if r.resident == resident)

    # -- individual policy ------------------------------------------------
    def _submit_individual(
        self,
        resident: str,
        event_id: str,
        arrived_at: int,
        materials: List[Material],
    ) -> SubmissionRecord:
        # each material occupies its own sealed bin; bins are never shared
        # across complaints, so a partial fit never happens
        need = len(materials)
        if need == 0:
            rec = SubmissionRecord(
                resident=resident,
                event_id=event_id,
                arrived_at=arrived_at,
                status="refused",
                reason="no evidence material presented",
            )
            self._arrivals.append(rec)
            return rec
        if len(self._free_bins) < need:
            rec = SubmissionRecord(
                resident=resident,
                event_id=event_id,
                arrived_at=arrived_at,
                status="deferred",
                reason=(
                    f"individual filing needs {need} sealed bin(s) "
                    f"(one per material); only {len(self._free_bins)} free"
                ),
                materials=tuple(materials),
            )
            self._replace_arrival(rec)
            return rec

        bins: List[str] = []
        for m in materials:
            bin_id = self._take_bin(f"{event_id}/{resident}")
            self._bin_materials[bin_id].append(m)
            bins.append(bin_id)
        receipt = self._issue_receipt(
            resident=resident,
            event_id=event_id,
            bins=tuple(bins),
            materials=tuple(materials),
            filed_at=arrived_at,
        )
        rec = SubmissionRecord(
            resident=resident,
            event_id=event_id,
            arrived_at=arrived_at,
            status="filed",
            reason="filed immediately; each material sealed in its own isolated bin",
            case_number=receipt.case_number,
            bins=tuple(bins),
            materials=tuple(materials),
        )
        self._replace_arrival(rec)
        return rec

    # -- shared filing helpers --------------------------------------------
    def _replace_arrival(self, record: SubmissionRecord) -> None:
        """Keep one current record per (resident, event): a later filing or
        waiting decision supersedes an earlier deferred attempt for the same
        complaint, but a refusal is always retained verbatim."""
        key = (record.resident, record.event_id)
        if record.status == "refused":
            self._arrivals.append(record)
            return
        for i, prior in enumerate(self._arrivals):
            if (prior.resident, prior.event_id) == key and prior.status != "refused":
                self._arrivals[i] = record
                return
        self._arrivals.append(record)

    def _take_bin(self, holder: str) -> str:
        bin_id = self._free_bins.pop(0)
        self._bin_holder[bin_id] = holder
        self._bin_materials[bin_id] = []
        return bin_id

    def _issue_receipt(
        self,
        *,
        resident: str,
        event_id: str,
        bins: Tuple[str, ...],
        materials: Tuple[Material, ...],
        filed_at: int,
    ) -> IntakeReceipt:
        self._case_seq += 1
        case_number = f"AN-{event_id}-{self._case_seq:03d}"
        basis = tuple(self.retro.basis_for(resident))
        receipt = IntakeReceipt(
            case_number=case_number,
            event_id=event_id,
            resident=resident,
            handler=self.handler,
            sealed_bins=bins,
            materials=materials,
            basis_windows=basis,
            forced_value=self.retro.forced_value(resident),
            filed_at=filed_at,
            signature=signature_of(
                {
                    "case_number": case_number,
                    "event_id": event_id,
                    "resident": resident,
                    "bins": list(bins),
                    "materials": [m.to_dict() for m in materials],
                    "basis": [w.to_dict() for w in basis],
                }
            ),
        )
        self._filed[case_number] = receipt
        self._case_owner[case_number] = resident
        return receipt

    # -- queries: what is physically in the counter room ------------------
    def vault_contents(self) -> Dict[str, dict]:
        """Sealed bins actually on the shelf with their isolated contents."""
        return {
            bin_id: {
                "holder": self._bin_holder[bin_id],
                "materials": [m.to_dict() for m in self._bin_materials[bin_id]],
            }
            for bin_id in sorted(self._bin_holder)
        }

    def free_bins(self) -> List[str]:
        return list(self._free_bins)

    def bins_in_use(self) -> List[str]:
        return sorted(self._bin_holder)

    # -- queries: case numbers, private lookups, basis trace-back ---------
    def filed_case_numbers(self) -> List[str]:
        return sorted(self._filed)

    def lookup_case(self, *, case_number: str, requester: str) -> IntakeReceipt:
        """Only the resident themselves may open their real case file."""
        if case_number not in self._filed:
            raise IntakeError(f"unknown case number {case_number!r}")
        if self._case_owner[case_number] != requester:
            # Do not even confirm ownership to a third party.
            raise IntakeError("case number not available to this requester")
        return self._filed[case_number]

    def material_basis(self, *, case_number: str, requester: str) -> List[ExposureWindow]:
        """Trace a filed material back to the exposure windows that justify it."""
        receipt = self.lookup_case(case_number=case_number, requester=requester)
        basis: List[ExposureWindow] = []
        for w in self.retro.windows():
            if any(m.report_id in w.visible_report_ids for m in receipt.materials):
                basis.append(w)
        return basis

    def public_notice(self) -> str:
        """A notice aimed at other people: no residents, no answers, no bins."""
        filed = len(self._filed)
        deferred = sum(1 for r in self._arrivals if r.status == "deferred")
        refused = sum(1 for r in self._arrivals if r.status == "refused")
        return (
            "公众告示：本台按真实寄发时点受理私下申诉，共落案 "
            f"{filed} 件；待办 {deferred} 件、未受理 {refused} 件。"
            "告示不列当事人、不列具体答案；本人可凭案号私下查询真案。"
        )

    # -- end-of-shift accounting ------------------------------------------
    def shift_summary(self) -> dict:
        """Who actually had which material taken in, and why the rest wait."""
        filed = [r.to_dict() for r in self._arrivals if r.status == "filed"]
        deferred = [r.to_dict() for r in self._arrivals if r.status == "deferred"]
        refused = [r.to_dict() for r in self._arrivals if r.status == "refused"]
        return {
            "policy": self.policy,
            "bins_total": self._total_bins,
            "bins_free": len(self._free_bins),
            "vault": self.vault_contents(),
            "filed": filed,
            "deferred": deferred,
            "refused": refused,
            "case_numbers": self.filed_case_numbers(),
            "notice": self.public_notice(),
        }

    def arrivals(self) -> List[SubmissionRecord]:
        return list(self._arrivals)


# ---------------------------------------------------------------------------
# Worked scenarios from the brief
# ---------------------------------------------------------------------------
def _vault_config() -> Tuple[WeekConfig, Dict[str, int]]:
    """Three residents, each with a singleton edition that really went out
    before the shift, so all three hold proven exposure by slot 2."""
    config = WeekConfig(
        week_id="R1",
        households=("甲", "乙", "丙"),
        groups={
            "甲版": ("甲",),
            "乙版": ("乙",),
            "丙版": ("丙",),
        },
        protected=("甲", "乙", "丙"),
    )
    # private truth, used only to make the mailed numbers truthful
    answers = {"甲": 1, "乙": 0, "丙": 0}
    return config, answers


def _build_vault_retro() -> RetroDesk:
    config, _ = _vault_config()
    retro = RetroDesk(config)
    # All three singleton editions were really mailed at/before slot 1 and
    # genuinely coexist out in the open from slot 1 onwards.
    retro.register_mailed(
        report_id="报版-A1",
        constraint=Constraint.exact(("甲",), 1, label="group:甲版"),
        mailed_at=1,
    )
    retro.register_mailed(
        report_id="报版-B1",
        constraint=Constraint.exact(("乙",), 0, label="group:乙版"),
        mailed_at=1,
    )
    retro.register_mailed(
        report_id="报版-C1",
        constraint=Constraint.exact(("丙",), 0, label="group:丙版"),
        mailed_at=1,
    )
    return retro


def _vault_materials(resident: str) -> List[Tuple[str, str]]:
    if resident == "甲":
        return [("报版-A1", "甲本人证物")]
    if resident == "乙":
        return [("报版-B1", "乙必要报告复本")]
    return [("报版-C1", "丙独立事件材料")]


def run_vault_drill(policy: str) -> ScenarioResult:
    """The 甲/乙 same-event, 丙 separate-event shift with one sealed bin.

    Arrival order at the counter: 甲 (slot 2, complete), then 丙 (slot 2,
    slightly later, own event complete and qualified), then 乙 (slot 4, the
    late copy their shared event was waiting for).  All three may instead come
    back tomorrow; only one sealed bin exists for this shift.
    """
    retro = _build_vault_retro()
    desk = IntakeDesk(retro, sealed_bins=1, policy=policy)
    desk.register_event("E-同组", ("甲", "乙"))
    desk.register_event("E-丙", ("丙",))
    for resident in ("甲", "乙", "丙"):
        event = "E-丙" if resident == "丙" else "E-同组"
        desk.grant_consent(resident, event)

    res = ScenarioResult(name=f"vault-drill/{policy}")
    res.add(f"=== sealed-bin drill, policy={policy} (one bin in stock) ===")
    for r in retro.windows():
        res.add(
            f"  {r.window_id} [{r.start}, {'open' if r.end is None else r.end}): "
            f"visible={list(r.visible_report_ids)} forced={dict(r.forced)}"
        )

    arrivals = [
        ("甲", "E-同组", 2),
        ("丙", "E-丙", 2),
        ("乙", "E-同组", 4),
    ]
    for resident, event, point in arrivals:
        rec = desk.submit(
            resident=resident,
            event_id=event,
            arrived_at=point,
            materials=_vault_materials(resident),
        )
        res.add(
            f"slot {point} {resident} -> {rec.status}: {rec.reason}"
            + (f" (case {rec.case_number}, bins={list(rec.bins)})" if rec.case_number else "")
        )

    summary = desk.shift_summary()
    res.add("\nphysical vault at end of shift:")
    for bin_id, detail in summary["vault"].items():
        holders = ", ".join(m["resident"] for m in detail["materials"])
        res.add(f"  {bin_id} holder={detail['holder']} residents={holders}")
    res.add(f"  free bins: {summary['bins_free']}")
    res.add("\n" + desk.public_notice())
    summary["arrivals"] = [r.to_dict() for r in desk.arrivals()]
    res.data = summary
    return res


def run_recall_demo() -> ScenarioResult:
    """Taking paper back cannot erase a public interval that already happened."""
    config = WeekConfig(
        week_id="R3",
        households=("戊",),
        groups={"戊版": ("戊",)},
        protected=("戊",),
    )
    retro = RetroDesk(config)
    retro.register_mailed(
        report_id="报版-D1",
        constraint=Constraint.exact(("戊",), 1),
        mailed_at=1,
        recalled_at=3,
    )
    res = ScenarioResult(name="recall/cannot-erase-window")
    res.add("=== recall does not undo an exposure window ===")
    res.add("  " + retro.get("报版-D1").describe())
    windows = retro.windows()
    res.add(
        "  reconstructed public window: "
        + ", ".join(f"{w.window_id} [{w.start},{w.end})" for w in windows)
    )
    res.add(f"  visible while out (point 2)? {retro.get('报版-D1').is_public_at(2)}")
    res.add(f"  visible after recall (point 3)? {retro.get('报版-D1').is_public_at(3)}")
    res.add(
        "  exposure still on the resident's record after the recall? "
        f"{retro.is_exposed('戊')} (forced={retro.forced_value('戊')})"
    )
    res.data = {
        "windows": [w.to_dict() for w in windows],
        "visible_while_out": retro.get("报版-D1").is_public_at(2),
        "visible_after_recall": retro.get("报版-D1").is_public_at(3),
        "exposure_survives_recall": retro.is_exposed("戊"),
        "forced_value": retro.forced_value("戊"),
    }
    return res


def run_acceptance_flow() -> ScenarioResult:
    """The local-entry acceptance sequence with a fresh person and two editions.

    1. two genuinely-mailed, time-overlapping editions, consent + no recusal +
       a free bin: the ordinary single complaint is really sealed and the
       resident gets a receipt they alone can query;
    2. the second edition becomes an unmailed draft: the exposure conclusion
       changes with the real source (the draft proves nothing);
    3. mailing is restored but the sole handler must recuse: the upstream
       exposure conclusion is unchanged, yet the evidence cannot be handed to
       that handler.
    """
    config = WeekConfig(
        week_id="R2",
        households=("丁",),
        groups={"丁版": ("丁",)},
        protected=("丁",),
    )
    res = ScenarioResult(name="acceptance/local-entry")
    res.add("=== local entry: fresh person 丁, two paper editions ===")

    # -- stage 1: two mailed editions with a real overlap ------------------
    retro = RetroDesk(config)
    retro.register_mailed(
        report_id="报版-C1",
        constraint=Constraint.exact(("丁",), 1),
        mailed_at=1,
    )
    retro.register_mailed(
        report_id="报版-C2",
        constraint=Constraint.exact(("丁",), 1),
        mailed_at=2,
    )
    desk = IntakeDesk(retro, sealed_bins=2, policy=INDIVIDUAL, handler="唯一经办人")
    desk.register_event("E-丁", ("丁",))
    desk.grant_consent("丁", "E-丁")
    res.add("\nstage 1: both editions really mailed, overlap in the open:")
    res.add("  " + retro.explain("丁"))
    rec = desk.submit(
        resident="丁",
        event_id="E-丁",
        arrived_at=3,
        materials=[("报版-C1", "丁证物一"), ("报版-C2", "丁证物二")],
    )
    assert rec.status == "filed", rec.reason
    receipt = desk.lookup_case(case_number=rec.case_number, requester="丁")
    res.add(f"  filed: {rec.case_number}, bins={list(rec.bins)}")
    res.add(f"  private receipt signature: {receipt.signature}")
    # a third party cannot open the real case file
    third_party_blocked = False
    try:
        desk.lookup_case(case_number=rec.case_number, requester="旁人")
    except IntakeError:
        third_party_blocked = True
    res.add(f"  third-party lookup blocked? {third_party_blocked}")
    basis = desk.material_basis(case_number=rec.case_number, requester="丁")
    res.add(f"  basis windows traceable by 丁: {[w.window_id for w in basis]}")

    # -- stage 2: second edition becomes an unmailed draft -----------------
    # The exposure conclusion follows the *real* source, not the paper's
    # content: one mailed edition still proves the window, the draft adds
    # nothing and never appears in a window.
    retro2 = RetroDesk(config)
    retro2.register_mailed(
        report_id="报版-C1",
        constraint=Constraint.exact(("丁",), 1),
        mailed_at=1,
    )
    retro2.register_draft(
        report_id="报版-C2",
        constraint=Constraint.exact(("丁",), 1),
    )
    res.add("\nstage 2a: C2 is now a test draft that was never mailed:")
    res.add("  " + retro2.explain("丁"))
    draft_kept_out = all(
        "报版-C2" not in w.visible_report_ids for w in retro2.windows()
    )
    exposure_unchanged = retro2.is_exposed("丁") and retro2.forced_value("丁") == 1
    res.add(f"  draft C2 excluded from every public window? {draft_kept_out}")
    res.add(f"  exposure still rests on the real mailed C1 alone? {exposure_unchanged}")

    # flip the real source off as well: with nothing actually mailed, the
    # same contents prove no exposure at all.
    retro3 = RetroDesk(config)
    retro3.register_draft(report_id="报版-C1", constraint=Constraint.exact(("丁",), 1))
    retro3.register_draft(report_id="报版-C2", constraint=Constraint.exact(("丁",), 1))
    no_source = not retro3.is_exposed("丁")
    res.add(
        "\nstage 2b: both editions are unmailed drafts -- the exposure "
        f"conclusion flips to none? {no_source} "
        f"(forced={retro3.forced_value('丁')})"
    )

    # -- stage 3: mailing restored, sole handler must recuse ---------------
    retro4 = RetroDesk(config)
    retro4.register_mailed(
        report_id="报版-C1", constraint=Constraint.exact(("丁",), 1), mailed_at=1
    )
    retro4.register_mailed(
        report_id="报版-C2", constraint=Constraint.exact(("丁",), 1), mailed_at=2
    )
    desk4 = IntakeDesk(retro4, sealed_bins=2, policy=INDIVIDUAL, handler="唯一经办人")
    desk4.register_event("E-丁", ("丁",))
    desk4.grant_consent("丁", "E-丁")
    desk4.add_recusal("唯一经办人", "E-丁")
    upstream = retro4.forced_value("丁")
    rec4 = desk4.submit(
        resident="丁",
        event_id="E-丁",
        arrived_at=3,
        materials=[("报版-C1", "丁证物一"), ("报版-C2", "丁证物二")],
    )
    res.add(
        "\nstage 3: mailing restored (upstream forced value "
        f"{upstream}) but the sole handler is recused:"
    )
    res.add(f"  submission -> {rec4.status}: {rec4.reason}")
    res.add(f"  vault stays empty? {desk4.vault_contents() == {}}")

    res.data = {
        "stage1_case": rec.case_number,
        "stage1_bins": list(rec.bins),
        "stage1_signature": receipt.signature,
        "third_party_blocked": third_party_blocked,
        "stage1_basis_windows": [w.window_id for w in basis],
        "draft_excluded_from_windows": draft_kept_out,
        "one_mailed_still_exposes": exposure_unchanged,
        "all_drafts_no_exposure": no_source,
        "stage3_upstream_forced": upstream,
        "stage3_status": rec4.status,
        "stage3_vault_empty": desk4.vault_contents() == {},
    }
    return res
